"""Triton flash attention for AMD RDNA3 (ROCm), as a drop-in for F.scaled_dot_product_attention.

Why: on gfx11 (e.g. RX 7900 XTX) PyTorch's SDPA kernels (AOTriton flash / efficient)
reach only ~12 TFLOPS at SAM 3's head_dim-256 memory attention and ~29 TFLOPS at the
ViT's 16 x 64 heads. This forward-only kernel reaches ~40 and ~77 TFLOPS on the same
shapes (bf16, measured on an RX 7900 XTX, torch 2.10.0+rocm7.1, Triton 3.6):

    memory attention  q 5184 x k 36348, 1 head, d 256:   15.4 ms -> 4.7 ms
    ViT global attn   5184 x 5184, 16 heads, d 64:        34.3 ms -> 14.3 ms
    ViT window attn   9 x 576 x 576, 16 heads, d 64:       0.69 ms -> 0.23 ms

SAM 3 tracking went from 0.52 to 0.30 s/frame and a full match (2026cur qm8) from
35.2 to 24.0 min, with identical final scores.

``install()`` only patches on ROCm builds running a gfx11 GPU (set ROCM_TRITON_SDPA=1
to force it on another AMD GPU, =0 to turn it off). Only plain calls are rerouted:
fp16/bf16, 4-D [B, H, L, D] with matching batch/heads, D in {64, 128, 256}, no mask,
not causal, no dropout, no grad. Everything else goes to the original SDPA.

``install()`` also patches SAM 3's memory attention to apply its value projection
after attention (``_sam3_deferred_value_forward``): 5.7 -> 3.0 ms per call, tracking
0.32 -> 0.27 s/frame, a full match 23.4 -> 22.3 min with identical scores.
ROCM_SAM3_DEFER_V=0 turns that part off.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

_orig_sdpa = F.scaled_dot_product_attention
_kernel = None
_installed = False


def _build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(Q, K, V, O, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, sob, soh, som,
             H, LQ, LK, qk_scale, D: tl.constexpr, DV: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        offs_dv = tl.arange(0, DV)
        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :],
                    mask=offs_m[:, None] < LQ, other=0.0)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, DV], tl.float32)
        k_base = K + b * skb + h * skh
        v_base = V + b * svb + h * svh
        for start in range(0, LK, BLOCK_N):
            n = start + offs_n
            k = tl.load(k_base + n[None, :] * skn + offs_d[:, None], mask=n[None, :] < LK, other=0.0)
            qk = tl.dot(q, k) * qk_scale
            qk = tl.where(n[None, :] < LK, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + n[:, None] * svn + offs_dv[None, :], mask=n[:, None] < LK, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        acc = acc / l_i[:, None]
        tl.store(O + b * sob + h * soh + offs_m[:, None] * som + offs_dv[None, :],
                 acc.to(O.dtype.element_ty), mask=offs_m[:, None] < LQ)

    return _fwd


def triton_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale=None) -> torch.Tensor:
    """Attention over [B, H, L, D] q/k and [B, H, L, DV] v (no mask). Tile sizes are fixed, not autotuned:
    SAM 3's memory length changes every frame and autotune keys on it."""
    global _kernel
    if _kernel is None:
        _kernel = _build_kernel()
    import triton
    B, H, LQ, D = q.shape
    LK = k.shape[-2]
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    o = torch.empty((B, H, LQ, v.shape[-1]), device=q.device, dtype=q.dtype)
    qk_scale = (scale if scale is not None else D ** -0.5) * 1.4426950408889634  # log2(e)
    bm, bn, warps = (128, 64, 8) if D >= 256 else (128, 32, 4)
    grid = (triton.cdiv(LQ, bm), B * H)
    _kernel[grid](q, k, v, o, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *o.stride()[:3],
                  H, LQ, LK, qk_scale, D=D, DV=v.shape[-1], BLOCK_M=bm, BLOCK_N=bn, num_warps=warps, num_stages=1)
    return o


def _eligible(query, key, value, attn_mask, dropout_p, is_causal, kw) -> bool:
    return (attn_mask is None and not is_causal and dropout_p == 0.0 and not kw
            and query.is_cuda and query.dtype in (torch.float16, torch.bfloat16)
            and key.dtype == query.dtype and value.dtype == query.dtype
            and query.dim() == 4 and query.shape[-1] in (64, 128, 256)
            and key.shape[-1] == query.shape[-1] == value.shape[-1]
            and query.shape[:-2] == key.shape[:-2] == value.shape[:-2]
            and not torch.is_grad_enabled())


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if _eligible(query, key, value, attn_mask, dropout_p, is_causal, kw):
        return triton_sdpa(query, key, value, scale)
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, **kw)


def should_install() -> bool:
    flag = os.environ.get("ROCM_TRITON_SDPA", "").strip()
    if flag == "0" or not getattr(torch.version, "hip", None):
        return False
    if flag == "1":
        return True
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx11")
    except Exception:
        return False


def _sam3_deferred_value_forward(stock):
    """SAM 3 memory attention (RoPEAttention) with the value projection moved after attention.

    The memory values are 64-d and projected to 256-d before attention:
    out = softmax(QK^T) (M W_v^T + b). Softmax rows sum to 1, so this equals
    (softmax(QK^T) M) W_v^T + b: the P.V half of attention runs at d 64 instead of 256.
    Same result up to bf16 rounding. Only one-head modules with kv_in_dim < internal_dim,
    in eval / no-grad; anything else runs the stock forward.
    """
    from sam3.sam import transformer as T

    def forward(self, q, k, v, num_k_exclude_rope: int = 0):
        if (self.training or getattr(self, "use_fa3", False) or self.num_heads != 1
                or self.kv_in_dim >= self.internal_dim or torch.is_grad_enabled()
                or not q.is_cuda):
            return stock(self, q, k, v, num_k_exclude_rope)
        q = self._separate_heads(self.q_proj(q), 1)
        k = self._separate_heads(self.k_proj(k), 1)
        v = self._separate_heads(v.to(q.dtype), 1)  # raw kv_in_dim values
        w = h = math.sqrt(q.shape[-2])
        if self.freqs_cis.shape[0] != q.shape[-2]:
            self.freqs_cis = self.compute_cis(end_x=w, end_y=h, device=q.device)
            self.freqs_cis_real = self.freqs_cis.real
            self.freqs_cis_imag = self.freqs_cis.imag
        if q.shape[-2] != k.shape[-2]:
            assert self.rope_k_repeat
        num_k_rope = k.size(-2) - num_k_exclude_rope
        if self.use_rope_real:
            q, k[:, :, :num_k_rope] = T.apply_rotary_enc_real(
                q, k[:, :, :num_k_rope], freqs_cis_real=self.freqs_cis_real,
                freqs_cis_imag=self.freqs_cis_imag, repeat_freqs_k=self.rope_k_repeat)
        else:
            q, k[:, :, :num_k_rope] = T.apply_rotary_enc(
                q, k[:, :, :num_k_rope], self.freqs_cis, repeat_freqs_k=self.rope_k_repeat)
        k = k.to(q.dtype)
        if q.dtype in (torch.float16, torch.bfloat16):
            out = triton_sdpa(q, k, v)              # [B, 1, LQ, kv_in_dim]
        else:
            out = _orig_sdpa(q, k, v)
        out = self.v_proj(out)                      # value projection after attention
        return self.out_proj(self._recombine_heads(out))

    return forward


def install_sam3_deferred_value() -> bool:
    """Patch SAM 3's RoPEAttention (see _sam3_deferred_value_forward). ROCM_SAM3_DEFER_V=0 disables."""
    if os.environ.get("ROCM_SAM3_DEFER_V", "").strip() == "0":
        return False
    try:
        from sam3.sam import transformer as T
    except Exception:
        return False
    if getattr(T.RoPEAttention.forward, "_rocm_deferred_v", False):
        return True
    fwd = _sam3_deferred_value_forward(T.RoPEAttention.forward)
    fwd._rocm_deferred_v = True
    T.RoPEAttention.forward = fwd
    return True


def install() -> bool:
    """Route eligible SDPA calls to the Triton kernel, and patch SAM 3's memory attention.
    Returns True when installed."""
    global _installed
    if _installed:
        return True
    if not should_install():
        return False
    F.scaled_dot_product_attention = sdpa
    install_sam3_deferred_value()
    _installed = True
    return True
