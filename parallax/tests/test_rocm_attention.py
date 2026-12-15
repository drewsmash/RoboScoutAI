"""web/rocm_attention.py: dispatch rules everywhere, kernel accuracy on an AMD GPU."""
import pytest
import torch
import torch.nn.functional as F

from web import rocm_attention as ra


def _qkv(shape_q, lk, dtype=torch.bfloat16, device="cpu"):
    b, h, lq, d = shape_q
    q = torch.randn(b, h, lq, d, dtype=dtype, device=device)
    k = torch.randn(b, h, lk, d, dtype=dtype, device=device)
    return q, k, torch.randn_like(k)


def test_not_installed_on_cuda_or_cpu_builds(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setenv("ROCM_TRITON_SDPA", "1")
    assert ra.should_install() is False


def test_env_zero_disables(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    monkeypatch.setenv("ROCM_TRITON_SDPA", "0")
    assert ra.should_install() is False


@pytest.mark.parametrize("kwargs", [
    {"attn_mask": torch.zeros(1)}, {"is_causal": True}, {"dropout_p": 0.1}, {"enable_gqa": True},
])
def test_special_calls_fall_through(kwargs):
    q, k, v = _qkv((1, 2, 8, 64), 8)
    assert not ra._eligible(q, k, v, kwargs.get("attn_mask"), kwargs.get("dropout_p", 0.0),
                            kwargs.get("is_causal", False),
                            {k_: v_ for k_, v_ in kwargs.items() if k_ == "enable_gqa"})


def test_unsupported_shapes_fall_through():
    q, k, v = _qkv((1, 2, 8, 96), 8)           # head_dim 96
    assert not ra._eligible(q, k, v, None, 0.0, False, {})
    q, k, v = _qkv((1, 2, 8, 64), 8, torch.float32)
    assert not ra._eligible(q, k, v, None, 0.0, False, {})


amd_gfx11 = pytest.mark.skipif(
    not (getattr(torch.version, "hip", None) and torch.cuda.is_available()
         and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx11")),
    reason="needs a ROCm build on an RDNA3 (gfx11) GPU")


@amd_gfx11
@pytest.mark.parametrize("shape_q,lk", [
    ((1, 1, 5184, 256), 9000),      # SAM 3 memory attention (single head, d 256)
    ((9, 16, 576, 64), 576),        # ViT windowed attention
    ((2, 8, 100, 128), 77),         # ragged lengths
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matches_sdpa_on_gpu(shape_q, lk, dtype):
    q, k, v = _qkv(shape_q, lk, dtype, "cuda")
    with torch.no_grad():
        ref = ra._orig_sdpa(q, k, v)
        out = ra.triton_sdpa(q, k, v)
    assert out.shape == ref.shape
    assert (out.float() - ref.float()).abs().max().item() < 1e-2


@amd_gfx11
def test_non_contiguous_inputs_on_gpu():
    q = torch.randn(1, 600, 1, 256, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    k = torch.randn(1, 900, 1, 256, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    with torch.no_grad():
        err = (ra.triton_sdpa(q, k, k).float() - ra._orig_sdpa(q, k, k).float()).abs().max().item()
    assert err < 1e-2


@amd_gfx11
def test_value_width_differs_from_key_width():
    q, k, _ = _qkv((1, 1, 5184, 256), 9000, torch.bfloat16, "cuda")
    v = torch.randn(1, 1, 9000, 64, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        err = (ra.triton_sdpa(q, k, v).float() - ra._orig_sdpa(q, k, v).float()).abs().max().item()
    assert err < 1e-2


@amd_gfx11
def test_sam3_deferred_value_matches_stock():
    transformer = pytest.importorskip("sam3.sam.transformer")
    torch.manual_seed(0)
    m = transformer.RoPEAttention(embedding_dim=256, num_heads=1, downsample_rate=1, dropout=0.0,
                                  kv_in_dim=64, rope_theta=10000.0, rope_k_repeat=True,
                                  feat_sizes=(72, 72)).cuda().eval()
    q = torch.randn(1, 5184, 256, device="cuda")
    mem = torch.randn(1, 2 * 5184 + 16, 64, device="cuda")
    pos = torch.randn_like(mem)

    def run(forward):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return forward(m, q, mem + pos, mem, num_k_exclude_rope=16).float()

    stock = transformer.RoPEAttention.forward
    ref = run(stock)
    out = run(ra._sam3_deferred_value_forward(stock))
    assert ((out - ref).norm() / ref.norm()).item() < 1e-2
