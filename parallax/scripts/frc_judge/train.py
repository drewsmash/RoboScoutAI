#!/usr/bin/env python3
"""Fine-tune Gemma 4 (E2B or E4B) with LoRA/QLoRA as the unified multi-task FRC Judge.

Key design choices (aligned with gemma.ai/tuning/ and SystemOne decision calibration):
  - Single-token choice supervision using ``logits_to_keep=1`` (avoids materializing
    the full [seq_len, 262k] logits tensor — huge VRAM & speed win on an RTX 3090).
  - Hybrid loss:
      * When Jev soft probabilities are present: ``0.25 * CE_vocab + 0.75 * KL_options``
        (keeps >99% mass on valid option letters while distilling calibrated probabilities
        and tentative-read uncertainty!).
      * When hard ground truth is present (Claude gold, equipment negs, lineup cards,
        missing-true synth): ``0.50 * CE_vocab + 0.50 * CE_options(label_smoothing=0.02)``.
  - Vision encoder frozen by default per gemma.ai/tuning/ (optional ``--vision-lora`` to
    also adapt vision attention layers); LoRA targets language decoder projections only
    (never the audio encoder).
  - Light data augmentation on single-crop tasks (brightness/contrast/JPEG/border jitter).
  - Periodic validation on data/frc_judge/val.jsonl; saves best LoRA adapter by val score.

Example (RTX 3090, 24 GB):
  # E2B bf16 LoRA (~12-14 GB VRAM):
  .venv-gemma4/bin/python scripts/frc_judge/train.py \
      --model google/gemma-4-E2B-it --out checkpoints/frc_judge_e2b

  # E4B 4-bit QLoRA (~10-13 GB VRAM):
  .venv-gemma4/bin/python scripts/frc_judge/train.py \
      --model google/gemma-4-E4B-it --load-in-4bit --out checkpoints/frc_judge_e4b_qlora
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.frc_judge.eval_multitask import eval_model_on_rows, prep_jev_pil  # noqa: E402
from scripts.frc_judge.prompt import (  # noqa: E402
    build_choice_messages,
    pick_max_soft_tokens,
    resolve_letter_token_ids,
)


from torch.utils.data import DataLoader, Dataset


class JudgeDataset(Dataset):
    def __init__(self, rows: list[dict], processor, max_soft_tokens: int, seed: int):
        self.rows = rows
        self.processor = processor
        self.max_soft_tokens = max_soft_tokens
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        ex = self.rows[idx]
        rng = random.Random(self.seed + idx * 1009 + random.randint(0, 1_000_000))
        try:
            imgs = load_train_images(ex, rng)
        except Exception as e:
            return {"error": str(e)}
        messages, option_ids, option_letters = build_choice_messages(
            ex["state"], imgs, ex["question"]
        )
        soft_tokens = pick_max_soft_tokens(imgs, self.max_soft_tokens)
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(
            text=prompt_text,
            images=list(imgs.values()),
            return_tensors="pt",
            images_kwargs={"max_soft_tokens": soft_tokens},
        )
        return {
            "inputs": dict(inputs),
            "option_ids": option_ids,
            "option_letters": option_letters,
            "target": ex["target"],
            "soft_probs": ex.get("soft_probs"),
            "weight": ex.get("weight", 1.0),
        }


def _collate_single(batch):
    return batch[0]


def augment_pil(img: Image.Image, rng: random.Random) -> Image.Image:
    """Light photometric + compression jitter for single-crop bumper/classify training."""
    w, h = img.size
    if rng.random() < 0.4 and w >= 40 and h >= 30:
        dx = int(rng.uniform(0.0, 0.05) * w)
        dy = int(rng.uniform(0.0, 0.05) * h)
        if w - 2 * dx >= 24 and h - 2 * dy >= 16:
            img = img.crop((dx, dy, w - dx, h - dy))
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.82, 1.18))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.82, 1.18))
    if rng.random() < 0.3:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(60, 92))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def load_train_images(ex: dict, rng: random.Random) -> dict[str, Image.Image]:
    imgs = {}
    for ref, rel in ex["images"].items():
        im = Image.open(REPO / rel).convert("RGB")
        if ex["task"] in ("bumper", "classify"):
            im = augment_pil(im, rng)
            im = prep_jev_pil(im)
        imgs[ref] = im
    return imgs


def select_lora_target_modules(model, include_vision: bool = False) -> list[str]:
    """Find exact language-decoder linear module suffixes (excluding audio/lm_head)."""
    decoder_leafs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) and "Linear4bit" not in type(mod).__name__:
            continue
        if "audio" in name or "lm_head" in name or "embed" in name:
            continue
        is_vision = "vision" in name
        if is_vision and not include_vision:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in decoder_leafs:
            targets.add(name)
    return sorted(targets)


def compute_choice_loss(
    last_logits: torch.Tensor,
    option_ids: list[str],
    option_letters: list[str],
    letter_ids: dict[str, int],
    target_id: str,
    soft_probs: dict[str, float] | None,
    weight: float,
) -> tuple[torch.Tensor, bool]:
    """Single-token hybrid CE + soft-KL loss on the last prompt position."""
    device = last_logits.device
    opt_tids = torch.tensor(
        [letter_ids[ltr] for ltr in option_letters], device=device, dtype=torch.long
    )
    opt_logits = last_logits.index_select(0, opt_tids)
    tgt_idx = option_ids.index(target_id)
    tgt_vocab_id = opt_tids[tgt_idx].unsqueeze(0)

    loss_vocab = F.cross_entropy(last_logits.unsqueeze(0), tgt_vocab_id)

    if soft_probs:
        p_vec = torch.tensor(
            [max(0.0, float(soft_probs.get(oid, 0.0))) for oid in option_ids],
            device=device,
            dtype=torch.float32,
        )
        p_vec = p_vec / p_vec.sum().clamp_min(1e-8)
        log_q = F.log_softmax(opt_logits, dim=-1)
        loss_opt = F.kl_div(log_q, p_vec, reduction="sum")
        loss = 0.25 * loss_vocab + 0.75 * loss_opt
    else:
        loss_opt = F.cross_entropy(
            opt_logits.unsqueeze(0),
            torch.tensor([tgt_idx], device=device, dtype=torch.long),
            label_smoothing=0.02,
        )
        loss = 0.50 * loss_vocab + 0.50 * loss_opt

    pred_idx = int(opt_logits.argmax().item())
    return loss * float(weight), (pred_idx == tgt_idx)


def val_composite_score(scores: dict) -> float:
    """Weighted score emphasizing bumper accuracy, low wrong/FP rate, and lineup accuracy."""
    b = scores.get("bumper", {})
    l = scores.get("lineup", {})
    a = scores.get("audit", {})
    b_score = b.get("leg_acc", b.get("acc", 0.0)) - 2.0 * b.get("leg_wrong_rate", 0.0) - 1.5 * b.get("neg_fp_rate", 0.0)
    l_score = l.get("acc", 0.0) - 1.0 * l.get("pos_wrong_rate", 0.0)
    a_score = a.get("acc", 0.0)
    parts = [(0.60, b_score if b else None), (0.25, l_score if l else None), (0.15, a_score if a else None)]
    active = [(w, s) for w, s in parts if s is not None]
    if not active:
        return 0.0
    wsum = sum(w for w, _ in active)
    return sum(w * s for w, s in active) / wsum


def main() -> None:
    from dotenv import load_dotenv
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    load_dotenv(REPO / ".env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--train-jsonl", type=Path, default=REPO / "data/frc_judge/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=REPO / "data/frc_judge/val.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--vision-lora", action="store_true", help="Also apply LoRA to vision tower attention")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Optional existing PEFT adapter to continue training")
    ap.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 QLoRA")
    ap.add_argument("--max-soft-tokens", type=int, default=280)
    ap.add_argument("--eval-every", type=int, default=150, help="Optimizer steps between val evals")
    ap.add_argument("--val-limit", type=int, default=350, help="Val subset size for fast mid-run evals")
    ap.add_argument("--num-workers", type=int, default=0, help="CPU prefetch workers (0 = zero fork RAM)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in args.train_jsonl.open() if l.strip()]
    val_rows = [json.loads(l) for l in args.val_jsonl.open() if l.strip()]
    if args.val_limit > 0 and len(val_rows) > args.val_limit:
        # Stratified subset across tasks
        rng_v = random.Random(args.seed)
        val_eval_rows = list(val_rows)
        rng_v.shuffle(val_eval_rows)
        val_eval_rows = val_eval_rows[: args.val_limit]
    else:
        val_eval_rows = val_rows

    print(f"[train] model={args.model} 4bit={args.load_in_4bit} vision_lora={args.vision_lora} "
          f"train={len(train_rows)} val_eval={len(val_eval_rows)}", flush=True)

    device = torch.device("cuda")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    letter_ids = resolve_letter_token_ids(processor.tokenizer)

    load_kw = {"dtype": torch.bfloat16, "local_files_only": True, "low_cpu_mem_usage": True}
    if args.load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kw["device_map"] = {"": 0}
        # Official gemma-trainer QLoRA dtype guard for multimodal masked_scatter
        _orig_ms = torch.Tensor.masked_scatter
        def _patched_ms(self, mask, source):
            if self.dtype != source.dtype:
                source = source.to(self.dtype)
            return _orig_ms(self, mask, source)
        torch.Tensor.masked_scatter = _patched_ms
    else:
        load_kw["device_map"] = {"": "cuda:0"}

    model = AutoModelForMultimodalLM.from_pretrained(args.model, **load_kw)
    # Note: do NOT call PEFT's prepare_model_for_kbit_training() on Gemma 4 E2B/E4B —
    # it casts the 5.25 GiB bf16 embed_tokens_per_layer table to fp32 (+10.5 GiB OOM!).
    # Freeze base weights in bf16 and enable gradient checkpointing + input grads directly.
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.init_adapter:
        from peft import PeftModel
        print(f"[train] resuming LoRA adapter from {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        targets = select_lora_target_modules(model, include_vision=args.vision_lora)
        print(f"[train] targeting {len(targets)} linear modules (first 3: {targets[:3]})", flush=True)
        peft_kw = dict(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        if not args.vision_lora:
            peft_kw["exclude_modules"] = r"model\.(vision_tower|audio_tower)\..*"
        peft_cfg = LoraConfig(**peft_kw)
        model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    # Optimizer (paged 8-bit AdamW saves ~1-2 GB VRAM)
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
        print("[train] optimizer: PagedAdamW8bit", flush=True)
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        print("[train] optimizer: AdamW", flush=True)

    total_micro = int(round(len(train_rows) * args.epochs))
    total_steps = max(1, total_micro // args.grad_accum)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    log_path = args.out / "train_log.jsonl"
    (args.out / "config.json").write_text(json.dumps({
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "total_steps": total_steps,
    }, indent=2) + "\n")

    # Initial step-0 baseline val check
    print("[train] running step-0 val baseline...", flush=True)
    base_scores, _ = eval_model_on_rows(
        model, processor, letter_ids, val_eval_rows, device, args.max_soft_tokens
    )
    best_val = val_composite_score(base_scores)
    print(f"[val step=0] composite={best_val:.4f} scores={json.dumps(base_scores)}", flush=True)
    with log_path.open("a") as lf:
        lf.write(json.dumps({"step": 0, "val_composite": round(best_val, 4), "val": base_scores}) + "\n")

    rng = random.Random(args.seed)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    micro_in_step = 0
    loss_acc = 0.0
    corr_acc = 0
    t_log = time.time()
    step_times = []

    epoch_idx = 0
    done = False
    while not done:
        ds = JudgeDataset(train_rows, processor, args.max_soft_tokens, args.seed + epoch_idx * 7919)
        loader = DataLoader(
            ds,
            batch_size=1,
            shuffle=True,
            num_workers=args.num_workers,
            prefetch_factor=2 if args.num_workers > 0 else None,
            collate_fn=_collate_single,
            pin_memory=False,
        )
        for item in loader:
            if "error" in item:
                print(f"[warn] image load failed: {item['error']}", flush=True)
                continue

            inputs = {
                k: v.to(device, non_blocking=True) if hasattr(v, "to") else v
                for k, v in item["inputs"].items()
            }

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs, logits_to_keep=1, use_cache=False)
                last_logits = out.logits[0, -1, :].float()
                loss, is_corr = compute_choice_loss(
                    last_logits,
                    item["option_ids"],
                    item["option_letters"],
                    letter_ids,
                    item["target"],
                    item["soft_probs"],
                    item["weight"],
                )

            (loss / args.grad_accum).backward()
            loss_acc += float(loss.detach().item())
            corr_acc += int(is_corr)
            micro_in_step += 1

            if micro_in_step >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_loss = loss_acc / micro_in_step
                avg_acc = corr_acc / micro_in_step
                dt = time.time() - t_log
                step_times.append(dt)
                t_log = time.time()
                loss_acc = 0.0
                corr_acc = 0
                micro_in_step = 0

                if opt_step % 10 == 0 or opt_step == 1:
                    lr_now = scheduler.get_last_lr()[0]
                    vram = torch.cuda.max_memory_allocated() / 2**30
                    eta_m = (total_steps - opt_step) * (sum(step_times[-20:]) / len(step_times[-20:])) / 60.0
                    print(
                        f"[step {opt_step:4d}/{total_steps}] loss={avg_loss:.4f} acc={avg_acc:.3f} "
                        f"lr={lr_now:.2e} {dt:.1f}s/step vram_peak={vram:.1f}GiB eta={eta_m:.1f}m",
                        flush=True,
                    )
                    with log_path.open("a") as lf:
                        lf.write(json.dumps({
                            "step": opt_step, "loss": round(avg_loss, 4),
                            "train_acc": round(avg_acc, 4), "lr": lr_now, "step_s": round(dt, 2),
                        }) + "\n")

                if opt_step % args.eval_every == 0 or opt_step >= total_steps:
                    val_scores, _ = eval_model_on_rows(
                        model, processor, letter_ids, val_eval_rows, device, args.max_soft_tokens
                    )
                    comp = val_composite_score(val_scores)
                    is_best = comp > best_val
                    if is_best:
                        best_val = comp
                        model.save_pretrained(args.out / "best")
                        processor.save_pretrained(args.out / "best")
                    model.save_pretrained(args.out / "last")
                    processor.save_pretrained(args.out / "last")
                    print(
                        f"[val step={opt_step}] composite={comp:.4f} {'*BEST*' if is_best else ''} "
                        f"scores={json.dumps(val_scores)}",
                        flush=True,
                    )
                    with log_path.open("a") as lf:
                        lf.write(json.dumps({
                            "step": opt_step, "val_composite": round(comp, 4),
                            "best": is_best, "val": val_scores,
                        }) + "\n")
                    model.train()

                if opt_step >= total_steps:
                    done = True
                    break
        epoch_idx += 1

    print(f"[train] DONE. best_val={best_val:.4f} saved to {args.out / 'best'}", flush=True)


if __name__ == "__main__":
    main()
