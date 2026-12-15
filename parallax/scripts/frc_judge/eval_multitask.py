#!/usr/bin/env python3
"""Evaluate Gemma 4 (zero-shot or LoRA) on multi-task FRC Judge datasets.

Evaluates any subset of:
  - data/frc_judge/test_gold.jsonl    (Claude-judged gold/b2 on unseen events 2026alhu + 2025casd)
  - data/frc_judge/test_lineup.jsonl  (lineup-card matching on unseen events 2026alhu + 2025casd)
  - data/frc_judge/val.jsonl          (multi-task validation split)

Metrics reported per task:
  - bumper / gold_b2: legible accuracy, wrong-team count & rate, non-legible FP rate, ECE, letter_mass
  - lineup: overall accuracy, positive-row accuracy, wrong-row rate, negative ("none") accuracy
  - overall latency (median ms/example) and GPU memory used.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.frc_judge.prompt import (  # noqa: E402
    build_choice_messages,
    pick_max_soft_tokens,
    resolve_letter_token_ids,
)

ESCAPES = frozenset({"not_robot", "unreadable", "printed", "other", "none", "unsure"})


def prep_jev_pil(img: Image.Image) -> Image.Image:
    """Apply the exact jev_image() 280..1568 px resize/pad rule to a PIL RGB image."""
    w, h = img.size
    scale = 1.0
    if min(w, h) < 280:
        scale = 280.0 / min(w, h)
    if max(w, h) * scale > 1568:
        scale = 1568.0 / max(w, h)
    nw = min(1568, max(1, int(round(w * scale))))
    nh = min(1568, max(1, int(round(h * scale))))
    cw, ch = max(nw, 280), max(nh, 280)
    if (cw, ch) == (w, h):
        return img
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    if (cw, ch) != (nw, nh):
        canvas = Image.new("RGB", (cw, ch), (128, 128, 128))
        canvas.paste(img, ((cw - nw) // 2, (ch - nh) // 2))
        return canvas
    return img


def load_example_images(ex: dict) -> dict[str, Image.Image]:
    imgs = {}
    for ref, rel in ex["images"].items():
        im = Image.open(REPO / rel).convert("RGB")
        if ex["task"] in ("bumper", "classify"):
            im = prep_jev_pil(im)
        imgs[ref] = im
    return imgs


def compute_ece(confs: list[float], corrects: list[bool], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    total = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(1 for i in idx if corrects[i]) / len(idx)
        conf = sum(confs[i] for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(acc - conf)
    return round(ece, 4)


def score_predictions(rows: list[dict], preds: list[dict]) -> dict:
    by_task = defaultdict(list)
    for r, p in zip(rows, preds):
        by_task[r["task"]].append((r, p))

    out = {}
    for task, pairs in sorted(by_task.items()):
        confs, corrs, lats, lmass = [], [], [], []
        for r, p in pairs:
            confs.append(p["conf"])
            corrs.append(p["pred"] == r["target"])
            lats.append(p["ms"])
            lmass.append(p["letter_mass"])

        d = {
            "n": len(pairs),
            "acc": round(sum(corrs) / len(corrs), 4),
            "ece": compute_ece(confs, corrs),
            "letter_mass_med": round(statistics.median(lmass), 4),
            "latency_med_ms": round(statistics.median(lats), 1),
        }
        if task in ("bumper", "audit"):
            leg = [(r, p) for r, p in pairs if r["target"] not in ESCAPES]
            neg = [(r, p) for r, p in pairs if r["target"] in ("unreadable", "not_robot", "printed", "other")]
            if leg:
                leg_right = sum(1 for r, p in leg if p["pred"] == r["target"])
                leg_wrong = sum(1 for r, p in leg if p["pred"] != r["target"] and p["pred"] not in ESCAPES)
                leg_abstain = len(leg) - leg_right - leg_wrong
                d.update({
                    "n_legible": len(leg),
                    "leg_right": leg_right,
                    "leg_wrong": leg_wrong,
                    "leg_abstain": leg_abstain,
                    "leg_acc": round(leg_right / len(leg), 4),
                    "leg_wrong_rate": round(leg_wrong / len(leg), 4),
                })
            if neg:
                fp = sum(1 for r, p in neg if p["pred"] not in ESCAPES)
                d.update({
                    "n_neg": len(neg),
                    "neg_fp": fp,
                    "neg_fp_rate": round(fp / len(neg), 4),
                })
        elif task == "lineup":
            pos = [(r, p) for r, p in pairs if r["target"] not in ("none", "unsure")]
            neg = [(r, p) for r, p in pairs if r["target"] == "none"]
            if pos:
                pos_right = sum(1 for r, p in pos if p["pred"] == r["target"])
                pos_wrong = sum(1 for r, p in pos if p["pred"] != r["target"] and p["pred"] not in ("none", "unsure"))
                d.update({
                    "n_pos": len(pos),
                    "pos_right": pos_right,
                    "pos_wrong_row": pos_wrong,
                    "pos_acc": round(pos_right / len(pos), 4),
                    "pos_wrong_rate": round(pos_wrong / len(pos), 4),
                })
            if neg:
                neg_fp = sum(1 for r, p in neg if p["pred"] not in ("none", "unsure"))
                d.update({
                    "n_neg": len(neg),
                    "neg_fp": neg_fp,
                    "neg_fp_rate": round(neg_fp / len(neg), 4),
                })
        out[task] = d
    return out


def eval_model_on_rows(
    model,
    processor,
    letter_ids: dict[str, int],
    rows: list[dict],
    device,
    default_soft_tokens: int = 280,
) -> tuple[dict, list[dict]]:
    import torch

    model.eval()
    preds = []
    for ex in rows:
        imgs = load_example_images(ex)
        messages, option_ids, option_letters = build_choice_messages(
            ex["state"], imgs, ex["question"]
        )
        soft_tokens = pick_max_soft_tokens(imgs, default_soft_tokens)
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(
            text=prompt_text,
            images=list(imgs.values()),
            return_tensors="pt",
            images_kwargs={"max_soft_tokens": soft_tokens},
        )
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(**inputs, logits_to_keep=1, use_cache=False)
        ms = (time.perf_counter() - t0) * 1000.0
        last_logits = out.logits[0, -1, :].float()
        opt_tid = torch.tensor(
            [letter_ids[ltr] for ltr in option_letters], device=last_logits.device, dtype=torch.long
        )
        opt_logits = last_logits.index_select(0, opt_tid)
        probs = torch.softmax(opt_logits, dim=-1).tolist()
        log_z = torch.logsumexp(last_logits, dim=-1)
        letter_mass = float(torch.exp(torch.logsumexp(opt_logits, dim=-1) - log_z).item())
        best_i = max(range(len(probs)), key=lambda i: probs[i])
        preds.append({
            "pred": option_ids[best_i],
            "conf": round(probs[best_i], 4),
            "probs": dict(zip(option_ids, [round(x, 5) for x in probs])),
            "letter_mass": round(letter_mass, 4),
            "ms": round(ms, 2),
        })
    return score_predictions(rows, preds), preds


def main() -> None:
    import torch
    from dotenv import load_dotenv
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    load_dotenv(REPO / ".env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", nargs="+", required=True, help="JSONL files to evaluate")
    ap.add_argument("--max-soft-tokens", type=int, default=280)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    load_kw = {"dtype": torch.bfloat16, "local_files_only": True}
    if args.load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kw["device_map"] = {"": 0}
    else:
        load_kw["device_map"] = {"": str(device)}

    model = AutoModelForMultimodalLM.from_pretrained(args.model, **load_kw)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        if not args.load_in_4bit:
            model = model.merge_and_unload()
    model.eval()
    letter_ids = resolve_letter_token_ids(processor.tokenizer)
    print(f"[eval] loaded {args.model} (adapter={args.adapter}) GPU={torch.cuda.memory_allocated()/2**30:.2f} GiB",
          flush=True)

    results = {}
    for p_str in args.data:
        p = Path(p_str)
        rows = [json.loads(l) for l in p.open() if l.strip()]
        if args.limit > 0:
            rows = rows[: args.limit]
        t0 = time.time()
        scores, _ = eval_model_on_rows(model, processor, letter_ids, rows, device, args.max_soft_tokens)
        print(f"\n=== {p.name} ({len(rows)} rows, {time.time()-t0:.1f}s) ===")
        print(json.dumps(scores, indent=2), flush=True)
        results[p.name] = scores

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
