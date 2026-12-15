#!/usr/bin/env python3
"""Batched BF16 VLM teacher labeler for Vast.ai (Qwen3-VL-32B-Instruct via transformers).

Uses the container's existing CUDA PyTorch with transformers BF16 + SDPA batched
generation (zero vLLM dependency conflicts; 923 strips @ batch 12 takes ~4 min on A100 80GB).
Evaluates teacher accuracy on the 2026cur_qm84_cal calibration subset and writes
<out>/vlm_labels.json + <out>/cal_report.json.
"""
from __future__ import annotations

import argparse
import json
import re
import tarfile
import time
from pathlib import Path

import torch
from PIL import Image

PROMPT = (
    "This side-by-side image shows a robot (marked by a CYAN box) over ~0.8 seconds in an FRC robotics match:\n"
    "- LEFT panel: 4 sequential RGB video frames (t1..t4).\n"
    "- RIGHT panel: 5-frame inter-field YELLOW-BALL MOTION MAP (horizontally flipped so the robot's target direction "
    "is ALWAYS to the RIGHT, shown by the orange arrow at top-right). Static floor balls are removed; "
    "other robots/people are shaded blue-grey; moving yellow balls appear as paired dots moving from "
    "BRIGHT GREEN (at t0) to BRIGHT ORANGE (1/60s later).\n\n"
    "Task: Decide if the CYAN-BOXED robot is actively LAUNCHING/SHOOTING/PASSING yellow balls toward the RIGHT.\n"
    "How to tell from the RIGHT motion panel:\n"
    "- launching=true: You see a rising stream or parabolic arc of GREEN->ORANGE ball pairs emerging UPWARD and "
    "RIGHTWARD out of the top/right of the CYAN box (orange dot above/right of green dot, forming an arc or cluster above the cyan box).\n"
    "- launching=false: The space above the cyan box is mostly black/empty, OR motion is only inside/below the cyan box, "
    "OR balls are only falling downward (orange below green), OR the arc clearly originates from a DIFFERENT blue-grey robot box.\n\n"
    'Respond ONLY with compact JSON: {"launching": true or false, "confidence": 0.0 to 1.0, "arc": "none"|"high"|"low"}'
)


def _parse_json(txt: str) -> dict:
    m = re.search(r"\{.*?\}", txt, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            return {
                "launching": bool(d.get("launching", False)),
                "confidence": float(d.get("confidence", 0.5)),
                "arc": str(d.get("arc", "none")),
            }
        except Exception:
            pass
    low = txt.lower()
    is_yes = ("true" in low or '"yes"' in low) and "false" not in low
    return {"launching": is_yes, "confidence": 0.5, "arc": "unknown"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct")
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    extract_dir = work / "unpacked"
    if not (extract_dir / "manifest.json").is_file():
        with tarfile.open(args.tar, "r") as tf:
            tf.extractall(extract_dir)

    manifest = json.loads((extract_dir / "manifest.json").read_text())
    print(f"Loaded {len(manifest)} strips; loading {args.model} on {torch.cuda.get_device_name(0)}...", flush=True)

    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 256, max_pixels=768 * 384)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s; labeling...", flush=True)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    results = {}
    bs = args.batch_size
    for i in range(0, len(manifest), bs):
        chunk = manifest[i:i + bs]
        imgs, valid_ids = [], []
        for rec in chunk:
            img_p = extract_dir / "strips" / f"{rec['id']}.jpg"
            if not img_p.is_file():
                continue
            imgs.append(Image.open(img_p).convert("RGB"))
            valid_ids.append(rec["id"])
        if not imgs:
            continue
        inputs = processor(
            text=[prompt_text] * len(imgs),
            images=imgs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        in_len = inputs["input_ids"].shape[1]
        texts = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for cid, raw in zip(valid_ids, texts):
            raw = raw.strip()
            parsed = _parse_json(raw)
            parsed["raw"] = raw[:160]
            results[cid] = parsed

        done = min(i + bs, len(manifest))
        if done % (bs * 4) == 0 or done == len(manifest):
            print(f"  labeled {done}/{len(manifest)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    (work / "vlm_labels.json").write_text(json.dumps(results, indent=1))

    cal = [r for r in manifest if r["match"] == "2026cur_qm84_cal" and r["id"] in results]
    def _stats(rows, pos_set):
        tp = fp = fn = tn = 0
        for r in rows:
            gt_pos = r["gt"] in pos_set
            pr_pos = bool(results[r["id"]]["launching"]) and float(results[r["id"]]["confidence"]) >= 0.6
            if gt_pos and pr_pos: tp += 1
            elif (not gt_pos) and pr_pos: fp += 1
            elif gt_pos and (not pr_pos): fn += 1
            else: tn += 1
        p = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * p * rc / max(p + rc, 1e-9)
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "P": round(p, 3), "R": round(rc, 3), "F1": round(f1, 3)}

    cal_rep = {
        "model": args.model,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_total": len(results),
        "n_cal": len(cal),
        "cal_any_launch": _stats(cal, {"firing", "passing"}),
        "cal_shooting": _stats([r for r in cal if r["gt"] != "passing"], {"firing"}),
        "cal_passing": _stats([r for r in cal if r["gt"] != "firing"], {"passing"}),
        "unlabeled_pos": sum(1 for r in manifest if r["match"] != "2026cur_qm84_cal"
                             and r["id"] in results and results[r["id"]]["launching"]),
        "unlabeled_pass_pos": sum(1 for r in manifest if r["match"] != "2026cur_qm84_cal"
                                  and r["kind"] == "passing" and r["id"] in results and results[r["id"]]["launching"]),
    }
    (work / "cal_report.json").write_text(json.dumps(cal_rep, indent=2))
    print(json.dumps(cal_rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
