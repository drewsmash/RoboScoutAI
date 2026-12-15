"""Bumper crops + S1 digit reads for the sizzle reel's Robot Identity beat.

Runs the window-label stage's own student models (web/field/window_student:
the 2026cur bumper detector + S1 digit reader) on every source frame of a
replay window, the same way the stage cuts S1 inputs: detect on one field of
the woven main view, pad each box with the harvester's pad_box, deinterlace
the crop, read it against the match roster with the detector's colour.

    PYTHONPATH=. .venv/bin/python scripts/sizzle_bumper_reads.py --start 71 --end 107

Writes data/demo_reel/sizzle_qm8/bumper_reads_<start>_<end>.json.gz:
{"roster": {...}, "frames": {source_frame: [{box, conf, colour, team, p, probs_top}]}}
(boxes in main-view pixels, the crop is re-cut from the frame at render time).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import demo_reel as dr  # noqa: E402
from web.bumper_register import deinterlace_crop  # noqa: E402
from web.field import window_student as ws  # noqa: E402

REPLAY = "db5e219e-88c3-4cfa-89b7-c93fcfb2ecf8"
OUT_DIR = REPO / "data" / "demo_reel" / "sizzle_qm8"
BATCH = 16


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--no-deinterlace", action="store_true")
    ap.add_argument("--replay", default=None, help="replay id (default: the qm8 sizzle replay)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    global REPLAY, OUT_DIR
    REPLAY = args.replay or REPLAY
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    rp = dr.load_replay(REPLAY)
    main_h = rp.ctx.overhead_height
    ts = [float(f["t"]) for f in rp.frames]
    fns = [int(f["frame_num"]) for f in rp.frames]
    c0 = int(dr.source_position(args.start, ts, fns))
    c1 = int(dr.source_position(args.end, ts, fns)) + 1
    red = [str(t) for t in rp.row.get("red_teams") or []]
    blue = [str(t) for t in rp.row.get("blue_teams") or []]
    if isinstance(rp.row.get("red_teams"), str):
        red = [t for t in json.loads(rp.row["red_teams"])]
        blue = [t for t in json.loads(rp.row["blue_teams"])]
    red = [str(t) for t in red if t]
    # the window stage's own roster (the DB row may miss a team; qm8 has a null)
    stage = (rp.summary.get("window_labels_digit_calls") or {}).get("roster") or []
    if stage:
        red = [t for t in stage if t in red] or stage[:3]
        blue = [t for t in stage if t not in red]
    blue = [str(t) for t in blue if t]
    print(f"[bumpers] frames {c0}..{c1}  red {red}  blue {blue}", flush=True)
    stu = ws.StudentReader()
    deint = not args.no_deinterlace
    reader = dr.SourceReader(rp.src, c0)
    out: dict = {}
    t_start = time.time()
    pend: list = []

    def flush():
        if not pend:
            return
        imgs = [ws.field_frame(m) if deint else m for _, m in pend]
        dets = stu.detect(imgs)
        crops, colours, owners = [], [], []
        for (c, m), d in zip(pend, dets):
            h, w = m.shape[:2]
            rows = out.setdefault(str(c), [])
            for box, conf, colour in d:
                if conf < ws.BUMPER_CONF or min(box[2] - box[0], box[3] - box[1]) < ws.MIN_SIDE_PX:
                    continue
                x0, y0, x1, y1 = ws.pad_box(box, ws.PAD_BUMPER, w, h)
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = m[y0:y1, x0:x1].copy()
                if deint:
                    crop = deinterlace_crop(crop)
                rows.append({"box": [round(float(v), 1) for v in box], "pad": [x0, y0, x1, y1],
                             "conf": round(float(conf), 3), "colour": colour})
                crops.append(crop)
                colours.append(colour)
                owners.append(rows[-1])
        if crops:
            reads = stu.read(crops, [{"red": red, "blue": blue}] * len(crops), colours)
            for row, r in zip(owners, reads):
                pr = sorted(((k, v) for k, v in (r.get("probs") or {}).items()), key=lambda kv: -kv[1])
                row["team"] = r.get("team")
                row["p"] = round(float(r.get("p") or 0.0), 4)
                row["top"] = [[k, round(float(v), 4)] for k, v in pr[:3]]
        pend.clear()

    try:
        for c in range(c0, c1):
            img = reader.get(c)
            pend.append((c, img[:main_h].copy()))
            if len(pend) >= BATCH:
                flush()
            if (c - c0) % 300 == 0:
                print(f"[bumpers] {c - c0}/{c1 - c0}  {time.time() - t_start:.0f} s", flush=True)
        flush()
    finally:
        reader.release()
        stu.close()
    n = sum(len(v) for v in out.values())
    named = sum(1 for v in out.values() for r in v if r.get("team"))
    path = OUT_DIR / f"bumper_reads_{int(args.start)}_{int(args.end)}.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump({"replay": REPLAY, "red": red, "blue": blue, "deinterlace": deint,
                   "s1_model": stu_key if (stu_key := getattr(stu, "model_key", None)) else None,
                   "frames": out}, f)
    print(f"[bumpers] wrote {path}: {len(out)} frames, {n} bumpers, {named} named "
          f"({time.time() - t_start:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
