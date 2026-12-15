#!/usr/bin/env python3
"""Back-fill floor-fuel density for already-processed matches, then upload to Drive.

Runs only the floor-fuel tracker (scripts/floor_fuel_run.py) on an existing
complete replay per match: it reuses that replay's calibrations and robot boxes
and re-reads the source video, so nothing else (YOLO robots, SAM3, labels) is
re-run. Shot/pass launch detection is off by default (--launches to add it).

Per match it writes, under --out-dir (default data/floor_fuel/<event>/):
  <match_key>.json.gz     full 2 Hz density grids + clusters + pieces (sparse u8)
  <match_key>_zones.csv   per-snapshot zone summary (mass, densities, pieces)
and uploads both to Drive at <event>/floor_fuel/ (GDRIVE_FOLDER_ID in .env).

  .venv/bin/python scripts/floor_fuel_batch.py 2026cur --match 2026cur_qm8
  .venv/bin/python scripts/floor_fuel_batch.py 2026cur --match 2026cur_qm8 --match 2026cur_qm11
  .venv/bin/python scripts/floor_fuel_batch.py 2026cur --list          # show chosen replays only

Shots + passes only (current gates: corner fusion + pass gate), visible on /scouting:
  .venv/bin/python scripts/floor_fuel_batch.py 2026cabl --all --launches --sidecar --workers 3
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from web.scouting import loader  # noqa: E402

ZONES = ("blue_alliance", "neutral", "red_alliance")
ZONE_FIELDS = ("mass", "mean_density", "obs_frac", "occupied_frac",
               "clear_frac", "sparse_frac", "dense_frac", "piece_count")


def choose_replays(db: Path, event_key: str) -> dict:
    """{match_key: row} — the scouting export's best replay, restricted to runs
    on the match's original video (the basename most runs used) that still have
    their source video, meta.json and draw.jsonl.gz on disk. This skips A/B runs
    on re-encoded / simulated copies of the video."""
    conn = sqlite3.connect(str(db))
    try:
        cands = loader.candidate_replays(conn, event_key)
    finally:
        conn.close()
    out = {}
    for mk, rows in cands.items():
        names = collections.Counter(os.path.basename(r.get("source_video_path") or "") for r in rows)
        orig = names.most_common(1)[0][0] if names else ""
        ok = []
        for r in rows:
            src = r.get("source_video_path") or ""
            rd = REPO / "web" / "replays" / r["id"]
            if (os.path.basename(src) == orig and Path(src).is_file()
                    and (rd / "meta.json").is_file() and (rd / "draw.jsonl.gz").is_file()):
                ok.append(r)
        row, _meta, _legacy = loader.pick_replay(ok)
        if row:
            out[mk] = row
    return out


def write_zone_csv(doc: dict, path: Path) -> int:
    frames = doc.get("frames") or []
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_num", "t_match", "period", "remaining", "n_clusters", "n_pieces"]
                   + [f"{z}_{f}" for z in ZONES for f in ZONE_FIELDS])
        for fr in frames:
            zones = fr.get("zones") or {}
            w.writerow([fr.get("frame_num"), fr.get("t_match"), fr.get("period"), fr.get("remaining"),
                        len(fr.get("clusters") or ()), len(fr.get("pieces") or ())]
                       + [(zones.get(z) or {}).get(f) for z in ZONES for f in ZONE_FIELDS])
    return len(frames)


def run_one(event_key: str, mk: str, row: dict, out_dir: Path, a) -> dict:
    import floor_fuel_run as ffr  # scripts/floor_fuel_run.py

    out_json = out_dir / f"{mk}.json.gz"
    args = SimpleNamespace(
        replay=row["id"], replay_dir=None, db=str(a.db), video=None, out=str(out_json),
        diag_dir=(str(out_dir / "diag" / mk) if a.diag else None), diag_times="2,18,50,95,135",
        sample_hz=2.0, cell_m=0.25, burst_frames=3, burst_quantile=0.0, grazing_exp=0.75,
        ema_tau_s=0.60, main_only=False, persons=True, no_launches=not a.launches,
        no_yolo_pieces=False, no_high_hz=False,
        # Shot/pass settings = floor_fuel_run.py's CLI defaults (the live knob defaults):
        # corner-camera shot fusion and the pass gate ON, the measured-neutral experiments OFF.
        corners=True, pass_gate=True, stream_floor=False, roi_wide=False, hidden_shooter=False,
    )
    res = ffr.run_replay(args)
    doc = json.load(gzip.open(out_json, "rt"))
    out_csv = out_dir / f"{mk}_zones.csv"
    res["n_rows_csv"] = write_zone_csv(doc, out_csv)
    res["match_key"] = mk
    res["csv_path"] = str(out_csv)
    if a.sidecar:
        # /scouting reads shots, passes and point attribution only from the replay's own
        # floor_fuel.json.gz (or data/fuel_attribution/), never from the back-fill dir.
        side = REPO / "web" / "replays" / row["id"] / "floor_fuel.json.gz"
        if side.is_file():
            shutil.copy2(side, side.with_name(side.name + ".pre_batch.bak"))
        shutil.copy2(out_json, side)
        res["sidecar"] = str(side)
    return res


def upload_one(event_key: str, mk: str, out_dir: Path) -> str:
    """Upload one match's doc + zone CSV (called from the parent only: parallel uploads
    into a Drive folder that does not exist yet create duplicate same-name folders)."""
    from web import gdrive_upload as gd
    for p in (out_dir / f"{mk}.json.gz", out_dir / f"{mk}_zones.csv"):
        gd._copyto(p, f"{event_key}/floor_fuel/{p.name}", timeout=600)
    return f"{event_key}/floor_fuel/"


def _run_task(payload: tuple) -> tuple:
    event_key, mk, row, out_dir, a = payload
    t0 = time.time()
    try:
        res = run_one(event_key, mk, row, out_dir, a)
    except Exception as e:
        traceback.print_exc()
        return mk, None, f"{type(e).__name__}: {e}"
    res["wall_s"] = round(time.time() - t0, 1)
    res["done_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return mk, res, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event_key")
    ap.add_argument("--match", action="append", default=[], help="match key (repeatable)")
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--all", action="store_true", help="every match with a usable replay")
    ap.add_argument("--list", action="store_true", help="print the chosen replay per match and exit")
    ap.add_argument("--launches", action="store_true", help="also run shot/pass launch detection")
    ap.add_argument("--diag", action="store_true", help="save diagnostic PNGs per match")
    ap.add_argument("--no-upload", dest="upload", action="store_false")
    ap.add_argument("--skip-existing", action="store_true", help="skip matches already in --out-dir")
    ap.add_argument("--sidecar", action="store_true",
                    help="also write each doc into its replay dir as floor_fuel.json.gz (backs up an "
                         "existing one to .pre_batch.bak) so /scouting shows its shots and passes")
    ap.add_argument("--workers", type=int, default=1, help="matches run in parallel (each ~2-3 GB RAM)")
    a = ap.parse_args()

    if a.upload:
        from web import gdrive_upload as gd
        cfg = gd.config()  # also loads .env
        if not cfg["configured"]:
            sys.exit(f"Drive upload not configured: {cfg}")

    chosen = choose_replays(Path(a.db), a.event_key)
    if a.list:
        for mk in sorted(chosen, key=lambda k: (len(k), k)):
            r = chosen[mk]
            print(f"{mk:18s} {r['id']}  {r['created_at']}  {os.path.basename(r['source_video_path'])}")
        print(f"{len(chosen)} matches")
        return

    out_dir = Path(a.out_dir) if a.out_dir else REPO / "data" / "floor_fuel" / a.event_key
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    matches = list(a.match)
    if a.all:
        matches += [mk for mk in sorted(chosen, key=lambda k: (len(k), k)) if mk not in matches]
    failed = 0
    todo = []
    for mk in matches:
        row = chosen.get(mk)
        if row is None:
            print(f"[{mk}] SKIP: no usable replay (needs original video + meta + draw)", flush=True)
            failed += 1
            continue
        if a.skip_existing and (out_dir / f"{mk}.json.gz").is_file() and mk in manifest:
            print(f"[{mk}] skip (exists)", flush=True)
            continue
        todo.append((a.event_key, mk, row, out_dir, a))

    def _finish(mk, res, err):
        nonlocal failed
        if err:
            print(f"[{mk}] FAILED: {err}", flush=True)
            failed += 1
            return
        if a.upload:
            try:
                res["drive"] = upload_one(a.event_key, mk, out_dir)
            except Exception as e:  # keep the result; scripts/upload_gdrive.py can re-send
                res["drive_error"] = f"{type(e).__name__}: {e}"
        manifest[mk] = res
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"[{mk}] done: {json.dumps(res)}", flush=True)

    if a.workers <= 1:
        for task in todo:
            print(f"[{task[1]}] replay {task[2]['id']} ...", flush=True)
            _finish(*_run_task(task))
    else:
        import concurrent.futures as cf
        import multiprocessing as mp
        # spawn: each worker opens its own CUDA context (the YOLO models) cleanly
        with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = []
            for task in todo:
                print(f"[{task[1]}] replay {task[2]['id']} queued", flush=True)
                futs.append(ex.submit(_run_task, task))
            for fut in cf.as_completed(futs):
                _finish(*fut.result())

    if a.upload and manifest:
        from web import gdrive_upload as gd
        gd._copyto(manifest_path, f"{a.event_key}/floor_fuel/manifest.json", timeout=120)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
