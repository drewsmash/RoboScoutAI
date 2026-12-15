"""Live A/B for the camera_segments knob (mid-match camera moves).

Runs full-match jobs on the app server (default localhost:8004, which must serve
the camera-segments branch) for each arm, then scores arms whose match has
ground truth (scripts/score_ground_truth.py, ``force`` alignment: synthetic
videos keep the original frame timing).

Calibration-store hygiene: jobs adopt and save calibration versions / per-match
log entries / drift records for the event (corner per-match step, and with the
knob on, segment versions). A synthetic camera move must never leave a fake
calibration in the event's store, and an A/B must not change the production
chain either way. So every file in web/uploads whose name contains the event key
and starts with ``calibration`` is snapshotted before each arm and restored
after it: changed files are restored from the snapshot, new files are MOVED to
``<out>/quarantine/<arm>/`` (never deleted).

    .venv/bin/python scripts/ab_camera_segments.py --arms arms.json --out data/eval/camera_segments_ab
arms.json: [{"label", "video", "match_key", "event", "cfg": {...}}, ...]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = Path("/home/nick/AI/frc-vision-scorer")   # shared DB / uploads / replays
sys.path.insert(0, str(MAIN))
import scripts.ab_qm8 as ab  # noqa: E402
from scripts.score_ground_truth import score_replay  # noqa: E402

UPLOADS = MAIN / "web" / "uploads"


def snapshot(event: str, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    snap = {}
    for p in UPLOADS.iterdir():
        if p.is_file() and p.name.startswith("calibration") and event in p.name:
            st = p.stat()
            shutil.copy2(p, dest / p.name)
            snap[p.name] = (st.st_size, st.st_mtime_ns)
    return snap


def restore(event: str, snap: dict, snap_dir: Path, quarantine: Path) -> dict:
    moved, restored = [], []
    for p in sorted(UPLOADS.iterdir()):
        if not (p.is_file() and p.name.startswith("calibration") and event in p.name):
            continue
        st = p.stat()
        if p.name not in snap:
            quarantine.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(quarantine / p.name))
            moved.append(p.name)
        elif (st.st_size, st.st_mtime_ns) != snap[p.name]:
            quarantine.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(quarantine / (p.name + ".after")))
            shutil.copy2(snap_dir / p.name, p)
            restored.append(p.name)
    missing = [n for n in snap if not (UPLOADS / n).exists()]
    for n in missing:
        shutil.copy2(snap_dir / n, UPLOADS / n)
    return {"new_quarantined": moved, "restored": restored, "re_created": missing}


def post_job(video: str, match_key: str, cfg: dict) -> str:
    out = subprocess.run(
        ["curl", "-s", "-F", f"video_file=@{video}", "-F", f"match_key={match_key}",
         "-F", f"config_json={json.dumps({'auto_period_only': False, **cfg})}",
         f"http://{ab.HOST}/api/infer"],
        capture_output=True, text=True, timeout=600).stdout
    return json.loads(out)["job_id"]


def meta_summary(job_id: str) -> dict:
    meta = MAIN / "web" / "replays" / job_id / "meta.json"
    try:
        s = json.loads(meta.read_text()).get("summary") or {}
    except (OSError, ValueError):
        return {}
    prov = s.get("provenance") or s
    return {"camera_segments": prov.get("camera_segments") or s.get("camera_segments"),
            "corner_calib": s.get("corner_calib") or prov.get("corner_calib")}


def score(job_id: str) -> dict:
    out = {}
    for period in ("full", "teleop"):
        r = score_replay(job_id, period=period, force=True)
        if "error" in r:
            out[period] = {"error": r["error"]}
            continue
        h, idn = r["headline"], r.get("identity") or {}
        out[period] = {"headline": h, "identity": idn}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="localhost:8004")
    ap.add_argument("--only", default=None, help="comma-separated labels")
    a = ap.parse_args(argv)
    ab.HOST = a.host
    arms = json.loads(Path(a.arms).read_text())
    if a.only:
        keep = set(a.only.split(","))
        arms = [x for x in arms if x["label"] in keep]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    loaded = None
    for arm in arms:
        label, event = arm["label"], arm["event"]
        if loaded != event:
            ab.EVENT_KEY = event
            ab.load_event()
            loaded = event
        snap_dir = out_dir / "snapshots" / label
        snap = snapshot(event, snap_dir)
        t0 = time.time()
        row = {"label": label, "match_key": arm["match_key"], "video": arm["video"],
               "cfg": arm.get("cfg") or {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        print(f"=== {label}: posting {arm['match_key']} cfg={row['cfg']}", flush=True)
        try:
            job_id = post_job(arm["video"], arm["match_key"], row["cfg"])
            row["job_id"] = job_id
            row["status"] = asyncio.run(ab.drive(job_id))
            ab._replay_saved(job_id, tries=40, delay=1.0)
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"
        finally:
            row["calib_restore"] = restore(event, snap, snap_dir,
                                           out_dir / "quarantine" / label)
        row["wall_s"] = round(time.time() - t0, 1)
        if row.get("job_id"):
            row["timings"] = ab.replay_timings(row["job_id"])
            row["summary"] = meta_summary(row["job_id"])
            if arm.get("gt", True):
                row["gt"] = score(row["job_id"])
        with res_path.open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        h = ((row.get("gt") or {}).get("full") or {}).get("headline")
        print(f"=== {label}: {row['status']} in {row['wall_s']:.0f}s; restore "
              f"{ {k: len(v) for k, v in row['calib_restore'].items()} }; GT {h}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
