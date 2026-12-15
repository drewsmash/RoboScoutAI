#!/usr/bin/env python
"""Apply the label_fill naming pass to an already-finalised replay.

Runs web/field/label_fill (the label_fill knob) on a replay finalised without
it: no reader, no API calls, no GPU. The replay's final labels are the input;
unnamed robot rows take a team from their own slot run, unconfirmed (HUD
"1234?"). Existing labels never change.

Usage
-----
    .venv/bin/python scripts/label_fill_replay.py --replay 9b8bbb8f --dry-run
    .venv/bin/python scripts/label_fill_replay.py --replay 9b8bbb8f --mode persist --render
    .venv/bin/python scripts/label_fill_replay.py --replay 9b8bbb8f --force   # redo from backup
    # from a worktree, against the main checkout's replays and DB:
    .venv/bin/python scripts/label_fill_replay.py --replay 9b8bbb8f --dry-run \\
        --replays-dir ~/AI/frc-vision-scorer/web/replays --db ~/AI/frc-vision-scorer/frc_scorer.db

What it writes (not with --dry-run, which prints the stats and the segment
preview only):
  * meta.json, atomically; the first run keeps the original as
    meta.prelabelfill.json next to it (never overwritten);
  * summary.label_fill = the pass's stats + "offline": true, and the meta
    events on filled rows re-stamped from the frames;
  * the replay's match_robot_identity_segment rows: unnamed rows holding
    fills are split (label_fill.patch_segments, source label_fill_<mode>);
    the rows as the first run found them are kept as
    segments.prelabelfill.json;
  * with --render, hud.mp4 via web.hud_render.run.

Refused (exit 2): an unknown or ambiguous replay id, and a replay already
filled (summary.label_fill from this script, or from a live run with the knob
on; a live run that failed or ran with "off" does not count). --force redoes
an offline fill from the backups, in any mode; a live fill has no backup and
cannot be redone here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from web.field import label_fill as lf  # noqa: E402

REPLAYS_DIR = REPO / "web" / "replays"
BACKUP_NAME = "meta.prelabelfill.json"
SEG_BACKUP_NAME = "segments.prelabelfill.json"


class Refused(Exception):
    """The replay cannot be filled; the message says why."""


def find_replay(replays_dir: Path, replay: str) -> Path:
    """The replay directory for an id or unique id prefix."""
    exact = replays_dir / replay
    if (exact / "meta.json").exists():
        return exact
    hits = sorted(d for d in replays_dir.glob(replay + "*") if (d / "meta.json").exists())
    if not hits:
        raise Refused(f"no replay {replay!r} in {replays_dir}")
    if len(hits) > 1:
        raise Refused(f"replay prefix {replay!r} is ambiguous ({len(hits)} replays)")
    return hits[0]


def check_fillable(meta: dict) -> None:
    done = (meta.get("summary") or {}).get("label_fill")
    if not isinstance(done, dict) or done.get("mode") in (None, "off") or done.get("error"):
        return
    if done.get("offline"):
        raise Refused(f"already filled offline ({done['mode']}); --force redoes it "
                      f"from {BACKUP_NAME}")
    raise Refused(f"already filled live (label_fill {done['mode']}); a live fill has no "
                  "backup to redo it from")


def fill_meta(meta: dict, mode: str) -> tuple:
    """Fill ``meta`` in place. Returns (fills, summary.label_fill)."""
    frames = meta["frames"]
    fills, stats = lf.apply_label_fill(frames, mode)
    stats["events_restamped"] = lf.restamp_filled_events(frames, meta.get("events") or [], fills)
    stats["offline"] = True
    meta.setdefault("summary", {})["label_fill"] = stats
    return fills, stats


def patch_rows(rows: list, frames: list, fills: list, mode: str) -> list:
    """Stored segment rows (get_match_identity_segments) with the fills
    written in, flattened back to replace_match_identity_segments rows."""
    by_slot: dict = {}
    for r in rows:
        by_slot.setdefault(int(r["slot"]), []).append(dict(r))
    patched = lf.patch_segments(by_slot, frames, fills, lf.SOURCE[mode])
    label = lambda sid: f"{'B' if sid < 3 else 'R'}{sid % 3 + 1}"  # noqa: E731
    return [{"slot": sid, "slot_label": r.get("slot_label") or label(sid),
             "start_frame": r["start_frame"], "end_frame": r["end_frame"],
             "team_number": r["team_number"], "confirmed": r["confirmed"],
             "score": r["score"], "source": r.get("source")}
            for sid, srows in sorted(patched.items()) for r in srows]


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def load_segments(replay_id: str) -> list:
    from web import database
    return asyncio.run(database.get_match_identity_segments(replay_id))


def store_segments(replay_id: str, rows: list) -> None:
    from web import database
    asyncio.run(database.replace_match_identity_segments(replay_id, rows))


def render(replay_id: str) -> tuple:
    from web import database, hud_render
    return hud_render.run(replay_id, db_path=database.DB_PATH)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replay", required=True, help="replay id or unique prefix")
    ap.add_argument("--mode", choices=("bracketed", "persist"), default="bracketed")
    ap.add_argument("--dry-run", action="store_true", help="report the fill, write nothing")
    ap.add_argument("--render", action="store_true", help="re-render hud.mp4 afterwards")
    ap.add_argument("--force", action="store_true",
                    help=f"redo an offline fill from {BACKUP_NAME}")
    ap.add_argument("--replays-dir", type=Path, default=REPLAYS_DIR,
                    help=f"replay directories (default {REPLAYS_DIR})")
    ap.add_argument("--db", type=Path, default=None,
                    help="SQLite DB (default: the one web/database.py uses)")
    args = ap.parse_args(argv)
    from web import database
    if args.db is not None:
        database.DB_PATH = args.db
    try:
        d = find_replay(args.replays_dir, args.replay)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2
    rid = d.name
    meta_p, backup, seg_backup = d / "meta.json", d / BACKUP_NAME, d / SEG_BACKUP_NAME
    meta = json.loads(meta_p.read_text())
    redo = False
    try:
        try:
            check_fillable(meta)
        except Refused:
            done = (meta.get("summary") or {}).get("label_fill") or {}
            if not (args.force and done.get("offline")):
                raise
            if not backup.exists():
                raise Refused(f"--force needs {backup}, which is missing")
            meta = json.loads(backup.read_text())
            check_fillable(meta)
            redo = True
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2
    fills, stats = fill_meta(meta, args.mode)
    label = (meta.get("summary") or {}).get("match_label") or ""
    print(f"replay {rid[:8]} {label} {args.mode}: " + json.dumps(stats))

    seg_rows = None
    try:
        if redo and seg_backup.exists():
            seg_rows = json.loads(seg_backup.read_text())
        else:
            if redo:
                print(f"WARNING: {seg_backup.name} missing: patching the stored rows, which "
                      "still hold the earlier fill")
            seg_rows = load_segments(rid)
    except Exception as e:
        print(f"WARNING: segment rows not read ({type(e).__name__}: {e}); they stay as they are")
    patched = None
    if seg_rows:
        patched = patch_rows(seg_rows, meta["frames"], fills, args.mode)
        n = sum(1 for r in patched if r["source"] == lf.SOURCE[args.mode])
        print(f"segments: {len(seg_rows)} rows -> {len(patched)} ({n} filled)")
    elif seg_rows is not None:
        print("segments: none stored for this replay")

    if args.dry_run:
        print("dry run: nothing written")
        return 0
    if not backup.exists():
        shutil.copy2(meta_p, backup)
    _write_json_atomic(meta_p, meta)
    print(f"wrote {meta_p} (original kept as {backup.name})")
    if seg_rows is not None and not seg_backup.exists():
        _write_json_atomic(seg_backup, seg_rows)
    if patched is not None:
        try:
            store_segments(rid, patched)
            print(f"segments: {len(patched)} rows stored (originals kept as {seg_backup.name})")
        except Exception as e:
            print(f"WARNING: segment rows not stored ({type(e).__name__}: {e}); "
                  "meta.json is filled")
    if args.render:
        code, result = render(rid)
        print(json.dumps(result, default=str))
        return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
