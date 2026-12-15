#!/usr/bin/env python3
"""Backfill announcer sidecars (data/announcer/{event}/{match}.json) for an
event whose matches were already processed.

For each match: roster + nicknames from TBA, media from the newest complete
replay row in the app DB whose source video still exists (else
data/videos/{match_key}.mp4), then ``web.announcer.run_for_match`` against the
local FRC Judge (Whisper transcript + Gemma extraction).

    .venv/bin/python scripts/announcer_backfill.py --event 2026cur
    .venv/bin/python scripts/announcer_backfill.py --event 2026cur --matches qm8,f1m1 --force

--reextract redoes only the Gemma step (no media, no Whisper) on the EXISTING
docs of --event, from their stored transcripts, with the current extraction
prompt (web.announcer.EXTRACT_VERSION). Docs already at that version are
skipped unless --force; --matches and --limit still apply; TBA is not needed.

    .venv/bin/python scripts/announcer_backfill.py --event 2026cur --reextract

--refilter applies the near-miss backstop (web.announcer.demote_near_misses:
"almost getting stuck" stuck/tipped notes become "other") to the EXISTING docs
of --event and saves only docs that changed. Offline: no judge, no :8004 check,
no TBA, no media. --matches and --limit apply; not combinable with --reextract.

    .venv/bin/python scripts/announcer_backfill.py --event 2026cur --refilter

Matches with a doc are skipped unless --force. A pipeline job on :8004 stops
the judge before tracking, so the script checks /api/job/active before every
match and stops cleanly if a job is running (--allow-busy skips the check).
If the judge is down it is started, and stopped again at the end unless
--keep-judge; a judge that was already running is never stopped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web import announcer, judge_lifecycle, tba  # noqa: E402

DB_PATH = REPO / "frc_scorer.db"          # same file as web/database.py DB_PATH
VIDEOS_DIR = REPO / "data" / "videos"
APP_ACTIVE_JOB_URL = "http://127.0.0.1:8004/api/job/active"


class SetupError(Exception):
    pass


def _get_json(url: str, timeout: float):
    with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as r:
        return json.loads(r.read())


def active_job() -> Optional[dict]:
    """The running :8004 pipeline job, or None (app not running = not busy)."""
    try:
        res = _get_json(APP_ACTIVE_JOB_URL, timeout=2)
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, ValueError):
        return None
    if isinstance(res, dict) and res.get("job_id"):
        return res
    return None


def judge_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/healthz", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _is_local(base_url: str) -> bool:
    return (urllib.parse.urlparse(base_url).hostname or "") in ("127.0.0.1", "localhost")


def full_match_key(event_key: str, name: str) -> str:
    name = name.strip()
    return name if name.startswith(f"{event_key}_") else f"{event_key}_{name}"


def short_name(event_key: str, match_key: str) -> str:
    prefix = f"{event_key}_"
    return match_key[len(prefix):] if match_key.startswith(prefix) else match_key


def replay_media(match_key: str, db_path: Optional[Path] = None) -> Optional[Path]:
    """Source video of the newest complete replay of ``match_key`` that still exists."""
    db_path = Path(db_path or DB_PATH)
    if not db_path.is_file():
        return None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    except sqlite3.Error:
        return None
    try:
        rows = con.execute(
            "SELECT source_video_path FROM replays WHERE match_key = ? AND status = 'complete' "
            "AND source_video_path IS NOT NULL AND source_video_path != '' "
            "ORDER BY created_at DESC, id DESC", (match_key,)).fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    for (p,) in rows:
        path = Path(p)
        if not path.is_absolute():
            path = REPO / path
        if path.is_file():
            return path
    return None


def find_media(match_key: str) -> tuple[Optional[Path], str]:
    """(media path, "") or (None, skip reason)."""
    media = replay_media(match_key)
    if media is None:
        fallback = VIDEOS_DIR / f"{match_key}.mp4"
        if fallback.is_file():
            media = fallback
    if media is None:
        return None, "no media (no complete replay with an existing source video, no data/videos file)"
    if not announcer.has_audio_stream(media):
        return None, f"no audio stream in {media}"
    return media, ""


def ensure_judge(base_url: str) -> bool:
    """Start the local judge if it is down. True when this call started it."""
    if judge_healthy(base_url):
        return False
    if not _is_local(base_url):
        raise SetupError(f"judge at {base_url} is not answering /healthz and is not local; cannot start it")
    port = urllib.parse.urlparse(base_url).port or 8105
    os.environ["FRC_JUDGE_PORT"] = str(port)
    print(f"starting FRC Judge on :{port} (~20 s; Whisper loads on the first match) ...", flush=True)
    ok = asyncio.run(judge_lifecycle.ensure_started(check_fn=lambda: judge_healthy(base_url)))
    if not ok:
        raise SetupError(f"FRC Judge did not come up on {base_url} (see $FRC_LOGS/frc-judge.log or /tmp/frc-judge.log)")
    return True


def stop_judge(base_url: str) -> None:
    print("stopping the FRC Judge this script started", flush=True)
    asyncio.run(judge_lifecycle.ensure_stopped(check_fn=lambda: judge_healthy(base_url)))


def _natural_key(key: str) -> list:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", key)]


def existing_doc_keys(event: str) -> list:
    """Match keys that have a doc file under data/announcer/{event}, naturally sorted."""
    d = announcer.data_dir() / event
    if not d.is_dir():
        return []
    return sorted((p.stem for p in d.glob("*.json")), key=_natural_key)


def _resume_hint(args, remaining: list) -> str:
    parts = [f"{sys.executable} scripts/announcer_backfill.py --event {args.event}"]
    if args.reextract:
        parts.append("--reextract")
    # Without --matches/--force a plain re-run resumes: finished matches are skipped.
    if remaining and (args.matches.strip() or args.force):
        parts.append("--matches " + ",".join(short_name(args.event, k) for k in remaining))
    if args.force:
        parts.append("--force")
    if args.judge_url_given:
        parts.append(f"--judge-url {args.judge_url}")
    if args.keep_judge:
        parts.append("--keep-judge")
    return " ".join(parts)


def _refilter(event: str, args) -> int:
    """--refilter: demote near-miss stuck/tipped notes in the stored docs. Offline."""
    have = existing_doc_keys(event)
    if args.matches.strip():
        keys = list(dict.fromkeys(full_match_key(event, n) for n in args.matches.split(",") if n.strip()))
    else:
        keys = have
    if not keys:
        print(f"error: no announcer docs for {event} in {announcer.data_dir() / event}", file=sys.stderr)
        return 2
    print(f"{event}: {len(keys)} match(es); refilter near misses; docs in {announcer.data_dir() / event}", flush=True)
    n_docs = n_changed = n_demoted = 0
    for key in keys:
        if args.limit and n_docs >= args.limit:
            print(f"--limit {args.limit} reached", flush=True)
            break
        doc = announcer.load_doc(event, key)
        if doc is None:
            print(f"{key:<18} skip: no doc to refilter", flush=True)
            continue
        n_docs += 1
        events = doc.get("events") or []
        before = [e.get("type") if isinstance(e, dict) else None for e in events]
        n = announcer.demote_near_misses(events)
        if not n:
            continue
        announcer.save_doc(doc)
        n_changed += 1
        n_demoted += n
        print(f"{key:18s} demoted={n}", flush=True)
        for e, b in zip(events, before):
            if isinstance(e, dict) and e.get("demoted_from") and b != e.get("type"):
                print(f"    {e.get('team')} {e['demoted_from']}->other: {(e.get('quote') or '')[:100]}", flush=True)
    print(f"done: {n_docs} docs, {n_changed} changed, {n_demoted} notes demoted", flush=True)
    return 0


def main(argv=None) -> int:
    global DB_PATH, VIDEOS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True, help="TBA event key, e.g. 2026cur")
    ap.add_argument("--matches", default="", help="comma-separated match names or keys (qm8,f1m1 or 2026cur_qm8)")
    ap.add_argument("--force", action="store_true", help="redo matches that already have a doc "
                    "(with --reextract: docs already at the current extract version)")
    ap.add_argument("--reextract", action="store_true",
                    help="redo only the Gemma step on the existing docs from their stored transcripts "
                         "(no media, no Whisper, no TBA)")
    ap.add_argument("--refilter", action="store_true",
                    help="apply the near-miss demotion to the existing docs (offline: no judge, no TBA, no media)")
    ap.add_argument("--judge-url", default=None, help="judge base URL (default: from JEV_URL, else http://127.0.0.1:8105)")
    ap.add_argument("--keep-judge", action="store_true", help="leave a judge this script started running")
    ap.add_argument("--allow-busy", action="store_true", help="skip the :8004 running-job check")
    ap.add_argument("--limit", type=int, default=0, help="run at most N matches (0 = all)")
    ap.add_argument("--db", default=None, help=f"app DB for replay source videos (default {DB_PATH})")
    ap.add_argument("--videos-dir", default=None, help=f"fallback match videos (default {VIDEOS_DIR})")
    args = ap.parse_args(argv)
    if args.refilter and args.reextract:
        ap.error("--refilter and --reextract cannot be combined")
    if args.db:
        DB_PATH = Path(args.db)
    if args.videos_dir:
        VIDEOS_DIR = Path(args.videos_dir)

    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except Exception:
        pass

    event = tba.parse_event_key(args.event)
    args.event = event
    args.judge_url_given = args.judge_url is not None
    if args.refilter:
        return _refilter(event, args)
    base_url = (args.judge_url or announcer.judge_base_url()).rstrip("/")
    args.judge_url = base_url

    names: dict = {}
    by_key: dict = {}
    if args.reextract:
        have = existing_doc_keys(event)
        if args.matches.strip():
            wanted = list(dict.fromkeys(full_match_key(event, n) for n in args.matches.split(",") if n.strip()))
            keys = wanted  # one with no doc is reported as a skip below
        else:
            keys = have
        if not keys:
            print(f"error: no announcer docs for {event} in {announcer.data_dir() / event}", file=sys.stderr)
            return 2
    else:
        try:
            data = asyncio.run(tba.load_event_data(event))
        except Exception as e:
            print(f"error: could not load {event} from TBA: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        names = {num: t.get("name") for num, t in (data.get("teams") or {}).items()}
        by_key = {m["key"]: m for m in data.get("matches") or []}
        if not by_key:
            print(f"error: TBA lists no matches for {event}", file=sys.stderr)
            return 2

        if args.matches.strip():
            wanted = [full_match_key(event, n) for n in args.matches.split(",") if n.strip()]
            unknown = [k for k in wanted if k not in by_key]
            if unknown:
                print(f"error: not in the {event} TBA schedule: {', '.join(unknown)}", file=sys.stderr)
                return 2
            keys = list(dict.fromkeys(wanted))
        else:
            keys = list(by_key)

    print(f"{event}: {len(keys)} match(es); judge {base_url}; docs in {announcer.data_dir() / event}", flush=True)

    started_judge = False
    n_run = n_skip = n_err = n_events = 0
    t_all = time.perf_counter()
    try:
        for i, key in enumerate(keys):
            label = f"{key:<18}"
            old_doc = None
            if args.reextract:
                old_doc = announcer.load_doc(event, key)
                if old_doc is None:
                    print(f"{label} skip: no doc to re-extract", flush=True)
                    n_skip += 1
                    continue
                have_v = old_doc.get("extract_version") or 1
                if not args.force and have_v >= announcer.EXTRACT_VERSION:
                    print(f"{label} skip: already extract v{have_v} (--force to redo)", flush=True)
                    n_skip += 1
                    continue
            elif not args.force and announcer.load_doc(event, key) is not None:
                print(f"{label} skip: doc exists (--force to redo)", flush=True)
                n_skip += 1
                continue
            if args.limit and n_run + n_err >= args.limit:
                print(f"--limit {args.limit} reached", flush=True)
                break
            media = None
            if not args.reextract:
                media, reason = find_media(key)
                if media is None:
                    print(f"{label} skip: {reason}", flush=True)
                    n_skip += 1
                    continue
            if not args.allow_busy:
                job = active_job()
                if job:
                    print(f"\nstopping: pipeline job {job.get('job_id')} ({job.get('match_key') or '?'}, "
                          f"{job.get('status')}) is running on :8004. A job stops the judge before "
                          "tracking, so continuing would fail mid-run.")
                    print("resume when it finishes with:\n  " + _resume_hint(args, keys[i:]))
                    break
            try:
                started_judge = ensure_judge(base_url) or started_judge
            except SetupError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2

            t = time.perf_counter()
            try:
                if args.reextract:
                    doc = announcer.reextract_doc(old_doc, base_url=base_url)
                else:
                    m = by_key[key]
                    roster = announcer.build_roster(m.get("red_teams") or [], m.get("blue_teams") or [], names)
                    doc = announcer.run_for_match(media, roster, event_key=event, match_key=key, base_url=base_url)
            except announcer.AnnouncerError as e:
                print(f"{label} error: {e}", flush=True)
                n_err += 1
                continue
            announcer.save_doc(doc)
            n_run += 1
            n_events += len(doc["events"])
            dt = time.perf_counter() - t
            print(f"{label} words={len(doc['words']):<5d} events={len(doc['events']):<3d} "
                  f"dropped={len(doc['dropped']):<3d} {dt:6.1f}s", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
    finally:
        if started_judge and not args.keep_judge:
            stop_judge(base_url)

    print(f"\ndone: {n_run} run, {n_skip} skipped, {n_err} failed; {n_events} events; "
          f"{time.perf_counter() - t_all:.0f}s total", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
