#!/usr/bin/env python3
"""Fetch 2025 REEFSCAPE resources: TBA data, REEF ground truth, match videos, manual.

Everything lands under data/prior_years/ (git-ignored):

  data/prior_years/<event>/tba_event.json     TBA event
  data/prior_years/<event>/tba_teams.json     TBA teams (simple)
  data/prior_years/<event>/tba_matches.json   TBA matches incl. score_breakdown + videos
  data/prior_years/<event>/reef_gt.json       per match: teams, video key, REEF GT
                                              per alliance (web/field/reef_gt.py)
  data/prior_years/<event>/<match_key>.mp4    match video (--videos)
  data/prior_years/2025_resources/2025GameManual.pdf   (--manual)

Default events = the team's 2025 events on TBA plus 2025caph and 2025cafr,
which 3128 scouted without attending.

  .venv/bin/python scripts/fetch_2025_resources.py                  # TBA + GT only
  .venv/bin/python scripts/fetch_2025_resources.py --manual
  .venv/bin/python scripts/fetch_2025_resources.py --videos --events 2025gal
  .venv/bin/python scripts/fetch_2025_resources.py --events 2025hop 2025cur   # extra events
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.field import reef_gt as rg  # noqa: E402
from web.tba import TBA_BASE_URL, get_api_key  # noqa: E402

PRIOR = ROOT / "data" / "prior_years"
RESOURCES = PRIOR / "2025_resources"
MANUAL_URL = "https://firstfrc.blob.core.windows.net/frc2025/Manual/2025GameManual.pdf"
# Events 3128 scouted in full but did not attend (from their 2025 scouting set).
SCOUTED_ONLY = ("2025caph", "2025cafr")


def tba(client: httpx.Client, endpoint: str):
    r = client.get(f"{TBA_BASE_URL}{endpoint}", timeout=30.0)
    r.raise_for_status()
    return r.json()


def team_events(client, team: int, year: int) -> list[str]:
    evs = tba(client, f"/team/frc{team}/events/{year}/simple")
    return [e["key"] for e in sorted(evs, key=lambda e: e["start_date"])]


def youtube_key(match: dict):
    for v in match.get("videos") or []:
        if v.get("type") == "youtube" and v.get("key"):
            return v["key"].split("?")[0]
    return None


def fetch_event(client, ev: str) -> dict:
    d = PRIOR / ev
    d.mkdir(parents=True, exist_ok=True)
    event = tba(client, f"/event/{ev}")
    teams = tba(client, f"/event/{ev}/teams/simple")
    matches = tba(client, f"/event/{ev}/matches")
    for name, obj in (("tba_event", event), ("tba_teams", teams), ("tba_matches", matches)):
        (d / f"{name}.json").write_text(json.dumps(obj, indent=1))

    gt = {}
    for m in sorted(matches, key=lambda m: (m["comp_level"], m["set_number"], m["match_number"])):
        g = rg.match_gt(m)
        gt[m["key"]] = {
            "comp_level": m["comp_level"],
            "teams": {a: m["alliances"][a]["team_keys"] for a in ("red", "blue")},
            "youtube": youtube_key(m),
            "reef": {a: rg.to_json(g[a]) for a in g} if g else None,
        }
    (d / "reef_gt.json").write_text(json.dumps(gt, indent=1))
    n_gt = sum(1 for v in gt.values() if v["reef"])
    n_vid = sum(1 for v in gt.values() if v["youtube"])
    n_ok = sum(1 for v in gt.values() if v["reef"]
               for a in ("red", "blue") if v["reef"][a]["coral_points_consistent"])
    print(f"{ev}: {len(matches)} matches, {n_gt} with REEF GT "
          f"({n_ok}/{2 * n_gt} alliances consistent), {n_vid} with video")
    return gt


def download_videos(ev: str, gt: dict, only_team: str | None) -> None:
    # Same recipe as scripts/download_match.py: deno on PATH first, h264 preferred.
    deno = os.path.expanduser("~/.deno/bin")
    if os.path.isdir(deno) and deno not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = deno + os.pathsep + os.environ.get("PATH", "")
    import yt_dlp

    todo = [(k, v["youtube"]) for k, v in gt.items() if v["youtube"]
            and (only_team is None or only_team in v["teams"]["red"] + v["teams"]["blue"])]
    for i, (key, yt) in enumerate(todo, 1):
        out = PRIOR / ev / f"{key}.mp4"
        if out.exists() and out.stat().st_size > 1_000_000:
            continue
        opts = {
            "format": ("bestvideo[height<=1080]+bestaudio[ext=m4a]/"
                       "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"),
            "format_sort": ["res:1080", "vcodec:h264"],
            "merge_output_format": "mp4",
            "outtmpl": str(out),
            "quiet": True, "no_warnings": True, "noprogress": True,
        }
        for attempt in range(3):
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([f"https://www.youtube.com/watch?v={yt}"])
                print(f"[{ev} {i}/{len(todo)}] {key} <- {yt}", flush=True)
                break
            except Exception as e:  # noqa: BLE001 - keep going on one bad video
                print(f"[{ev} {i}/{len(todo)}] {key} attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(10 * (attempt + 1))


def download_manual() -> None:
    RESOURCES.mkdir(parents=True, exist_ok=True)
    out = RESOURCES / "2025GameManual.pdf"
    if out.exists():
        print(f"manual already at {out}")
        return
    with httpx.stream("GET", MANUAL_URL, timeout=120.0, follow_redirects=True) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    print(f"manual -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", type=int, default=3128)
    ap.add_argument("--events", nargs="*", help="event keys (default: the team's 2025 events + scouted-only ones)")
    ap.add_argument("--videos", action="store_true", help="download match videos")
    ap.add_argument("--team-matches-only", action="store_true", help="with --videos: only the team's matches")
    ap.add_argument("--manual", action="store_true", help="download the 2025 game manual PDF")
    args = ap.parse_args()

    key = get_api_key()
    if not key:
        sys.exit("TBA_API_KEY not set (.env)")
    with httpx.Client(headers={"X-TBA-Auth-Key": key}) as client:
        events = args.events or team_events(client, args.team, 2025) + list(SCOUTED_ONLY)
        gts = {ev: fetch_event(client, ev) for ev in events}
    if args.manual:
        download_manual()
    if args.videos:
        only = f"frc{args.team}" if args.team_matches_only else None
        for ev, gt in gts.items():
            download_videos(ev, gt, only)


if __name__ == "__main__":
    main()
