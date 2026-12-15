#!/usr/bin/env python3
"""Publish processed events to the Parallax showcase site (read-only, public).

  .venv/bin/python scripts/publish_showcase.py 2026cur                       # JSON only
  .venv/bin/python scripts/publish_showcase.py 2026cur --videos qm8,f1m1     # + 2 replays
  .venv/bin/python scripts/publish_showcase.py 2026cur --dest local --dry-run
  .venv/bin/python scripts/publish_showcase.py --home-match 2026cur_f1m1     # pin the home page match
  .venv/bin/python scripts/publish_showcase.py 2026cur --teams-only          # team photos, clips, facts
  .venv/bin/python scripts/publish_showcase.py --list
  .venv/bin/python scripts/publish_showcase.py --unpublish 2026cur --yes

The site (showcase/app.py) does no processing: it serves what this script
writes. For each named event this builds, from the same in-process code the
:8004 scouting page uses (web.scouting: loader, registry metrics, export, timeline):

  site/index.json                       merged: only the named events' entries change
  site/field/<year>.jpg                 AdvantageScope top-down field image
  site/events/<ev>/event.json           matches, team table, leader boards, event maps
  site/events/<ev>/teams/<team>.json    one team: ranks, matches, auto paths, heat, shooting,
                                        facts, robot photos, highlight clips
  site/teams/<team>.json                one team across every published event (change over time)
  media/<ev>/teams/<team>/...           its robot photos and highlight clips (--teams-only)
  site/events/<ev>/matches/<mk>.json    one match: lineup, phases, robot paths, shots
  media/<ev>/<mk>/hud.mp4 + thumb.jpg   web copies of the HUD replay (--videos only)

Shapes: showcase/DATA.md (the contract the frontend reads).

VIDEO SYNC. The HUD replay has one frame per draw-log line (one per analysed
frame); lines are usually ``step`` source frames apart but the analysis skips
now and then, so the match file carries run starts ``[video index, source
frame]`` (``sync_runs``) and the transcode keeps the frame count exactly
(``-fps_mode passthrough``; checked against the draw log, a mismatch fails
that match's video).

SHOT TIMES. Volley times in the floor-fuel doc are match-clock seconds (auto
0..20, teleop 20..160 with the pause removed), the same clock robot samples
use (web/scouting/clock.MatchClock). ``match_t_to_frame`` is MatchClock.at's
inverse, so a shot lands on the same source frame as the robot that took it.
A volley named by tracker slot ("R2") is credited to the team labelled on that
slot during the volley (majority), else the nearest label on the slot within
SLOT_LABEL_WINDOW_S, else ``team_number: null``. A slot is a tracker seat, not
a driver station, so the lineup position is never used for this.

FRESH HUDS ONLY. A replay's hud.mp4 is drawn (web/hud_render.py) from its
draw.jsonl.gz, meta.json, floor_fuel.json(.gz) (shot/pass overlay), the DB slot
corrections and the HUD code (hud_render/hud_draw/hud_labels). When any of
those is newer than the render (``render.json`` ``rendered_at``), the video is
STALE: before transcoding, the publisher re-renders it in this process the way
scripts/render_replays.py does (web.hud_render.run: render.lock +
render_status), sequentially, CPU only. A match that already has a published
video but is not in ``--videos`` is refreshed the same way when that video is
out of date (stale HUD, another render or replay, mp4 missing), so after any
normal publish every video on the site is current; current ones are left
untouched. ``--no-rerender`` never renders: a new stale video is not published,
and an out-of-date published one is KEPT with a warning (and the command that
refreshes it) unless the replay changed or its mp4 is gone. ``--prune-videos``
removes every published video outside the ``--videos`` selection.

TEAM PAGES. Robot photos and highlight clips are cut from the broadcast with
the tracker's own boxes (scripts/showcase_teams.py); nothing a scout or a
partner supplied is read. ``--teams-only`` builds them for events that are
already published and touches only team files and ``media/<ev>/teams/``; a
full publish keeps the photos and clips a team file already has (add
``--team-media`` to rebuild them in the same run). Every run rewrites
``site/teams/<team>.json`` for every published team.

Unchanged files are not rewritten (JSON compared without ``generated_at``,
binaries by MD5), so re-publishing is cheap. Transcodes are cached under
data/showcase_cache/ keyed by replay id + height + render time, so a re-render
never reuses an old encode.

Storage: S3 when AWS_S3_BUCKET_NAME / S3_BUCKET is set (repo .env or the
environment), else data/showcase/ (SHOWCASE_DATA_DIR). ``--dest`` overrides.

Partner guard: events made with a partner team's private simulator
(2026manta*, 2026sonar*) are refused unless --allow-partner-sim.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:          # showcase_teams, when imported as a module
    sys.path.insert(1, str(REPO / "scripts"))

from showcase import config as sc_config  # noqa: E402
from showcase.storage import from_settings, md5_bytes, md5_file, unversioned, versioned  # noqa: E402,F401

VERSION = 1
PARTNER_SIM_PREFIXES = ("2026manta", "2026sonar")
METRIC_KEYS = ("movement", "cycles", "defense", "shooting_passing", "fuel_harvest",
               "auto_paths", "shift_heatmap", "archetype")
HEAT_BUCKETS = ("auto", "transition", "active", "inactive", "endgame")
SLOT_LABEL_WINDOW_S = 3.0
LEADER_TOP_N = 8
CACHE_DIR = REPO / "data" / "showcase_cache"
JSON_CACHE_CONTROL = "public, max-age=60"
# Media keys are referenced with ?v=<content md5> (``versioned``), so an object
# never changes under a URL a browser has seen: cache it forever.
MEDIA_CACHE_CONTROL = "public, max-age=31536000, immutable"
_FRAME_NUM = re.compile(rb'"frame_num"\s*:\s*(-?\d+)')

# Leader boards, in display order: (stat, title, unit, blurb).
BOARDS = (
    ("points_per_match", "HUB points per match", "pts",
     "Fuel scored in the HUB, credited to the robot that launched it, per match."),
    ("peak_fire_rate_bps", "Peak fire rate", "balls/s",
     "Most balls launched inside one second, reached at least five times."),
    ("avg_speed_mps", "Average speed", "m/s",
     "Average driving speed over the time the robot was tracked."),
    ("cycles_per_min", "Cycles per minute", "/min",
     "Round trips between the neutral zone and the alliance zone, per teleop minute."),
    ("opp_side_frac", "Time on the opponent's side", "%",
     "Share of teleop spent in or next to the opponent's alliance zone."),
    ("intake_balls_per_match", "Fuel collected per match", "balls",
     "Fuel picked up off the floor, per match."),
)
# team-row stat -> (metric, field in that metric's teams[] entry)
STAT_SOURCES = {
    "coverage": ("movement", "coverage"),
    "avg_speed_mps": ("movement", "avg_speed_mps"),
    "max_sustained_mps": ("movement", "max_sustained_mps"),
    "moving_frac": ("movement", "moving_frac"),
    "cycles_per_min": ("cycles", "cycles_per_min"),
    "opp_side_frac": ("defense", "opp_side_frac"),
    "points_per_match": ("shooting_passing", "total_points_per_match"),
    "shots_per_match": ("shooting_passing", "shots_counted_per_match"),
    "peak_fire_rate_bps": ("shooting_passing", "peak_fire_rate_bps"),
    "role_profile": ("shooting_passing", "role_profile"),
    "intake_balls_per_match": ("fuel_harvest", "intake_balls_per_match"),
}


# ================================================================= small helpers
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def r(v, nd: int = 2):
    """Round a number; None / non-finite -> None (a missing value is null, never 0)."""
    if v is None or isinstance(v, bool):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def partner_blocked(event_key: str, allow_partner_sim: bool = False) -> bool:
    """True when ``event_key`` is a partner-simulator event and not allowed."""
    return (not allow_partner_sim) and str(event_key).lower().startswith(PARTNER_SIM_PREFIXES)


_LEVEL_ORDER = {"qm": 0, "ef": 1, "qf": 2, "sf": 3, "f": 4}


def match_sort_key(comp_level: str, set_number: int, match_number: int) -> tuple:
    return (_LEVEL_ORDER.get(comp_level, 9), int(set_number or 1), int(match_number or 0))


def match_label(comp_level: str, set_number: int, match_number: int, year: int) -> str:
    """'Qual 8', 'Playoff 11' (double elimination, 2023+), 'Final 2', 'Semifinal 1-2'."""
    s, n = int(set_number or 1), int(match_number or 0)
    if comp_level == "qm":
        return f"Qual {n}"
    if comp_level == "f":
        return f"Final {n}"
    if comp_level == "sf" and int(year) >= 2023:
        return f"Playoff {s}"
    name = {"sf": "Semifinal", "qf": "Quarterfinal", "ef": "Eighthfinal"}.get(comp_level,
                                                                            comp_level.upper())
    return f"{name} {s}-{n}"


def short_match(match_key: str) -> str:
    return match_key.split("_", 1)[1] if "_" in match_key else match_key


def resolve_video_selection(spec: str, event_key: str, match_keys: list,
                            created_at: Optional[dict] = None) -> set:
    """``all`` | ``none`` | ``since:YYYY-MM-DD`` | ``qm8,f1m1,2026cur_qm9`` -> set
    of match keys (ValueError naming any unknown match or a bad date).
    ``since:`` picks matches whose chosen replay was created on or after the
    date; ``created_at`` = {match_key: replay_created_at ISO string}."""
    spec = (spec or "none").strip()
    if spec == "none":
        return set()
    if spec == "all":
        return set(match_keys)
    if spec.startswith("since:"):
        day = spec[len("since:"):].strip()
        try:
            datetime.strptime(day, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"--videos since: needs YYYY-MM-DD, got {day!r}") from None
        return {mk for mk in match_keys
                if str((created_at or {}).get(mk) or "")[:10] >= day}
    want, unknown = set(), []
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        mk = tok if "_" in tok else f"{event_key}_{tok}"
        (want.add(mk) if mk in match_keys else unknown.append(tok))
    if unknown:
        raise ValueError(f"no analysed match {', '.join(unknown)} in {event_key}")
    return want


# ================================================================= video sync + clock
def sync_runs(frame_nums: list) -> tuple:
    """(step, [[video_index, source_frame], ...]) for draw-log frame numbers in
    video order: ``step`` = the most common gap; a new run starts at index 0
    and wherever the gap differs from ``step``. Inverse: video frame i ->
    f0 + (i - i0) * step for the last run [i0, f0] with i0 <= i."""
    if not frame_nums:
        return None, []
    gaps = Counter(b - a for a, b in zip(frame_nums, frame_nums[1:]))
    step = gaps.most_common(1)[0][0] if gaps else 1
    runs = [[0, int(frame_nums[0])]]
    for i in range(1, len(frame_nums)):
        if frame_nums[i] - frame_nums[i - 1] != step:
            runs.append([i, int(frame_nums[i])])
    return int(step), runs


def source_frame_at(sync: list, step: int, i: int) -> int:
    """The source frame of video frame ``i`` (the contract's rule)."""
    i0, f0 = next(run for run in reversed(sync) if run[0] <= i)
    return f0 + (i - i0) * step


def match_t_to_frame(periods: list, t: float) -> Optional[int]:
    """Match-clock seconds -> source frame: the inverse of MatchClock.at (auto
    0..auto_len from the auto period, then teleop from the teleop period, each
    at its own frame rate and true-start / clock-lead anchor)."""
    from web.scouting.clock import MatchClock
    clock = MatchClock(periods or [])
    auto, tele = clock.periods.get("auto"), clock.periods.get("teleop")
    if t is None:
        return None
    t = float(t)
    if auto is not None and (t <= clock.auto_len or tele is None):
        p, elapsed = auto, t
    elif tele is not None:
        p, elapsed = tele, t - clock.auto_len
    else:
        return None
    elapsed = min(max(elapsed, 0.0), p.length_s)
    if p.true_start_frame is not None:
        f = p.true_start_frame + elapsed * p.frames_per_s
    else:
        f = p.start_frame + (elapsed - clock.lead_s) * p.frames_per_s
    return int(round(f))


def read_draw_frames(replay_dir) -> Optional[list]:
    """Every draw-log line's ``frame_num`` in file (= video) order, or None.
    A regex per line: the lines carry base64 thumbnails, json.loads would be
    ~50x slower for one integer."""
    if not replay_dir:
        return None
    p = Path(replay_dir) / "draw.jsonl.gz"
    if not p.is_file():
        return None
    out = []
    with gzip.open(p, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            m = _FRAME_NUM.search(line)
            if m is None:
                return None
            out.append(int(m.group(1)))
    return out


# ================================================================= HUD freshness
HUD_CODE_FILES = ("web/hud_render.py", "web/hud_draw.py", "web/hud_labels.py")
REPLAY_INPUT_FILES = ("draw.jsonl.gz", "meta.json", "floor_fuel.json.gz", "floor_fuel.json")
STALE_TOLERANCE_S = 1.0          # rendered_at has whole seconds


def iso_to_epoch(s: Optional[str], utc: bool = False) -> Optional[float]:
    """ISO datetime -> epoch seconds. A naive value is local time (render.json
    uses datetime.now()) unless ``utc`` (SQLite datetime('now') is UTC)."""
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).strip().replace(" ", "T").replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None and utc:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def epoch_to_iso(t: float) -> str:
    return datetime.fromtimestamp(t).isoformat(timespec="seconds")


def stale_inputs(rendered_epoch: Optional[float], inputs: dict) -> list:
    """Names of ``inputs`` ({name: epoch|None}) newer than the render, newest
    first. No render time at all = everything is newer (["no render"])."""
    if rendered_epoch is None:
        return ["no render"]
    newer = [(t, n) for n, t in inputs.items()
             if t is not None and t > rendered_epoch + STALE_TOLERANCE_S]
    return [n for _, n in sorted(newer, reverse=True)]


def render_time(replay_dir: Path) -> tuple:
    """(rendered_at ISO, epoch) of the replay's current hud.mp4: render.json's
    ``rendered_at``, else hud.mp4's mtime, else (None, None)."""
    try:
        st = json.loads((replay_dir / "render.json").read_text())
        iso = st.get("rendered_at")
        ep = iso_to_epoch(iso)
        if ep is not None:
            return iso, ep
    except (OSError, ValueError):
        pass
    hud = replay_dir / "hud.mp4"
    if hud.is_file():
        ep = hud.stat().st_mtime
        return epoch_to_iso(ep), ep
    return None, None


_CODE_TIMES: dict = {}


def code_time(rel: str) -> Optional[float]:
    """Last git commit time of a repo file, or its mtime when it has
    uncommitted changes (or git cannot say)."""
    if rel in _CODE_TIMES:
        return _CODE_TIMES[rel]
    p = REPO / rel
    t = None
    try:
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", rel],
                               capture_output=True, text=True, timeout=30).stdout.strip()
        if not dirty:
            out = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%ct", "--", rel],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            t = float(out) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        t = None
    if t is None and p.is_file():
        t = p.stat().st_mtime
    _CODE_TIMES[rel] = t
    return t


def correction_time(replay_id: str, db_path=None) -> Optional[float]:
    """Epoch of the newest slot correction recorded for the replay (UTC
    ``created_at``), or None (none, or a DB without that column)."""
    import sqlite3
    from web.scouting import loader
    try:
        con = sqlite3.connect(f"file:{db_path or loader.default_db_path()}?mode=ro", uri=True,
                              timeout=30)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(replay_slot_corrections)")}
            if "created_at" not in cols:
                return None
            row = con.execute("SELECT MAX(created_at) FROM replay_slot_corrections "
                              "WHERE replay_id = ?", (replay_id,)).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    return iso_to_epoch(row[0], utc=True) if row and row[0] else None


def hud_inputs(replay_dir: Path, replay_id: str, db_path=None) -> dict:
    """{input name: epoch} of everything a HUD render reads."""
    out = {}
    for name in REPLAY_INPUT_FILES:
        p = replay_dir / name
        if p.is_file():
            out[name] = p.stat().st_mtime
    out["slot corrections"] = correction_time(replay_id, db_path)
    for rel in HUD_CODE_FILES:
        out[rel] = code_time(rel)
    return out


def hud_state(replay_dir: Path, replay_id: str, db_path=None) -> dict:
    """{rendered_at, rendered_epoch, stale: [input names newer than the render]}."""
    iso, ep = render_time(replay_dir)
    return {"rendered_at": iso, "rendered_epoch": ep,
            "stale": stale_inputs(ep, hud_inputs(replay_dir, replay_id, db_path))}


def rerender(replay_id: str) -> tuple:
    """Render the replay's HUD in this process exactly as
    scripts/render_replays.py does: (ok, seconds, message)."""
    from web import database, hud_render
    db_path = str(database.DB_PATH)
    t0 = time.time()
    row = database.get_replay_sync(replay_id, db_path) or {}
    code, out = hud_render.run(replay_id, db_path, deadline_s=hud_render.render_timeout_s(row))
    secs = time.time() - t0
    if code == 0:
        return True, secs, f"{out['frames']} frames ({out['source']})"
    if code == 3:
        return False, secs, f"skipped: {out.get('error')}"
    return False, secs, f"render failed: {out.get('error')}"


# ================================================================= shots
def slot_team(frame_labels: dict, slot: str, f0: int, f1: int, window_frames: int) -> Optional[int]:
    """The team labelled on tracker ``slot``: majority over frames [f0, f1],
    else the nearest labelled frame within ``window_frames``, else None."""
    votes: Counter = Counter()
    best = None                     # (distance, team)
    for fn, labels in frame_labels.items():
        for s, team in labels:
            if s != slot:
                continue
            if f0 <= fn <= f1:
                votes[int(team)] += 1
            else:
                d = f0 - fn if fn < f0 else fn - f1
                if d <= window_frames and (best is None or d < best[0]):
                    best = (d, int(team))
    if votes:
        return votes.most_common(1)[0][0]
    return best[1] if best else None


def build_shots(volleys: Optional[list], periods: list, frame_labels: dict,
                fps: float) -> Optional[list]:
    """Contract ``shots[]`` from floor-fuel volleys (None = no shooting data)."""
    if volleys is None:
        return None
    window = int(round(SLOT_LABEL_WINDOW_S * (fps or 60.0)))
    out = []
    for v in volleys:
        kind = {"shooting": "shot", "passing": "pass"}.get(v.get("action"))
        if kind is None:
            continue
        f0 = match_t_to_frame(periods, v.get("t_start"))
        f1 = match_t_to_frame(periods, v.get("t_end", v.get("t_start")))
        if f0 is None or f1 is None:
            continue
        robot = str(v.get("robot") or "")
        if robot.isdigit():
            team = int(robot)
        elif re.fullmatch(r"[RB]\d", robot):
            team = slot_team(frame_labels or {}, robot, f0, f1, window)
        else:
            team = None
        pos, tgt = v.get("mean_pos"), v.get("target")
        out.append({"team_number": team, "alliance": v.get("alliance"), "kind": kind,
                    "start_frame": f0, "end_frame": max(f0, f1),
                    "balls": int(v["balls_counted"]) if v.get("balls_counted") is not None else None,
                    "pos": [r(pos[0]), r(pos[1])] if pos and len(pos) >= 2 else None,
                    "target": [r(tgt[0]), r(tgt[1])] if tgt and len(tgt) >= 2 else None})
    out.sort(key=lambda s: (s["start_frame"], s["alliance"] or "", str(s["team_number"])))
    return out


def match_volleys(md) -> Optional[list]:
    """The match's volleys, from the same source the shooting metric reads
    (fuel_attribution, else the floor-fuel doc); None without either."""
    for doc in (getattr(md, "fuel_attribution", None), getattr(md, "floor_fuel", None)):
        if isinstance(doc, dict) and (doc.get("volleys") is not None or doc.get("point_attribution")):
            return list(doc.get("volleys") or [])
    return None


# ================================================================= envelope readers
def team_entry(envs: dict, metric: str, team: int) -> Optional[dict]:
    env = envs.get(metric)
    if not env:
        return None
    return (env.get("teams") or {}).get(str(team))


def match_rows_by_team(envs: dict, metric: str) -> dict:
    """{(team, match_key): per-match row} of one metric."""
    out = {}
    env = envs.get(metric) or {}
    for k, t in (env.get("teams") or {}).items():
        for m in t.get("matches") or []:
            out[(int(k), m.get("match_key"))] = m
    return out


def norm_cells(cells: Optional[list], nd: int = 3) -> list:
    """Sparse [[ix, iy, v]] -> same with v as a share of the largest cell."""
    cells = [c for c in (cells or []) if c and len(c) >= 3 and c[2] is not None]
    top = max((float(c[2]) for c in cells), default=0.0)
    if top <= 0:
        return []
    return [[int(c[0]), int(c[1]), round(float(c[2]) / top, nd)] for c in cells if c[2] > 0]


def dist_bin_edges(labels: list) -> list:
    """['0–1m', ..., '7m+'] -> lower edges [0, 1, ..., 7]."""
    out = []
    for lab in labels or []:
        m = re.match(r"\s*(\d+(?:\.\d+)?)", str(lab))
        out.append(float(m.group(1)) if m else None)
    return [int(v) if v is not None and v == int(v) else v for v in out]


def grid_block(env: Optional[dict]) -> Optional[dict]:
    g = (env or {}).get("grid")
    if not g:
        return None
    return {"cell_m": g.get("cell_m"), "nx": g.get("nx"), "ny": g.get("ny")}


# ================================================================= event bundle
def archetype_row(entry: Optional[dict]) -> Optional[dict]:
    """A team's archetype for the site, from the archetype metric's team entry.
    Tracking only: scout labels in the metric (ground truth for checking it) are
    never published."""
    if not entry:
        return None
    hgt, sh = entry.get("height") or {}, entry.get("shooter") or {}
    tr, im = hgt.get("trench") or {}, hgt.get("image") or {}
    cls = hgt.get("class")
    rng = im.get("height_range_in")
    n = tr.get("crossings")
    return {"height_class": cls if cls in ("trench", "bump") else None,
            "height_in": r(im.get("height_in"), 1),
            "height_range_in": [r(rng[0], 1), r(rng[1], 1)] if rng else None,
            "crossings": int(n) if n is not None else None,
            "trench_crossings": int(tr.get("trench_crossings") or 0) if n is not None else None,
            "bump_crossings": int(tr.get("bump_crossings") or 0) if n is not None else None,
            "shooter": sh.get("computed_type") if sh.get("computed_type") in ("drum", "turret") else None,
            "side_by_side_rel": r(sh.get("side_by_side_rel"), 2)}


def archetype_summary(env: Optional[dict], teams: list) -> Optional[dict]:
    """Event-level archetype counts over the published team rows."""
    if not env:
        return None
    rows = [t.get("archetype") or {} for t in teams]
    hc = Counter(a.get("height_class") or "unknown" for a in rows)
    sc = Counter(a.get("shooter") or "unclear" for a in rows)
    est = (env.get("height_calibration") or {}).get("estimate_references") or []
    clr = env.get("trench_clearance_m")
    return {"height_class": {k: hc.get(k, 0) for k in ("trench", "bump", "unknown")},
            "shooter": {k: sc.get(k, 0) for k in ("drum", "turret", "unclear")},
            "trench_clearance_in": r(clr / 0.0254, 2) if clr else None,
            "heights_measured": any(a.get("height_in") is not None for a in rows),
            "height_estimate": ({"team_number": int(est[0]["team"]), "inches": est[0]["estimate_in"]}
                                if est else None)}


def team_row(team: int, n_matches: int, envs: dict) -> dict:
    row = {"team_number": int(team), "n_matches": int(n_matches)}
    for stat, (metric, field) in STAT_SOURCES.items():
        e = team_entry(envs, metric, team)
        v = e.get(field) if e else None
        row[stat] = v if isinstance(v, str) or v is None else r(v, 3)
    mv = team_entry(envs, "movement", team)
    if mv is not None:
        row["low_data"] = bool(mv.get("low_data"))
    else:
        flags = [bool(e.get("low_data")) for m in envs if m != "archetype"
                 for e in [team_entry(envs, m, team)] if e and "low_data" in e]
        row["low_data"] = all(flags) if flags else True
    if "archetype" in envs:
        row["archetype"] = archetype_row(team_entry(envs, "archetype", team))
    return row


def stat_low_data(envs: dict, stat: str, team: int) -> bool:
    metric, _ = STAT_SOURCES[stat]
    e = team_entry(envs, metric, team)
    return bool(e.get("low_data")) if e else True


def build_leaders(rows: list, envs: dict) -> list:
    out = []
    for stat, title, unit, blurb in BOARDS:
        metric, _ = STAT_SOURCES[stat]
        if metric not in envs:
            continue
        ranked = [(row[stat], row["team_number"]) for row in rows
                  if row.get(stat) is not None and not stat_low_data(envs, stat, row["team_number"])]
        if not ranked:
            continue
        ranked.sort(key=lambda p: (-p[0], p[1]))
        out.append({"key": stat, "title": title, "unit": unit, "blurb": blurb,
                    "top": [{"team_number": t, "value": v} for v, t in ranked[:LEADER_TOP_N]]})
    return out


def build_ranks(rows: list, envs: dict) -> tuple:
    """({team: {stat: rank|None}}, n_ranked). Rank 1 = highest value; low-data
    teams (for that stat's metric) and missing values are unranked (null)."""
    ranks = {row["team_number"]: {} for row in rows}
    n_ranked = 0
    for stat, *_ in BOARDS:
        metric, _ = STAT_SOURCES[stat]
        if metric not in envs:
            continue
        vals = sorted(((row[stat], row["team_number"]) for row in rows
                       if row.get(stat) is not None
                       and not stat_low_data(envs, stat, row["team_number"])),
                      key=lambda p: (-p[0], p[1]))
        n_ranked = max(n_ranked, len(vals))
        pos = {t: i + 1 for i, (_, t) in enumerate(vals)}
        for t in ranks:
            ranks[t][stat] = pos.get(t)
    return ranks, n_ranked


def build_event_maps(envs: dict, year: int) -> Optional[dict]:
    env = envs.get("shooting_passing")
    if not env or int(year) < 2026:
        return None
    es = env.get("event_summary") or {}
    return {"perspective": "alliance", "grid": grid_block(env),
            "shoot_cells": norm_cells(es.get("shoot_cells")),
            "pass_cells": norm_cells(es.get("pass_cells"))}


def field_block(year: int) -> Optional[dict]:
    from web.scouting import geometry
    fi = geometry.field_image(year)
    if not fi:
        return None
    return {"image": f"field/{int(year)}.jpg", "image_size": fi.get("image_size"),
            "field_top_left_px": fi.get("field_top_left_px"),
            "field_bottom_right_px": fi.get("field_bottom_right_px"),
            "field_m": fi.get("field_m")}


def labelled_frac(labelled_s: dict, tracked_s: dict) -> Optional[float]:
    tr = sum((tracked_s or {}).values())
    return r(sum((labelled_s or {}).values()) / tr, 3) if tr > 0 else None


def build_event(event_key: str, year: int, info: dict, matches: list, envs: dict,
                match_docs: dict) -> dict:
    """event.json. ``matches`` = loader MatchData (any order); ``match_docs`` =
    {match_key: built match JSON} (for the video paths)."""
    ordered = sorted(matches, key=lambda m: match_sort_key(m.comp_level, m.set_number,
                                                           m.match_number))
    appearances: Counter = Counter()
    rows_m = []
    for m in ordered:
        doc = match_docs.get(m.match_key) or {}
        video = doc.get("video")
        for a in ("red", "blue"):
            for t in m.alliances.get(a) or []:
                if t is not None:
                    appearances[int(t)] += 1
        rows_m.append({"match_key": m.match_key,
                       "label": match_label(m.comp_level, m.set_number, m.match_number, year),
                       "comp_level": m.comp_level, "set_number": m.set_number,
                       "match_number": m.match_number,
                       "red": list(m.alliances.get("red") or [None] * 3),
                       "blue": list(m.alliances.get("blue") or [None] * 3),
                       "youtube_key": m.youtube_key or None,
                       "video": video["url"] if video else None,
                       "thumb": video.get("thumb") if video else None,
                       "labelled_frac": labelled_frac(m.labelled_s, m.tracked_s)})
    teams = [team_row(t, n, envs) for t, n in sorted(appearances.items())]
    shots = None
    if "shooting_passing" in envs:
        shots = sum(int(row.get("shots_counted") or 0)
                    for row in match_rows_by_team(envs, "shooting_passing").values())
    lab = sum(sum(m.labelled_s.values()) for m in matches)
    trk = sum(sum(m.tracked_s.values()) for m in matches)
    return {
        "schema": "parallax.showcase.event", "version": VERSION,
        "event_key": event_key, "name": info.get("name") or event_key, "year": int(year),
        "city": info.get("city"), "start_date": info.get("start_date"),
        "end_date": info.get("end_date"), "generated_at": now_iso(),
        "field": field_block(year),
        "stats": {"n_matches": len(rows_m), "n_teams": len(teams),
                  "n_videos": sum(1 for x in rows_m if x["video"]),
                  "robot_hours_tracked": r(trk / 3600.0, 1),
                  "labelled_frac": r(lab / trk, 3) if trk > 0 else None,
                  "shots_counted": shots},
        "matches": rows_m, "teams": teams,
        "leaders": build_leaders(teams, envs),
        "maps": build_event_maps(envs, year),
        "archetypes": archetype_summary(envs.get("archetype"), teams),
    }


# ================================================================= team bundle
def build_team(event_key: str, year: int, team: int, event_doc: dict, envs: dict,
               ranks: dict, n_ranked: int, previous: Optional[dict] = None) -> dict:
    summary = next(t for t in event_doc["teams"] if t["team_number"] == int(team))
    mv = match_rows_by_team(envs, "movement")
    cy = match_rows_by_team(envs, "cycles")
    df = match_rows_by_team(envs, "defense")
    sp = match_rows_by_team(envs, "shooting_passing")
    rows = []
    for m in event_doc["matches"]:
        if int(team) in m["red"]:
            alliance, station = "red", m["red"].index(int(team)) + 1
        elif int(team) in m["blue"]:
            alliance, station = "blue", m["blue"].index(int(team)) + 1
        else:
            continue
        k = (int(team), m["match_key"])
        mvr, cyr, dfr, spr = mv.get(k) or {}, cy.get(k), df.get(k) or {}, sp.get(k) or {}
        cycles = None
        if cyr is not None and (cyr.get("cycles_teleop") is not None
                                or cyr.get("cycles_auto") is not None):
            cycles = int(cyr.get("cycles_teleop") or 0) + int(cyr.get("cycles_auto") or 0)
        rows.append({"match_key": m["match_key"], "label": m["label"], "alliance": alliance,
                     "station": station, "tracked_s": r(mvr.get("tracked_s"), 1),
                     "avg_speed_mps": r(mvr.get("avg_speed_mps")), "cycles": cycles,
                     "opp_side_s": r(dfr.get("opp_side_s"), 1),
                     "points": r(spr.get("total_points"), 1),
                     "shots": int(spr["shots_counted"]) if spr.get("shots_counted") is not None else None,
                     "has_video": bool(m["video"])})
    labels = {m["match_key"]: m["label"] for m in event_doc["matches"]}
    doc = {"schema": "parallax.showcase.team", "version": VERSION,
           "event_key": event_key, "team_number": int(team), "generated_at": now_iso(),
           "summary": summary, "ranks": ranks.get(int(team), {}), "n_ranked": n_ranked,
           "matches": rows,
           "auto": team_auto(team_entry(envs, "auto_paths", team), labels),
           "heat": team_heat(envs.get("shift_heatmap"), team_entry(envs, "shift_heatmap", team),
                             year),
           "shooting": team_shooting(envs.get("shooting_passing"),
                                     team_entry(envs, "shooting_passing", team))}
    return with_team_extras(doc, previous)


def with_team_extras(doc: dict, previous: Optional[dict] = None) -> dict:
    """``doc`` with ``facts`` written from its own numbers, and the ``photos``
    and ``highlights`` an earlier publish made (media blocks are only rebuilt
    by --teams-only / --team-media; their files stay in storage meanwhile)."""
    import showcase_teams
    doc["facts"] = showcase_teams.team_facts(doc)
    doc["photos"] = list((previous or {}).get("photos") or [])
    doc["highlights"] = list((previous or {}).get("highlights") or [])
    return doc


def team_auto(entry: Optional[dict], labels: dict) -> Optional[dict]:
    if not entry:
        return None
    paths = []
    for m in entry.get("matches") or []:
        pts = m.get("points") or []
        if not pts:
            continue
        paths.append({"match_key": m["match_key"],
                      "label": labels.get(m["match_key"], short_match(m["match_key"])),
                      "cluster": m.get("cluster"),
                      "points": [[r(p[0]), r(p[1]), r(p[2])] for p in pts]})
    if not paths:
        return None
    order = {mk: i for i, mk in enumerate(labels)}
    paths.sort(key=lambda p: order.get(p["match_key"], 1 << 30))
    clusters = sorted(({"id": c["id"], "n": int(c.get("count") or len(c.get("members") or []))}
                       for c in entry.get("clusters") or []),
                      key=lambda c: (-c["n"], c["id"]))
    return {"perspective": "alliance", "clusters": clusters, "paths": paths}


def team_heat(env: Optional[dict], entry: Optional[dict], year: int) -> Optional[dict]:
    if not env or not entry or int(year) < 2026:
        return None
    allst = (entry.get("by_station") or {}).get("all") or {}
    return {"perspective": "alliance", "grid": grid_block(env),
            "buckets": {b: [[int(c[0]), int(c[1]), r(c[2])] for c in
                            ((allst.get(b) or {}).get("cells") or [])] for b in HEAT_BUCKETS}}


def team_shooting(env: Optional[dict], entry: Optional[dict]) -> Optional[dict]:
    if not env or not entry:
        return None
    hub = env.get("hub_pos_alliance")
    return {"perspective": "alliance", "grid": grid_block(env),
            "hub_pos": [r(hub[0]), r(hub[1])] if hub else None,
            "shoot_cells": norm_cells(entry.get("shoot_cells")),
            "pass_cells": norm_cells(entry.get("pass_cells")),
            "dist_bins_m": dist_bin_edges(env.get("dist_bins_m")),
            "shoot_dist_hist": list(entry.get("shoot_dist_hist") or [])}


# ================================================================= match bundle
def robots_block(robot_rows: list) -> list:
    """export.match_robots rows -> contract robots[] (absolute metres)."""
    out = []
    for rb in robot_rows:
        p = rb.get("path") or {}
        seen = p.get("seen_s") or {}
        out.append({"team_number": rb["team_number"], "alliance": rb.get("alliance"),
                    "station": rb.get("alliance_position"),
                    "seen_s": r(sum(v for v in seen.values() if v is not None), 1),
                    "confirmed_share": r(p.get("confirmed_share"), 3),
                    "frame": list(p.get("frame") or []),
                    "x": [r(v) for v in p.get("x") or []],
                    "y": [r(v) for v in p.get("y") or []],
                    "segments": [list(s) for s in p.get("segments") or []]})
    return out


def phases_block(timeline: Optional[dict]) -> list:
    out = []
    for ph in (timeline or {}).get("phases") or []:
        row = {"phase": ph["phase"], "start_frame": ph["start_frame"],
               "end_frame": ph["end_frame"]}
        if ph.get("within"):
            row["within"] = ph["within"]
        out.append(row)
    return out


def build_match(event_key: str, md, timeline: Optional[dict], robots: list,
                draw_frames: Optional[list], video: Optional[dict], has_shooting: bool) -> dict:
    tv = (timeline or {}).get("video") or {}
    marks = (timeline or {}).get("marks") or {}
    fps = tv.get("fps")
    start = marks.get("match_start", {}).get("t")
    if draw_frames:
        frame_range = [draw_frames[0], draw_frames[-1]]
    else:
        allf = [f for rb in robots for f in rb["frame"]]
        frame_range = [min(allf), max(allf)] if allf else None
    shots = None
    if has_shooting:
        shots = build_shots(match_volleys(md), md.periods, md.frame_labels, fps or 60.0)
    return {
        "schema": "parallax.showcase.match", "version": VERSION,
        "event_key": event_key, "match_key": md.match_key,
        "label": match_label(md.comp_level, md.set_number, md.match_number, md.year),
        "generated_at": now_iso(),
        "alliances": {a: list(md.alliances.get(a) or [None] * 3) for a in ("red", "blue")},
        "source": {"fps": r(fps, 4), "youtube_key": md.youtube_key or None,
                   "youtube_start_s": int(start) if start is not None else None},
        "video": video, "phases": phases_block(timeline), "frame_range": frame_range,
        "labelled_frac": labelled_frac(md.labelled_s, md.tracked_s),
        "robots": robots, "shots": shots,
    }


def video_block(event_key: str, match_key: str, replay_id: str, draw_frames: list,
                probe: dict, rendered_at: Optional[str] = None,
                md5s: tuple = (None, None)) -> dict:
    """The match's ``video`` block; ``md5s`` = (hud.mp4, thumb.jpg) content
    md5s, which version the media URLs (``?v=``)."""
    step, sync = sync_runs(draw_frames)
    fps = probe["fps"]
    n = len(draw_frames)
    return {"url": versioned(f"{event_key}/{match_key}/hud.mp4", md5s[0]),
            "thumb": versioned(f"{event_key}/{match_key}/thumb.jpg", md5s[1]),
            "fps": r(fps, 6), "n_frames": n, "duration_s": r(n / fps, 2) if fps else None,
            "width": probe.get("width"), "height": probe.get("height"),
            "step": step, "sync": sync, "replay_id": replay_id, "rendered_at": rendered_at}


# ================================================================= index
def merge_index(existing: Optional[dict], entries: list, event_docs: dict,
                reel_youtube_key=..., removed: tuple = (), home_match=...) -> dict:
    """index.json with ``entries`` replacing same-key entries of ``existing``
    and ``removed`` events dropped. ``event_docs`` = {event_key: event.json}
    for EVERY event left in the index (totals are recomputed from them).
    ``reel_youtube_key`` and ``home_match`` ... (Ellipsis) keep the existing value;
    ``home_match`` None/"" clears it, a match key pins it (ValueError unless some
    event doc has that match with a video). A pin whose event is gone becomes None."""
    existing = existing or {}
    new_keys = {e["event_key"] for e in entries}
    kept = [e for e in existing.get("events") or []
            if e.get("event_key") not in new_keys and e.get("event_key") not in removed]
    events = kept + list(entries)
    events.sort(key=lambda e: (e.get("start_date") or "", e.get("published_at") or ""),
                reverse=True)
    teams, hours, shots, any_shots = set(), 0.0, 0, False
    for e in events:
        doc = event_docs.get(e["event_key"]) or {}
        teams.update(t["team_number"] for t in doc.get("teams") or [])
        st = doc.get("stats") or {}
        hours += float(st.get("robot_hours_tracked") or 0.0)
        if st.get("shots_counted") is not None:
            any_shots = True
            shots += int(st["shots_counted"])
    reel = existing.get("reel_youtube_key") if reel_youtube_key is ... else (reel_youtube_key or None)
    if home_match is ...:
        home = existing.get("home_match")
    elif not home_match:
        home = None
    else:
        home = _find_home_match(home_match, event_docs)
    if home and home.get("event_key") not in {e["event_key"] for e in events}:
        home = None
    return {"schema": "parallax.showcase.index", "version": VERSION, "generated_at": now_iso(),
            "totals": {"events": len(events), "matches": sum(int(e.get("n_matches") or 0) for e in events),
                       "teams": len(teams), "videos": sum(int(e.get("n_videos") or 0) for e in events),
                       "robot_hours_tracked": r(hours, 1),
                       "shots_counted": shots if any_shots else None},
            "reel_youtube_key": reel, "home_match": home, "events": events}


def _find_home_match(match_key: str, event_docs: dict) -> dict:
    """The {event_key, match_key} pin for a match that has a published video."""
    found = False
    for ek, doc in event_docs.items():
        for m in (doc or {}).get("matches") or []:
            if m.get("match_key") == match_key:
                found = True
                if m.get("video"):
                    return {"event_key": ek, "match_key": match_key}
    if found:
        raise ValueError(f"match {match_key} has no published video; publish it with --videos first")
    raise ValueError(f"match {match_key} was not found in any published event")


def featured_match(event_doc: dict) -> Optional[str]:
    """A match with a video: the latest playoff level first (finals), else the
    first qual with one."""
    with_video = [m for m in event_doc["matches"] if m.get("video")]
    if not with_video:
        return None
    best = max(with_video, key=lambda m: (_LEVEL_ORDER.get(m["comp_level"], -1),
                                          -m["set_number"], -m["match_number"]))
    return best["match_key"]


def index_entry(event_doc: dict) -> dict:
    st = event_doc["stats"]
    return {"event_key": event_doc["event_key"], "name": event_doc["name"],
            "year": event_doc["year"], "city": event_doc["city"],
            "start_date": event_doc["start_date"], "end_date": event_doc["end_date"],
            "n_matches": st["n_matches"], "n_teams": st["n_teams"], "n_videos": st["n_videos"],
            "published_at": now_iso(), "featured_match": featured_match(event_doc)}


# ================================================================= writer
def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items()
                if k not in ("generated_at", "published_at")}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class Writer:
    """Puts objects unless storage already holds the same content."""

    def __init__(self, storage, dry_run: bool = False):
        self.storage, self.dry_run = storage, dry_run
        self.stats: dict = {}          # kind -> {written, skipped, bytes}
        self.keys_written: list = []

    def _count(self, kind: str, wrote: bool, nbytes: int) -> None:
        s = self.stats.setdefault(kind, {"written": 0, "skipped": 0, "bytes": 0, "total_bytes": 0})
        s["written" if wrote else "skipped"] += 1
        s["total_bytes"] += nbytes
        if wrote:
            s["bytes"] += nbytes

    def put_json(self, key: str, obj: dict, kind: str) -> bool:
        body = dumps(obj)
        old = self.storage.get_bytes(key)
        if old is not None:
            try:
                same = _strip_volatile(json.loads(old)) == _strip_volatile(json.loads(body))
            except ValueError:
                same = False
            if same:
                self._count(kind, False, len(old))
                return False
        if not self.dry_run:
            self.storage.put_bytes(key, body, "application/json", JSON_CACHE_CONTROL)
        self.keys_written.append(key)
        self._count(kind, True, len(body))
        return True

    def put_file(self, key: str, path: Path, content_type: str, kind: str,
                 cache_control: str = MEDIA_CACHE_CONTROL) -> bool:
        size = Path(path).stat().st_size
        h = self.storage.head(key)
        if h is not None and h.get("md5") and h["md5"] == md5_file(path):
            self._count(kind, False, size)
            return False
        if not self.dry_run:
            self.storage.put_file(key, path, content_type, cache_control)
        self.keys_written.append(key)
        self._count(kind, True, size)
        return True

    def put_bytes(self, key: str, data: bytes, content_type: str, kind: str,
                  cache_control: str = MEDIA_CACHE_CONTROL) -> bool:
        h = self.storage.head(key)
        if h is not None and h.get("md5") and h["md5"] == md5_bytes(data):
            self._count(kind, False, len(data))
            return False
        if not self.dry_run:
            self.storage.put_bytes(key, data, content_type, cache_control)
        self.keys_written.append(key)
        self._count(kind, True, len(data))
        return True


def read_json(storage, key: str) -> Optional[dict]:
    b = storage.get_bytes(key)
    if b is None:
        return None
    try:
        return json.loads(b)
    except ValueError:
        return None


# ================================================================= media
def ffprobe(path) -> Optional[dict]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=avg_frame_rate,nb_read_packets,width,height,codec_name",
             "-of", "json", str(path)], capture_output=True, text=True, timeout=120).stdout
        st = (json.loads(out).get("streams") or [{}])[0]
        n, d = str(st.get("avg_frame_rate", "0/1")).split("/")
        return {"fps": float(n) / float(d) if float(d) else None,
                "n_frames": int(st["nb_read_packets"]) if st.get("nb_read_packets") else None,
                "width": st.get("width"), "height": st.get("height"),
                "codec": st.get("codec_name")}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def transcode(src: Path, dest: Path, height: int, log) -> None:
    """H.264 high, ``height`` px tall, same frames (passthrough: no frame is
    dropped or duplicated, so the draw log still lines up), no audio, faststart.
    CPU libx264 only: NVENC stays free for the pipeline."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", str(src),
           "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
           "-vf", f"scale=-2:{int(height)}:flags=lanczos",
           "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-profile:v", "high",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)]
    t0 = time.time()
    subprocess.run(cmd, check=True, timeout=3600)
    part.replace(dest)
    log(f"    transcoded {src.name} -> {dest.name} ({dest.stat().st_size / 1e6:.1f} MB, "
        f"{time.time() - t0:.0f} s)")


def make_thumb(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part.jpg")
    subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", str(src),
                    "-vf", "scale=640:-2:flags=lanczos", "-q:v", "4", "-frames:v", "1",
                    str(part)], check=True, timeout=120)
    part.replace(dest)


def render_tag(rendered_at: Optional[str], size: int, mtime: float) -> str:
    """Filename-safe id of one render: its rendered_at, else hud.mp4 size+mtime."""
    if rendered_at:
        return re.sub(r"[^0-9T]", "", str(rendered_at))
    return f"s{int(size)}m{int(mtime)}"


def cache_paths(replay_id: str, height: int, tag: str) -> tuple:
    """(transcode, thumbnail) cache paths for one render of one replay."""
    return (CACHE_DIR / f"{replay_id}_{int(height)}p_{tag}.mp4",
            CACHE_DIR / f"{replay_id}_thumb640_{tag}.jpg")


def _drop_old_cache(replay_id: str, keep: tuple) -> None:
    for p in CACHE_DIR.glob(f"{replay_id}_*"):
        if p not in keep:
            p.unlink(missing_ok=True)


def prepare_video(replay_dir: Path, replay_id: str, draw_frames: list, height: int,
                  log, rendered_at: Optional[str] = None) -> tuple:
    """(mp4 path, thumb path | None, probe) of the cached web copy of the
    replay's CURRENT render (cache keyed by its render time), transcoding when
    the cache has none. Raises RuntimeError when the frame count does not
    match the draw log."""
    src = replay_dir / "hud.mp4"
    if not src.is_file():
        raise RuntimeError("replay has no hud.mp4")
    st = src.stat()
    out, thumb_out = cache_paths(replay_id, height, render_tag(rendered_at, st.st_size,
                                                               st.st_mtime))
    if not out.is_file():
        transcode(src, out, height, log)
    _drop_old_cache(replay_id, (out, thumb_out))
    probe = ffprobe(out)
    if not probe or not probe.get("fps"):
        raise RuntimeError("ffprobe failed on the transcode")
    if probe["n_frames"] != len(draw_frames):
        out.unlink(missing_ok=True)
        raise RuntimeError(f"transcode has {probe['n_frames']} frames, draw log "
                           f"{len(draw_frames)} lines")
    thumb = None
    tsrc = replay_dir / "thumb.jpg"
    if tsrc.is_file():
        thumb = thumb_out
        if not thumb.is_file():
            make_thumb(tsrc, thumb)
    return out, thumb, probe


# ================================================================= event info
def event_info(event_key: str, db_path=None) -> dict:
    """{name, city, start_date, end_date}: the app DB's events table, else the
    local TBA fixture, else TBA itself when TBA_API_KEY is set, else nulls."""
    import sqlite3
    from web.scouting import loader
    blank = {"name": None, "city": None, "start_date": None, "end_date": None}
    try:
        conn = sqlite3.connect(f"file:{db_path or loader.default_db_path()}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT event_name, location, start_date, end_date FROM events "
                               "WHERE event_key = ?", (event_key,)).fetchone()
        finally:
            conn.close()
        if row:
            return {"name": row[0], "city": row[1], "start_date": row[2], "end_date": row[3]}
    except sqlite3.Error:
        pass
    from web import tba
    local = tba.load_local_event(event_key)
    ev = (local or {}).get("event")
    if not ev and tba.get_api_key():
        try:
            import httpx
            resp = httpx.get(f"{tba.TBA_BASE_URL}/event/{event_key}",
                             headers={"X-TBA-Auth-Key": tba.get_api_key()}, timeout=15.0)
            ev = resp.json() if resp.status_code == 200 else None
        except Exception:                                # network down: fall back to nulls
            ev = None
    if not ev:
        return blank
    city = ", ".join(x for x in (ev.get("city"), ev.get("state_prov")) if x) or None
    return {"name": ev.get("name"), "city": city, "start_date": ev.get("start_date"),
            "end_date": ev.get("end_date")}


# ================================================================= publish one event
def publish_event(event_key: str, storage, writer: Writer, videos_spec: str, height: int,
                  log, rerender_stale: bool = True, prune: bool = False) -> dict:
    from web.scouting import api, export, loader, registry, timeline

    t0 = time.time()
    year = loader.event_season_year(event_key)
    matches, skipped = api._load(event_key)
    if not matches:
        raise SystemExit(f"{event_key}: no analysed matches (is it processed?)")
    available = {m.key for m in registry.available_metrics(year)}
    envs = {k: registry.run_metric(event_key, k, None, api.DB_PATH)
            for k in METRIC_KEYS if k in available}
    log(f"{event_key}: {len(matches)} matches ({len(skipped)} skipped), metrics "
        f"{', '.join(envs) or 'none'} ({time.time() - t0:.0f} s)")
    info = event_info(event_key)
    want_video = resolve_video_selection(videos_spec, event_key, [m.match_key for m in matches],
                                         {m.match_key: m.replay_created_at for m in matches})
    if videos_spec.strip().startswith("since:"):
        log(f"  --videos {videos_spec}: {len(want_video)} matches "
            f"({', '.join(short_match(k) for k in sorted(want_video)) or 'none'})")
    has_shooting = "shooting_passing" in envs
    out = {"videos": 0, "video_failures": [], "render_failures": [], "no_replay_video": [],
           "skipped": list(skipped), "video_rows": [], "dropped_refs": [], "pruned": [],
           "kept_stale": []}

    match_docs = {}
    for md in sorted(matches, key=lambda m: match_sort_key(m.comp_level, m.set_number,
                                                           m.match_number)):
        mk = md.match_key
        tl = timeline.for_match(md)
        robots = robots_block(export.match_robots(md, None))
        draw = read_draw_frames(md.replay_dir)
        replay_dir = Path(md.replay_dir) if md.replay_dir else None
        if not replay_dir or not (replay_dir / "hud.mp4").is_file():
            out["no_replay_video"].append(short_match(mk))
        video = video_for_match(event_key, md, replay_dir, draw, height, storage, writer,
                                mk in want_video, prune, rerender_stale, out, log)
        if video:
            out["videos"] += 1
        doc = build_match(event_key, md, tl, robots, draw, video, has_shooting)
        match_docs[mk] = doc
        writer.put_json(f"site/events/{event_key}/matches/{mk}.json", doc, "match json")

    if prune:
        for key in prune_keys(storage.list(f"media/{event_key}/"), event_key, want_video):
            out["pruned"].append(key)
            log(f"  prune: {'would delete' if writer.dry_run else 'deleting'} {key}")
            if not writer.dry_run:
                storage.delete(key)

    event_doc = build_event(event_key, year, info, matches, envs, match_docs)
    ranks, n_ranked = build_ranks(event_doc["teams"], envs)
    writer.put_json(f"site/events/{event_key}/event.json", event_doc, "event json")
    for row in event_doc["teams"]:
        t = row["team_number"]
        key = f"site/events/{event_key}/teams/{t}.json"
        writer.put_json(key, build_team(event_key, year, t, event_doc, envs, ranks, n_ranked,
                                        previous=read_json(storage, key)), "team json")
    fb = event_doc.get("field")
    if fb:
        from web.scouting import geometry
        writer.put_file(f"site/{fb['image']}", geometry.field_image(year)["path"], "image/jpeg",
                        "field jpg", cache_control="public, max-age=86400")
    out.update({"event_doc": event_doc, "seconds": time.time() - t0})
    return out


def publish_video(event_key: str, md, replay_dir: Optional[Path], draw: Optional[list],
                  height: int, storage, writer: Writer, rerender_stale: bool, out: dict,
                  log) -> Optional[dict]:
    """Make sure the replay's HUD is fresh (re-rendering it when stale), then
    transcode + upload it. Returns the match's video block, or None. Appends
    one row to ``out['video_rows']``: {match, status, old, new, seconds, note}."""
    mk, name = md.match_key, short_match(md.match_key)
    row = {"match": name, "status": None, "old": None, "new": None, "seconds": None, "note": ""}
    out["video_rows"].append(row)
    if not draw or not replay_dir:
        row.update(status="failed", note="no draw log")
        out["video_failures"].append(f"{name}: no draw log")
        return None
    state = hud_state(replay_dir, md.replay_id)
    row["old"] = row["new"] = state["rendered_at"]
    if state["stale"]:
        why = "newer: " + ", ".join(state["stale"])
        if not rerender_stale:
            row.update(status="skipped-stale", note=why)
            log(f"  WARNING {name}: HUD is STALE ({why}); not publishing its video "
                "(run without --no-rerender to re-render it)")
            return None
        if writer.dry_run:
            row.update(status="would re-render", note=why)
            log(f"  {name}: would re-render ({why}), transcode + upload")
            return None
        log(f"  {name}: HUD stale ({why}); re-rendering ...")
        ok, secs, msg = rerender(md.replay_id)
        row["seconds"] = round(secs, 1)
        if not ok:
            row.update(status="render-failed", note=msg)
            out["render_failures"].append(f"{name}: {msg}")
            log(f"  {name}: RE-RENDER FAILED: {msg}")
            return None
        state = hud_state(replay_dir, md.replay_id)
        row["new"] = state["rendered_at"]
        rendered = (read_json_file(replay_dir / "render.json") or {}).get("frames")
        if state["stale"] or rendered != len(draw):
            msg = (f"still stale after re-render ({', '.join(state['stale'])})" if state["stale"]
                   else f"render has {rendered} frames, draw log {len(draw)} lines")
            row.update(status="render-failed", note=msg)
            out["render_failures"].append(f"{name}: {msg}")
            log(f"  {name}: RE-RENDER FAILED: {msg}")
            return None
        row.update(status="re-rendered", note=msg)
        log(f"  {name}: re-rendered in {secs:.0f} s ({msg})")
    else:
        row["status"] = "fresh"
        if writer.dry_run:
            log(f"  {name}: HUD fresh; would transcode + upload")
            return None
    media_base = f"media/{event_key}/{mk}"
    try:
        mp4, thumb, probe = prepare_video(replay_dir, md.replay_id, draw, height, log,
                                          state["rendered_at"])
        writer.put_file(f"{media_base}/hud.mp4", mp4, "video/mp4", "mp4")
        if thumb is not None:
            writer.put_file(f"{media_base}/thumb.jpg", thumb, "image/jpeg", "jpg")
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:
        row.update(status="failed", note=str(e))
        out["video_failures"].append(f"{name}: {e}")
        log(f"  {name}: VIDEO FAILED: {e}")
        return None
    md5s = (md5_file(mp4), md5_file(thumb) if thumb is not None else None)
    video = video_block(event_key, mk, md.replay_id, draw, probe, state["rendered_at"], md5s)
    if thumb is None:
        video["thumb"] = None
    return video


def patch_archetypes(event_key: str, storage, writer: Writer, log) -> dict:
    """--archetypes-only: add (or refresh) the archetype fields on an event that
    is already published, touching only its event.json and team files. No match
    file, video or HUD render is read or written."""
    from web.scouting import api, loader, registry

    doc = read_json(storage, f"site/events/{event_key}/event.json")
    if not doc:
        raise ValueError(f"{event_key} is not published yet: publish it in full first")
    year = loader.event_season_year(event_key)
    if "archetype" not in {m.key for m in registry.available_metrics(year)}:
        raise ValueError(f"{event_key}: the archetype metric does not apply to {year}")
    env = registry.run_metric(event_key, "archetype", None, api.DB_PATH)
    envs = {"archetype": env}
    for row in doc.get("teams") or []:
        row["archetype"] = archetype_row(team_entry(envs, "archetype", row["team_number"]))
    doc["archetypes"] = archetype_summary(env, doc.get("teams") or [])
    writer.put_json(f"site/events/{event_key}/event.json", doc, "event json")
    missing = []
    for row in doc.get("teams") or []:
        key = f"site/events/{event_key}/teams/{row['team_number']}.json"
        tdoc = read_json(storage, key)
        if not tdoc:
            missing.append(row["team_number"])
            continue
        tdoc["summary"] = row
        writer.put_json(key, with_team_extras(tdoc, tdoc), "team json")
    a = doc["archetypes"]
    log(f"{event_key}: {len(doc.get('teams') or [])} teams, height {a['height_class']}, "
        f"shooter {a['shooter']}" + (f"; no team file for {missing}" if missing else ""))
    return {"event_doc": doc, "missing_team_files": missing}


def patch_teams(event_key: str, storage, writer: Writer, log, workers: int = 4,
                only_teams: Optional[set] = None) -> dict:
    """--teams-only / --team-media: build every team's robot photos, highlight
    clips and facts for an event that is already published. Reads the
    published event, team and match files plus the local replays; writes
    team files and media/<ev>/teams/ only (no match file, HUD video or
    render). A dry run picks and reports, and renders nothing."""
    import showcase_teams as st
    from web.scouting import api

    t0 = time.time()
    event_doc = read_json(storage, f"site/events/{event_key}/event.json")
    if not event_doc:
        raise ValueError(f"{event_key} is not published yet: publish it in full first")
    team_docs, match_docs = {}, {}
    for row in event_doc.get("teams") or []:
        d = read_json(storage, f"site/events/{event_key}/teams/{row['team_number']}.json")
        if d:
            team_docs[row["team_number"]] = d
    for m in event_doc.get("matches") or []:
        d = read_json(storage, f"site/events/{event_key}/matches/{m['match_key']}.json")
        if d:
            match_docs[m["match_key"]] = d
    matches, _ = api._load(event_key)
    mds = {m.match_key: m for m in matches}
    stale = sorted(short_match(mk) for mk, d in match_docs.items()
                   if (d.get("video") or {}).get("replay_id") and mk in mds
                   and d["video"]["replay_id"] != mds[mk].replay_id)
    if stale:
        log(f"  WARNING {event_key}: {len(stale)} matches were re-analysed since they were "
            f"published ({', '.join(stale[:8])}{' ...' if len(stale) > 8 else ''}); their "
            "highlights use the new tracking with the published shot list. Publish the event "
            "in full to line them up")
    plan = st.plan_event(event_key, event_doc, team_docs, match_docs, mds, log, workers,
                         only_teams)
    teams = [t for t in plan if t != "_ctx" and t in team_docs]
    n_ph = sum(len(plan[t]["photos"]) for t in teams)
    n_cl = sum(len(plan[t]["moments"]) for t in teams)
    out = {"teams": len(teams), "photos": n_ph, "clips": n_cl, "no_photos": [], "no_clips": [],
           "deleted": []}
    if writer.dry_run:
        for t in teams:
            log(f"  {t}: would cut {len(plan[t]['photos'])} photos, "
                f"{', '.join(m['kind'] + ' ' + short_match(m['match_key']) for m in plan[t]['moments']) or 'no clips'}")
        return out
    rendered = st.render_event(event_key, plan, log, workers)
    for t in teams:
        base = f"media/{event_key}/teams/{t}"
        keep, photos, clips = set(), [], []
        for i, ph in enumerate(rendered[t]["photos"], 1):
            key = f"{base}/photo{i}.jpg"
            writer.put_file(key, ph["path"], "image/jpeg", "team photo")
            keep.add(key)
            row = ph["row"]
            photos.append({"url": versioned(f"{event_key}/teams/{t}/photo{i}.jpg", md5_file(ph["path"])),
                           "width": st.PHOTO_OUT_PX, "height": st.PHOTO_OUT_PX,
                           "match_key": ph["match_key"], "label": ph["label"],
                           "alliance": ph.get("alliance"), "frame": row[st.R_FRAME],
                           "camera": ph.get("camera") or "main"})
        for cl in rendered[t]["clips"]:
            name = f"clip_{cl['kind']}"
            writer.put_file(f"{base}/{name}.mp4", cl["path"], "video/mp4", "team clip")
            keep.add(f"{base}/{name}.mp4")
            poster = None
            if Path(cl["poster"]).is_file():
                writer.put_file(f"{base}/{name}.jpg", cl["poster"], "image/jpeg", "team clip poster")
                keep.add(f"{base}/{name}.jpg")
                poster = versioned(f"{event_key}/teams/{t}/{name}.jpg", md5_file(cl["poster"]))
            title, caption = st.highlight_text(cl, t)
            meta = cl["meta"]
            clips.append({"kind": cl["kind"], "title": title, "caption": caption,
                          "match_key": cl["match_key"], "label": cl["label"],
                          "url": versioned(f"{event_key}/teams/{t}/{name}.mp4", md5_file(cl["path"])),
                          "poster": poster, "width": meta["width"], "height": meta["height"],
                          "fps": meta["fps"], "duration_s": meta["duration_s"],
                          "start_frame": cl["f0"], "end_frame": cl["f1"], "stats": cl["stats"],
                          "rank": cl.get("rank"), "ranked": cl.get("ranked")})
        for key in sorted(k for k in storage.list(f"{base}/") if k not in keep):
            storage.delete(key)                    # a photo or clip this team no longer has
            out["deleted"].append(key)
        tdoc = team_docs[t]
        tdoc["facts"] = st.team_facts(tdoc)
        tdoc["photos"], tdoc["highlights"] = photos, clips
        writer.put_json(f"site/events/{event_key}/teams/{t}.json", tdoc, "team json")
        if not photos:
            out["no_photos"].append(t)
        if not clips:
            out["no_clips"].append(t)
    out["photos"] = sum(len(rendered[t]["photos"]) for t in teams)
    out["clips"] = sum(len(rendered[t]["clips"]) for t in teams)
    log(f"{event_key}: {len(teams)} teams, {out['photos']} photos, {out['clips']} clips "
        f"({time.time() - t0:.0f} s); no photos: {out['no_photos'] or 'none'}; "
        f"no clips: {out['no_clips'] or 'none'}")
    return out


def rebuild_team_indexes(storage, writer: Writer, log) -> int:
    """site/teams/<team>.json for every team of every published event (read
    back from storage, so it is right after any kind of publish), and delete
    the index of a team that is no longer published anywhere."""
    import showcase_teams as st
    idx = read_json(storage, "site/index.json") or {}
    per_team: dict = {}
    for e in idx.get("events") or []:
        ek = e["event_key"]
        ev = read_json(storage, f"site/events/{ek}/event.json")
        if not ev:
            continue
        for row in ev.get("teams") or []:
            t = row["team_number"]
            tdoc = read_json(storage, f"site/events/{ek}/teams/{t}.json") or {"summary": row}
            per_team.setdefault(t, []).append(st.index_event_entry(ev, tdoc))
    stamp = now_iso()
    for t, entries in sorted(per_team.items()):
        writer.put_json(f"site/teams/{t}.json", st.build_team_index(t, entries, stamp),
                        "team index json")
    keep = {f"site/teams/{t}.json" for t in per_team}
    gone = [k for k in storage.list("site/teams/") if k not in keep]
    for k in gone:
        if not writer.dry_run:
            storage.delete(k)
    multi = sum(1 for v in per_team.values() if len(v) > 1)
    log(f"team index: {len(per_team)} teams, {multi} at more than one event"
        + (f", {len(gone)} removed" if gone else ""))
    return len(per_team)


def read_json_file(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def prune_keys(keys, event_key: str, keep_match_keys) -> list:
    """Published media keys (media/<ev>/<match>/...) of matches NOT in
    ``keep_match_keys``. Team media (media/<ev>/teams/...) is never a match's."""
    out = []
    for k in keys:
        parts = k.split("/")
        if len(parts) >= 4 and parts[0] == "media" and parts[1] == event_key \
                and parts[2] != "teams" and parts[2] not in keep_match_keys:
            out.append(k)
    return sorted(out)


def published_video(storage, event_key: str, match_key: str) -> tuple:
    """(video block an earlier publish wrote | None, its mp4 still in storage)."""
    old = read_json(storage, f"site/events/{event_key}/matches/{match_key}.json")
    v = (old or {}).get("video")
    if not v:
        return None, False
    return with_versions(storage, v)


def with_versions(storage, video: dict) -> tuple:
    """(copy of a published video block with url/thumb versioned by the md5
    of what storage holds now, mp4 present). Older bundles wrote bare URLs;
    a kept video gets its ``?v=`` this way without re-uploading."""
    v = dict(video)
    h = storage.head(f"media/{unversioned(v['url'])}")
    if h is None:
        return v, False
    v["url"] = versioned(v["url"], h.get("md5"))
    if v.get("thumb"):
        th = storage.head(f"media/{unversioned(v['thumb'])}")
        v["thumb"] = versioned(v["thumb"], th.get("md5")) if th else None
    return v, True


def refresh_reason(old_video: dict, replay_id: str, state: dict, media_ok: bool) -> Optional[str]:
    """Why a published video is out of date (None = it is current: same
    replay, same render, render fresh, mp4 present)."""
    if old_video.get("replay_id") != replay_id:
        return "the match was re-analysed (new replay) since it was published"
    why = []
    if not media_ok:
        why.append("its mp4 is missing from storage")
    if old_video.get("rendered_at") != state.get("rendered_at"):
        why.append(f"published from render {old_video.get('rendered_at')}, replay's current "
                   f"render is {state.get('rendered_at')}")
    if state.get("stale"):
        why.append("HUD is stale (newer: " + ", ".join(state["stale"]) + ")")
    return "; ".join(why) or None


def can_keep_stale(old_video: Optional[dict], media_ok: bool, replay_id: str) -> bool:
    """A stale published video may stay up (with a warning) only while it
    still shows this replay's analysis and its mp4 exists."""
    return bool(old_video) and media_ok and old_video.get("replay_id") == replay_id


def video_for_match(event_key: str, md, replay_dir: Optional[Path], draw: Optional[list],
                    height: int, storage, writer: Writer, selected: bool, prune: bool,
                    rerender_stale: bool, out: dict, log) -> Optional[dict]:
    """The match's video block for this publish.

    * pruned (``--prune-videos``, not selected): None; its media is deleted later.
    * selected (``--videos``): re-render if stale, transcode, upload.
    * not selected but already published: kept untouched when current; when
      out of date (stale HUD, other render, other replay, mp4 gone) it is
      refreshed like a selected video, or under ``--no-rerender`` kept with a
      warning (dropped only when the replay changed or the mp4 is gone).
    """
    mk, name = md.match_key, short_match(md.match_key)
    if prune and not selected:
        return None
    old, media_ok = published_video(storage, event_key, mk)

    def state():
        return (hud_state(replay_dir, md.replay_id) if replay_dir
                else {"rendered_at": None, "rendered_epoch": None, "stale": ["no replay dir"]})

    if not selected:
        if not old:
            return None
        st = state()
        why = refresh_reason(old, md.replay_id, st, media_ok)
        if why is None:
            out["video_rows"].append({"match": name, "status": "fresh", "old": st["rendered_at"],
                                      "new": st["rendered_at"], "seconds": None,
                                      "note": "published video is current (kept)"})
            return old
        if not rerender_stale and st["stale"]:
            if can_keep_stale(old, media_ok, md.replay_id):
                return keep_stale(old, name, why, st, event_key, out, log)
            return drop(name, why, st, out, log)
        log(f"  {name}: published video out of date ({why}); refreshing it")
    v = publish_video(event_key, md, replay_dir, draw, height, storage, writer,
                      rerender_stale, out, log)
    if v is not None:
        return v
    row = out["video_rows"][-1]
    if old and can_keep_stale(old, media_ok, md.replay_id):
        if writer.dry_run:
            return old                       # nothing changes in a dry run
        if row["status"] == "skipped-stale":
            out["video_rows"].pop()
            return keep_stale(old, name, row["note"], {"rendered_at": old.get("rendered_at")},
                              event_key, out, log)
    if old:
        out["dropped_refs"].append(f"{name}: {row['status']} ({row['note']})")
    return None


def keep_stale(old: dict, name: str, why: str, st: dict, event_key: str, out: dict,
               log) -> dict:
    cmd = f".venv/bin/python scripts/publish_showcase.py {event_key} --videos {name}"
    out["video_rows"].append({"match": name, "status": "kept-stale",
                              "old": old.get("rendered_at"), "new": st.get("rendered_at"),
                              "seconds": None, "note": why})
    out["kept_stale"].append({"match": name, "why": why, "command": cmd})
    log(f"  WARNING {name}: keeping an out-of-date published video ({why}) because of "
        f"--no-rerender; refresh with: {cmd}")
    return old


def drop(name: str, why: str, st: dict, out: dict, log) -> None:
    out["video_rows"].append({"match": name, "status": "dropped", "old": None,
                              "new": st.get("rendered_at"), "seconds": None, "note": why})
    out["dropped_refs"].append(f"{name}: {why}")
    log(f"  {name}: dropped the published video reference ({why})")
    return None


# ================================================================= list / unpublish
def list_published(storage) -> int:
    idx = read_json(storage, "site/index.json")
    print(f"storage: {storage.describe()}")
    if not idx:
        print("nothing published (no site/index.json)")
        return 0
    t = idx.get("totals") or {}
    print(f"generated {idx.get('generated_at')}  reel={idx.get('reel_youtube_key')}  "
          f"home={(idx.get('home_match') or {}).get('match_key')}  "
          f"totals: {json.dumps(t)}")
    for e in idx.get("events") or []:
        ek = e["event_key"]
        n_site = sum(1 for _ in storage.list(f"site/events/{ek}/"))
        media = list(storage.list(f"media/{ek}/"))
        print(f"  {ek:14s} {e.get('name')!s:32.32s} {e.get('n_matches')} matches, "
              f"{e.get('n_teams')} teams, {e.get('n_videos')} videos; {n_site} site files, "
              f"{len(media)} media files; published {e.get('published_at')}")
    return 0


def unpublish(storage, event_key: str, yes: bool, dry_run: bool) -> int:
    keys = list(storage.list(f"site/events/{event_key}/")) + list(storage.list(f"media/{event_key}/"))
    if not keys:
        print(f"{event_key}: nothing published")
    if not yes:
        print(f"would delete {len(keys)} objects for {event_key} from {storage.describe()}; "
              "re-run with --yes to delete")
        return 1
    for k in keys:
        if not dry_run:
            storage.delete(k)
    idx = read_json(storage, "site/index.json")
    if idx:
        left = [e for e in idx.get("events") or [] if e["event_key"] != event_key]
        docs = {e["event_key"]: read_json(storage, f"site/events/{e['event_key']}/event.json")
                for e in left}
        new = merge_index(idx, [], docs, removed=(event_key,))
        if not dry_run:
            storage.put_bytes("site/index.json", dumps(new), "application/json", JSON_CACHE_CONTROL)
            rebuild_team_indexes(storage, Writer(storage, dry_run), print)
    print(f"{'(dry run) would delete' if dry_run else 'deleted'} {len(keys)} objects for "
          f"{event_key}; index updated")
    return 0


# ================================================================= main
def load_env() -> None:
    """Fill S3 / TBA settings from the repo .env without overriding the real
    environment (same as the RoboRecon and Drive settings)."""
    from web.scouting import export
    export._load_dotenv()


def print_summary(writer: Writer, results: dict, seconds: float, dry: bool) -> None:
    print(f"\n{'DRY RUN: nothing written. ' if dry else ''}summary ({seconds:.0f} s):")
    tw = tb = 0
    for kind, s in sorted(writer.stats.items()):
        print(f"  {kind:11s} {s['written']:4d} written ({s['bytes'] / 1e6:7.2f} MB), "
              f"{s['skipped']:4d} unchanged; {s['total_bytes'] / 1e6:7.2f} MB total")
        tw += s["written"]
        tb += s["bytes"]
    print(f"  {'all':11s} {tw:4d} written ({tb / 1e6:7.2f} MB)")
    for ek, res in results.items():
        print(f"  {ek}: {res['videos']} videos in the bundle, {res['seconds']:.0f} s")
        if res["video_failures"]:
            print(f"    video failures: {'; '.join(res['video_failures'])}")
        if res["skipped"]:
            print(f"    matches not analysed (left out): "
                  f"{', '.join(short_match(s.get('match_key', '?')) + ' (' + str(s.get('reason')) + ')' for s in res['skipped'])}")
        if res["no_replay_video"]:
            print(f"    matches without a replay hud.mp4: {', '.join(res['no_replay_video'])}")
        if res["video_rows"]:
            print("    videos:")
            for row in res["video_rows"]:
                secs = f"{row['seconds']:.0f} s" if row["seconds"] is not None else ""
                print(f"      {row['match']:8s} {row['status']:15s} {row['old'] or '-'} -> "
                      f"{row['new'] or '-'} {secs:>6s}  {row['note']}")
        if res["render_failures"]:
            print(f"    RENDER FAILURES (published without video): "
                  f"{'; '.join(res['render_failures'])}")
        if res["dropped_refs"]:
            print(f"    video references dropped: {'; '.join(res['dropped_refs'])}")
        if res["pruned"]:
            print(f"    pruned media ({'would delete' if dry else 'deleted'}): "
                  f"{', '.join(res['pruned'])}")
        if res["kept_stale"]:
            print(f"    WARNING: {len(res['kept_stale'])} published video(s) are OUT OF DATE and "
                  "were kept because of --no-rerender:")
            for k in res["kept_stale"]:
                print(f"      {k['match']}: {k['why']}\n        refresh: {k['command']}")
        print(f"    videos: {video_totals(res)}")


def video_totals(res: dict) -> str:
    """'N fresh, N re-rendered, N kept-stale, N dropped, N pruned' (+ dry-run /
    failure counts when there are any)."""
    c = Counter(row["status"] for row in res["video_rows"])
    pruned = len({k.split("/")[2] for k in res["pruned"]})
    parts = [f"{c['fresh']} fresh", f"{c['re-rendered']} re-rendered",
             f"{c['kept-stale']} kept-stale", f"{len(res['dropped_refs'])} dropped",
             f"{pruned} pruned"]
    if c["would re-render"]:
        parts.append(f"{c['would re-render']} would re-render")
    failed = c["render-failed"] + c["failed"]
    if failed:
        parts.append(f"{failed} failed")
    if c["skipped-stale"]:
        parts.append(f"{c['skipped-stale']} skipped-stale (not published)")
    return ", ".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("events", nargs="*", help="event keys to (re)publish")
    ap.add_argument("--videos", default="none",
                    help="all | none | since:YYYY-MM-DD (replay created on/after) | comma "
                         "list of matches (qm8,f1m1,...): which replay videos to (re-render "
                         "if stale,) transcode + upload (default none). Matches already published "
                         "with an out-of-date video are refreshed too")
    ap.add_argument("--no-rerender", action="store_true",
                    help="never re-render: a new stale video is not published, an out-of-date "
                         "published one is kept with a warning")
    ap.add_argument("--prune-videos", action="store_true",
                    help="delete published media of the named events' matches that are not "
                         "in this run's --videos selection (and null their references)")
    ap.add_argument("--video-height", type=int, default=720)
    ap.add_argument("--dest", choices=("local", "s3"), default=None,
                    help="default: s3 when a bucket is configured, else local")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reel-youtube", default=None, metavar="KEY",
                    help="YouTube key of the reel shown on the home page ('' clears)")
    ap.add_argument("--home-match", default=None, metavar="MATCH",
                    help="pin the match the home page plays, kept across publishes; '' clears it "
                         "and the home page goes back to the newest event's featured match")
    ap.add_argument("--archetypes-only", action="store_true",
                    help="only add/refresh robot archetypes on events already published "
                         "(event.json + team files; no match files, videos or renders)")
    ap.add_argument("--teams-only", action="store_true",
                    help="only build team photos, highlight clips and facts for events already "
                         "published (team files + media/<ev>/teams/; no match files or HUD videos)")
    ap.add_argument("--team-media", action="store_true",
                    help="with a full publish: rebuild team photos and highlight clips too "
                         "(without it a publish keeps the ones the team files already have)")
    ap.add_argument("--only-teams", default="", metavar="N,N",
                    help="limit --teams-only / --team-media to these team numbers")
    ap.add_argument("--workers", type=int, default=4,
                    help="clips and photos cut at a time (CPU; default 4)")
    ap.add_argument("--list", action="store_true", help="show what is published")
    ap.add_argument("--unpublish", metavar="EVENT", help="delete an event's keys (needs --yes)")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--allow-partner-sim", action="store_true",
                    help="allow 2026manta*/2026sonar* (partner-simulator) events")
    args = ap.parse_args(argv)

    for ek in args.events + ([args.unpublish] if args.unpublish else []):
        if partner_blocked(ek, args.allow_partner_sim):
            print(f"refusing {ek}: a partner-simulator event (2026manta*/2026sonar*); "
                  "pass --allow-partner-sim if you really mean to publish it", file=sys.stderr)
            return 2
    if not (args.events or args.list or args.unpublish or args.reel_youtube is not None
            or args.home_match is not None):
        ap.error("name at least one event (or --list / --unpublish / --reel-youtube / --home-match)")

    load_env()
    settings = sc_config.load()
    try:
        storage = from_settings(settings, args.dest)
    except ImportError:
        print("S3 storage needs boto3: .venv/bin/pip install boto3", file=sys.stderr)
        return 2
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    if args.list:
        return list_published(storage)
    if args.unpublish:
        return unpublish(storage, args.unpublish, args.yes, args.dry_run)

    print(f"publishing to {storage.describe()}{' (dry run)' if args.dry_run else ''}")
    t0 = time.time()
    writer = Writer(storage, args.dry_run)
    if args.archetypes_only:
        for ek in args.events:
            try:
                patch_archetypes(ek, storage, writer, print)
            except ValueError as e:
                print(f"{ek}: {e}", file=sys.stderr)
                return 2
        rebuild_team_indexes(storage, writer, print)
        for kind, st in sorted(writer.stats.items()):
            print(f"  {kind}: {st['written']} {'would be ' if args.dry_run else ''}written, "
                  f"{st['skipped']} unchanged")
        return 0
    try:
        only_teams = {int(x) for x in args.only_teams.split(",") if x.strip()} or None
    except ValueError:
        ap.error("--only-teams takes team numbers: 254,2102")
    if args.teams_only:
        for ek in args.events:
            try:
                patch_teams(ek, storage, writer, print, args.workers, only_teams)
            except ValueError as e:
                print(f"{ek}: {e}", file=sys.stderr)
                return 2
        rebuild_team_indexes(storage, writer, print)
        for kind, st in sorted(writer.stats.items()):
            print(f"  {kind}: {st['written']} {'would be ' if args.dry_run else ''}written "
                  f"({st['bytes'] / 1e6:.1f} MB), {st['skipped']} unchanged")
        return 0
    results = {}
    for ek in args.events:
        try:
            results[ek] = publish_event(ek, storage, writer, args.videos, args.video_height,
                                        print, rerender_stale=not args.no_rerender,
                                        prune=args.prune_videos)
        except ValueError as e:
            print(f"{ek}: {e}", file=sys.stderr)
            return 2

    existing = read_json(storage, "site/index.json")
    entries = [index_entry(res["event_doc"]) for res in results.values()]
    docs = {ek: res["event_doc"] for ek, res in results.items()}
    for e in (existing or {}).get("events") or []:
        if e["event_key"] not in docs:
            docs[e["event_key"]] = read_json(storage, f"site/events/{e['event_key']}/event.json")
    reel = ... if args.reel_youtube is None else args.reel_youtube.strip()
    home = ... if args.home_match is None else args.home_match.strip()
    try:
        index = merge_index(existing, entries, docs, reel, home_match=home)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    writer.put_json("site/index.json", index, "index json")
    if args.team_media:
        for ek in args.events:
            patch_teams(ek, storage, writer, print, args.workers, only_teams)
    rebuild_team_indexes(storage, writer, print)
    print_summary(writer, results, time.time() - t0, args.dry_run)
    failed = [f for res in results.values() for f in res["render_failures"]]
    if failed:
        print(f"\n{len(failed)} HUD render(s) FAILED; those matches were published without "
              "video", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
