#!/usr/bin/env python3
"""Accuracy numbers for the Parallax showcase "How it works" page (site/accuracy.json).

  .venv/bin/python scripts/showcase_accuracy.py                         # build + publish
  .venv/bin/python scripts/showcase_accuracy.py --dest local --dry-run
  .venv/bin/python scripts/showcase_accuracy.py --runs 2 --since 2026-12-01

Every accuracy figure on the page is read from the one file this writes, so a
pipeline change is one command to refresh. Shape: showcase/DATA.md, "Accuracy
numbers (site/accuracy.json)". Definitions are the blog's (docs/blog/README.md,
"Where the numbers come from"), recomputed on current data. CPU only: no model,
no GPU, no network, no paid API (the wrong-team audit is POOLED from existing
audit dirs, never re-run).

GROUND TRUTH. The four hand-tracked matches are scored with
scripts/score_ground_truth.score_replay ("visible" keyframes, 1.0 m radius,
0.25 s grid). Per match the newest ``--runs`` DISTINCT replays that pass the
CURRENT PIPELINE RULE below are scored; per-match shares and misid_s are the
mean over those runs (min/max in ``spread``), ``mean`` is the unweighted mean of
the matches. Position error is pooled: median / p90 over every matched sample
of the match's runs (per match) or of all runs (mean). ``tracked`` is the
POOLED share of visible GT samples with a pipeline robot within the radius
(= right + no_team + wrong exactly; the scorer's per-robot-mean ``coverage``
differs by well under a point). ``lblFar`` (label_on_wrong_robot) has another
denominator (samples where the team's label is present at all), so it is not
part of the partition and is not published. Method and numbers match
data/eval/showcase_accuracy_dec6/gt_scores.json (the session that ran the
December GT jobs).

PREVIOUS is the mid-November default runs (PREVIOUS_RUNS, Nov 16-18) re-scored
with exactly today's method, so then-vs-now is like for like; the blog's
printed 86 / 75 / 1.1 (older scorer setting, shift 0.475) are kept only as
``previous.blog``.

CURRENT PIPELINE RULE (which replays represent the current default pipeline):
  1. complete, full match (a teleop period, not ``auto_period_only``), window
     labels on (summary.window_labels), created on/after ``--since``;
  2. its main calibration (summary.calibration_version) is one of the match's
     event's stored calibrations: a job run while another event was loaded
     (a0eb2181, qm8 with a 2026sonartru calibration) is junk;
  3. its effective knob values equal the LAUNCH PROFILE: code defaults in
     web/job_config.py overlaid with the env exports of web/start_all.sh (the
     script :8004 runs; e.g. WINDOW_LABELS_LINEUP_MIN_P=0.90). Effective value =
     the replay's ``summary.config`` (its non-default knobs at run time) over the
     current code defaults. Knobs that cannot change tracking or labels are
     ignored (section "Uploads": gdrive_upload*). A config key that is no
     longer a knob (a removed experiment) rejects the replay. An explicit
     ``output_center_push_m`` other than the default is an A/B arm (b545425b);
  4. a replay made before the push knob existed (no push record, no knob in
     its config) is scored with ``score_shift_m`` = default push (0.35 m, the
     same geometry, applied afterwards); one carrying summary.output_center_push
     is not shifted again;
  5. a replay whose tracks equal an already chosen one (track_signature, push
     undone) is a repeat of the same deterministic run and is skipped
     (c4476594 = 2f462fcc without the push).
Rejected replays newer than the oldest chosen one are listed with the reason.
No hard-coded allow/deny list is used.

EVENTS. Every real event (not 2026manta*/2026sonar* simulator events) with at
least 50 scored matches. The replay per match is the one the site uses
(web.scouting.loader.pick_replay: newest complete full match with window
labels). Per replay, over frames inside summary.processing_ranges:
tracked = slot entries with a field position / (6 x frames), named = those
entries with a team / those with a position; the event value is the mean over
replays (reproduces the blog's 86% / 79% on the Nov 15-16 Curie batch within a
point: 86.5% / 78.5%). A replay is scored when it has match periods (a
broadcast that cut away mid-match, Curie qm76, still counts, as in the blog),
is not an auto-only run, and is not in KNOWN_LOST (no usable footage, README).
``current_pipeline``: the same over chosen replays created on/after ``--since``
(null if fewer than 5). ``wrong_team_audit``: per match the newest existing
audit (data/eval/audit/<match>_<replay8>/, judge answers_jev_multi.jsonl,
min confidence 0.7), pooled as in the README: estimated mis-ID seconds /
labelled seconds (reproduces 1.1%, 4,413 items, 24% coverage on Curie).
Per-event ``runtime``: replays.processing_sec over every chosen replay, plus
the current-pipeline median (replays record no GPU, so ``gpu`` is null).
Top-level ``runtime``: processing_sec of the ground-truth runs, on LOCAL_GPU
(the machine that ran them). ``push_effect``: pooled GT position error of the
current runs with and without the 0.35 m push. ``missed_where``: share of
visible GT time and of misses within 3.5 m of an alliance wall / in the
corners (that and within 2.5 m of a side wall), each match on its own field.

BLIND SPOTS. docs/blog/blindspots.py imported as a module and pointed at
data/showcase_cache/accuracy/ (its own cache and image dir are never touched),
fed the event's chosen replays of the qualification matches (README skips:
qm32, qm37, qm72, qm76). Tiers = share of robot time unseen inside the cells
of each tier (main camera / corner cameras only / no camera), the numbers in
the blog's figure. Published as site/accuracy/blindspots_<event>.png.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCHEMA = "parallax.showcase.accuracy"
VERSION = 1
DB_PATH = REPO / "frc_scorer.db"
REPLAYS_DIR = REPO / "web" / "replays"
AUDIT_ROOT = REPO / "data" / "eval" / "audit"
START_ALL = REPO / "web" / "start_all.sh"
CACHE = REPO / "data" / "showcase_cache" / "accuracy"
BLINDSPOTS_PY = REPO / "docs" / "blog" / "blindspots.py"
BLOG_BLINDSPOT_CACHE = REPO / "docs" / "blog" / "cmp" / "data"      # read only

MATCH_RADIUS_M = 1.0
GRID_S = 0.25
SLOTS = 6
MIN_EVENT_MATCHES = 50
MIN_CURRENT = 5
AUDIT_ANSWERS = "answers_jev_multi.jsonl"
AUDIT_MIN_CONF = 0.7
PARTITION_TOL = 0.002
SIM_PREFIXES = ("2026manta", "2026sonar")
# Knobs that cannot change tracking or labels (side effects only).
IGNORED_KNOBS = frozenset({"gdrive_upload", "gdrive_upload_video"})
PUSH_KNOB = "output_center_push_m"

GT_MATCHES = (
    # match_key, label, year
    ("2026cur_qm8", "Curie Qual 8", 2026),
    ("2026casnd_qm14", "San Diego Qual 14", 2026),
    ("2026hop_qm45", "Hopper Qual 45", 2026),
    ("2025hop_qm2", "Hopper 2025 Qual 2", 2025),
)
# PREVIOUS = the mid-November default-config runs (Nov 16-18 2026) behind the
# page's former numbers, re-scored here with exactly today's method (same
# scorer, 0.35 m push applied afterwards), so then-vs-now is like for like.
# Pinned (data/eval/showcase_accuracy_dec6/gt_scores.json, sets.nov18). The
# blog's printed 86 / 75 / 1.1 came from an older scorer at score shift
# 0.475; they are kept only as previous.blog for reference.
PREVIOUS_RUNS = {"2026cur_qm8": ("9b8bbb8f", "485037fd"),
                 "2026casnd_qm14": ("792a36fa", "a01dbcbb"),
                 "2026hop_qm45": ("4ccfa0f2", "72e43097", "9c9951e0"),
                 "2025hop_qm2": ("00a56284",)}
BLOG_NOV15 = {"tracked": 0.86, "right_team": 0.75, "wrong_team": 0.011}
# GPU of the local machine that ran the December GT jobs and the event batches
# (replays do not record it; the coordinating session ran them on it).
LOCAL_GPU = "RTX 3090"
# missed_where regions (as data/eval/showcase_accuracy_dec6/detail.py)
WALL_M = 3.5        # within this of an alliance wall (x)
CORNER_Y_M = 2.5    # ... and within this of a side wall (y): a corner
FIELD_M = {2026: (16.541, 8.069), 2025: (17.548, 8.052)}
# Matches with no usable footage (docs/blog/README.md "Where the numbers come from").
KNOWN_LOST = {
    "2026cur": {
        "2026cur_qm37": "broadcast from a robot's onboard camera",
        "2026cur_qm32": "the posted video is of another match",
        "2026cur_qm72": "the posted video has no match footage",
    },
}
# Blind-spot maps: qualification matches only, minus these (README).
BLINDSPOT_SKIP = {"2026cur": {"2026cur_qm32", "2026cur_qm37", "2026cur_qm72", "2026cur_qm76"}}
BLINDSPOT_EVENTS = ("2026cur",)
# The blog's figure (Nov 17 2026), for the previous tiers.
BLINDSPOT_PREVIOUS_AS_OF = {"2026cur": "2026-11-17"}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def rnd(v, nd: int = 4):
    return None if v is None else round(float(v), nd)


def day(created_at: Optional[str]) -> Optional[str]:
    return created_at[:10] if created_at else None


# ================================================================ replay selection
_EXPORT = re.compile(r'^\s*export\s+([A-Z0-9_]+)=["\']?\$\{\1:-([^}]*)\}["\']?\s*$')


def parse_start_exports(text: str) -> dict:
    """{ENV: default value} from ``export VAR="${VAR:-value}"`` lines."""
    out = {}
    for line in text.splitlines():
        m = _EXPORT.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def launch_profile(start_sh_text: str = "") -> dict:
    """{knob: value}: code defaults overlaid with web/start_all.sh's env exports."""
    from web import job_config as jc
    prof = {k.name: k.default for k in jc.KNOBS}
    envs = parse_start_exports(start_sh_text)
    for k in jc.KNOBS:
        for var in (k.env, *k.env_aliases):
            if var in envs:
                prof[k.name] = jc._coerce(k, envs[var])
                break
    return prof


def config_diffs(cfg: Optional[dict], profile: dict, defaults: dict,
                 ignored: Iterable[str] = IGNORED_KNOBS) -> dict:
    """Knobs whose effective value (``cfg`` over ``defaults``) differs from
    ``profile``: {knob: (ran, current)}. Keys that are not knobs map to
    (value, "not a knob"). ``ignored`` and the output push are left out."""
    from web.job_config import canonical_knob_name
    cfg = {canonical_knob_name(k): v for k, v in (cfg or {}).items()}
    skip = set(ignored) | {PUSH_KNOB}
    out = {}
    for k, v in cfg.items():
        if k not in defaults:
            out[k] = (v, "not a knob")
    for k, cur in profile.items():
        if k in skip:
            continue
        ran = cfg.get(k, defaults.get(k))
        if not _same(ran, cur):
            out[k] = (ran, cur)
    return out


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def applied_push(summary: dict) -> float:
    rec = summary.get("output_center_push")
    if isinstance(rec, dict):
        try:
            return float(rec.get("m") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def has_match_footage(summary: dict) -> bool:
    """Not an auto-only GT/A-B run, and the match clock found a period (a
    broadcast that cut away mid-match still counts, as in the blog)."""
    if (summary.get("config") or {}).get("auto_period_only"):
        return False
    return any(p.get("label") in ("auto", "teleop") for p in summary.get("periods") or [])


def is_full_match(summary: dict) -> bool:
    if (summary.get("config") or {}).get("auto_period_only"):
        return False
    return any(p.get("label") == "teleop" for p in summary.get("periods") or [])


def classify_replay(summary: dict, created_at: str, profile: dict, defaults: dict,
                    since: str, event_calibrations: Optional[set] = None) -> tuple:
    """(ok, reason, score_shift_m) under the CURRENT PIPELINE RULE (module doc).
    ``event_calibrations``: the match's event's stored main-camera calibration
    version ids; when given, the replay's ``calibration_version`` must be one
    of them (a job run with another event loaded is junk)."""
    if not is_full_match(summary):
        return False, "not a full match (auto only)", 0.0
    if not summary.get("window_labels"):
        return False, "no window labels (legacy identity)", 0.0
    if (created_at or "") < since:
        return False, f"made before {since}", 0.0
    if event_calibrations is not None:
        cv = summary.get("calibration_version")
        if not cv:
            return False, "no calibration version recorded", 0.0
        if cv not in event_calibrations:
            return False, (f"main calibration {cv} is not one of this event's "
                           "(another event was loaded)"), 0.0
    cfg = summary.get("config") or {}
    diffs = config_diffs(cfg, profile, defaults)
    if PUSH_KNOB in cfg and not _same(cfg[PUSH_KNOB], profile.get(PUSH_KNOB)):
        diffs[PUSH_KNOB] = (cfg[PUSH_KNOB], profile.get(PUSH_KNOB))
    if diffs:
        why = ", ".join(f"{k}={ran!r}" + (" (not a knob)" if cur == "not a knob" else f" (now {cur!r})")
                        for k, (ran, cur) in sorted(diffs.items()))
        return False, f"non-default knobs (A/B arm): {why}", 0.0
    shift = round(float(profile.get(PUSH_KNOB) or 0.0) - applied_push(summary), 4)
    if shift < -1e-9:
        return False, f"output push {applied_push(summary)} m is larger than the default", 0.0
    return True, None, max(0.0, shift)


def track_signature(meta: dict) -> str:
    """Hash of a replay's tracks with any output push undone (positions to
    1 cm, slot, team, frame): two runs with the same signature are the same
    run (deterministic code), so only the newest is counted."""
    import hashlib
    from web.field.output_push import unpush_meta
    raw = unpush_meta(meta)
    h = hashlib.sha1()
    for f in raw.get("frames") or []:
        ents = []
        for r in f.get("robots") or []:
            p = r.get("field_pos")
            if not p or len(p) < 2 or p[0] is None or p[1] is None:
                continue               # position-less entries differ between builds
            ents.append((str(r.get("slot")), str(r.get("team_number")),
                         round(float(p[0]), 2), round(float(p[1]), 2)))
        h.update(repr((f.get("frame_num"), sorted(ents))).encode())   # order within a frame varies
    return h.hexdigest()


def select_runs(cands: list, n: int, profile: dict, defaults: dict, since: str,
                event_calibrations: Optional[set] = None, signature=None) -> tuple:
    """``cands``: [{id, created_at, summary}] in any order. -> (chosen, rejected):
    the newest ``n`` that pass (each with ``shift``) and are not a duplicate of
    an already chosen run (``signature(c)``, when given, equal), and the
    rejected ones newer than the oldest chosen, each with ``reason``."""
    chosen, rejected, sigs = [], [], {}
    for c in sorted(cands, key=lambda c: c["created_at"] or "", reverse=True):
        if len(chosen) >= n:
            break
        ok, why, shift = classify_replay(c["summary"], c["created_at"], profile, defaults,
                                         since, event_calibrations)
        if ok and signature is not None:
            sig = signature(c)
            if sig in sigs:
                ok, why = False, f"same tracks as {sigs[sig][:8]} (a repeat of one run)"
            else:
                sigs[sig] = c["id"]
        if ok:
            chosen.append({**c, "shift": shift})
        elif (c["created_at"] or "") >= since:
            rejected.append({**c, "reason": why})
    return chosen, rejected


# ================================================================ GT maths
def gt_run_metrics(res: dict) -> dict:
    """One scored replay -> contract shares (visible keyframes, pooled)."""
    h = res["headline"]
    robots = res.get("robots") or []
    n_proc = sum(r["visible"]["n_processed"] for r in robots)
    n_matched = sum(r["visible"]["n_matched"] for r in robots)
    n_ok = sum(r["visible"]["n_correct"] for r in robots)
    n_wrong = sum(r["visible"]["n_wrong"] for r in robots)
    n_unl = sum(r["visible"]["n_unlabeled"] for r in robots)
    if not n_proc:
        raise ValueError("no processed visible GT samples")
    tracked = n_matched / n_proc
    return {"tracked": tracked, "right_team": n_ok / n_proc, "no_team": n_unl / n_proc,
            "wrong_team": n_wrong / n_proc, "missed": 1.0 - tracked,
            "pos_err_med_m": h["err"]["median"], "pos_err_p90_m": h["err"]["p90"],
            "coverage_robot_mean": h["coverage"], "label_far": h.get("label_on_wrong_robot"),
            "robots": len(robots), "misid_s": (res.get("identity") or {}).get("misid_s")}


def run_samples(res: dict, gt_xy: Optional[dict] = None) -> tuple:
    """From a ``details=True`` score: (position errors of matched visible
    processed samples, [(x, y, missed)] of all visible processed samples whose
    GT keyframe has a position in ``gt_xy`` {team: {frame: [x, y]}})."""
    dists, pts = [], []
    for rob in res.get("robots") or []:
        look = (gt_xy or {}).get(rob["team"]) or {}
        for s in rob.get("samples") or []:
            if s.get("state") != "visible" or not s.get("processed"):
                continue
            if s.get("slot") is not None and s.get("dist") is not None:
                dists.append(float(s["dist"]))
            xy = look.get(s.get("frame"))
            if xy and len(xy) == 2 and None not in xy:
                pts.append((float(xy[0]), float(xy[1]), s.get("slot") is None))
    return dists, pts


def err_stats(dists: list) -> tuple:
    """(median, p90) like the scorer's _stats; (None, None) when empty."""
    if not dists:
        return None, None
    import numpy as np
    a = np.asarray(dists, dtype=float)
    return float(np.median(a)), float(np.percentile(a, 90))


def missed_where(pts: list, length_m: float, width_m: float, wall_m: float = WALL_M,
                 corner_y_m: float = CORNER_Y_M) -> Optional[dict]:
    """Share of visible robot time and of misses within ``wall_m`` of an
    alliance wall, and in the corners (that and within ``corner_y_m`` of a
    side wall). ``pts`` = [(x, y, missed)]."""
    if not pts:
        return None
    n = len(pts)
    miss = [p for p in pts if p[2]]
    wall = lambda p: min(p[0], length_m - p[0]) < wall_m
    corner = lambda p: wall(p) and min(p[1], width_m - p[1]) < corner_y_m
    nm = len(miss)
    return {"near_alliance_walls": {"within_m": wall_m,
                                    "share_of_time": sum(map(wall, pts)) / n,
                                    "share_of_misses": sum(map(wall, miss)) / nm if nm else None},
            "corners": {"within_m": [wall_m, corner_y_m],
                        "share_of_time": sum(map(corner, pts)) / n,
                        "share_of_misses": sum(map(corner, miss)) / nm if nm else None},
            "n_samples": n, "n_missed": nm}


def merge_missed_where(parts: list) -> dict:
    """Pool missed_where() results (each match on its own season's field)."""
    n = sum(p["n_samples"] for p in parts)
    nm = sum(p["n_missed"] for p in parts)
    out = {"n_samples": n, "n_missed": nm}
    for k in ("near_alliance_walls", "corners"):
        t = sum(p[k]["share_of_time"] * p["n_samples"] for p in parts)
        m = sum((p[k]["share_of_misses"] or 0.0) * p["n_missed"] for p in parts)
        out[k] = {"within_m": parts[0][k]["within_m"], "share_of_time": rnd(t / n, 3) if n else None,
                  "share_of_misses": rnd(m / nm, 3) if nm else None}
    return out


SHARE_KEYS = ("tracked", "right_team", "no_team", "wrong_team", "missed")
ERR_KEYS = ("pos_err_med_m", "pos_err_p90_m")


def combine_runs(runs: list, dists: Optional[list] = None) -> dict:
    """Mean over runs of every share and of misid_s, min/max of tracked,
    right_team and wrong_team in ``spread``. Position error: pooled median /
    p90 over ``dists`` (every matched sample of every run) when given, else
    the mean of the runs' own medians / p90s."""
    if not runs:
        raise ValueError("no runs")
    out = {}
    for k in SHARE_KEYS:
        out[k] = sum(r[k] for r in runs) / len(runs)
    ms = [r["misid_s"] for r in runs if r.get("misid_s") is not None]
    out["misid_s"] = sum(ms) / len(ms) if ms else None
    if dists:
        out["pos_err_med_m"], out["pos_err_p90_m"] = err_stats(dists)
    else:
        for k in ERR_KEYS:
            vals = [r[k] for r in runs if r.get(k) is not None]
            out[k] = sum(vals) / len(vals) if vals else None
    out["spread"] = {k: [min(r[k] for r in runs), max(r[k] for r in runs)]
                     for k in ("right_team", "tracked", "wrong_team")}
    return out


def mean_of_matches(rows: list, keys: Iterable[str] = SHARE_KEYS + ERR_KEYS + ("misid_s",)) -> dict:
    """Unweighted mean of each key over the matches that have it."""
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    return out


def partition_errors(row: dict, tol: float = PARTITION_TOL) -> list:
    """Contract: tracked + missed = 1, right + no_team + wrong = tracked."""
    errs = []
    if None in (row.get(k) for k in SHARE_KEYS):
        return errs
    if abs(row["tracked"] + row["missed"] - 1.0) > tol:
        errs.append(f"tracked + missed = {row['tracked'] + row['missed']:.4f}")
    s = row["right_team"] + row["no_team"] + row["wrong_team"]
    if abs(s - row["tracked"]) > tol:
        errs.append(f"right + no_team + wrong = {s:.4f} != tracked {row['tracked']:.4f}")
    return errs


def round_row(row: dict) -> dict:
    out = dict(row)
    for k in SHARE_KEYS:
        if k in out:
            out[k] = rnd(out[k], 4)
    for k in ERR_KEYS:
        if k in out:
            out[k] = rnd(out[k], 3)
    if out.get("misid_s") is not None:
        out["misid_s"] = rnd(out["misid_s"], 2)
    if out.get("spread"):
        out["spread"] = {k: [rnd(a, 4), rnd(b, 4)] for k, (a, b) in out["spread"].items()}
    return out


# ================================================================ event maths
def replay_shares(meta: dict, slots: int = SLOTS) -> Optional[tuple]:
    """(tracked, named) for one replay over frames inside processing_ranges:
    tracked = slot entries with a field position / (slots x frames), named =
    those with a team / those with a position. None without frames."""
    summary = meta.get("summary") or {}
    ranges = [(float(a), float(b)) for a, b in (summary.get("processing_ranges") or [])]
    n = pos = lab = 0
    for f in meta.get("frames") or []:
        fn = f.get("frame_num")
        if fn is None or (ranges and not any(a <= fn <= b for a, b in ranges)):
            continue
        n += 1
        for r in f.get("robots") or []:
            xy = r.get("field_pos")
            if xy and len(xy) >= 2 and xy[0] is not None and xy[1] is not None:
                pos += 1
                if r.get("team_number") not in (None, ""):
                    lab += 1
    if not n:
        return None
    return pos / (slots * n), (lab / pos if pos else 0.0)


def event_shares(per_replay: list) -> Optional[dict]:
    """Mean over replays of (tracked, named)."""
    vals = [v for v in per_replay if v is not None]
    if not vals:
        return None
    return {"tracked": sum(t for t, _ in vals) / len(vals),
            "named": sum(nm for _, nm in vals) / len(vals)}


def pool_audits(ests: list) -> Optional[dict]:
    """Pool per-audit ``misid_estimate`` dicts as the README does: estimated
    mis-ID slot-seconds / labelled slot-seconds (audits with no confident item
    add nothing); judge coverage weighted by labelled seconds."""
    use = [e for e in ests if e and e.get("labelled_s")]
    if not use:
        return None
    lab = sum(e["labelled_s"] for e in use if e.get("misid") is not None)
    mis = sum(e["misid_s"] for e in use if e.get("misid_s") is not None)
    cov_w = sum(e["labelled_s"] for e in use if e.get("coverage") is not None)
    cov = sum(e["coverage"] * e["labelled_s"] for e in use if e.get("coverage") is not None)
    return {"rate": mis / lab if lab else None,
            "n_items": sum(e.get("n_confident") or 0 for e in use),
            "judge_coverage": cov / cov_w if cov_w else None,
            "n_audits": len(use)}


def newest_audit_per_match(audits: list) -> dict:
    """{match_key: audit} keeping the audit of the newest replay of each match."""
    best = {}
    for a in audits:
        cur = best.get(a["match_key"])
        if cur is None or (a["replay_created_at"] or "") > (cur["replay_created_at"] or ""):
            best[a["match_key"]] = a
    return best


# ================================================================ contract check
def validate(doc: dict) -> list:
    errs = []
    if doc.get("schema") != SCHEMA or doc.get("version") != VERSION:
        errs.append("schema/version")
    for k in ("generated_at", "pipeline", "ground_truth", "events", "blind_spots", "notes"):
        if k not in doc:
            errs.append(f"missing {k}")
    gt = doc.get("ground_truth") or {}
    for k in ("n_matches", "n_robots", "n_events", "n_seasons", "runs_per_match",
              "match_radius_m", "grid_s", "mean", "matches", "previous"):
        if k not in gt:
            errs.append(f"ground_truth.{k} missing")
    for row in [gt.get("mean") or {}] + list(gt.get("matches") or []):
        name = row.get("match_key", "mean")
        for k in SHARE_KEYS:
            v = row.get(k)
            if v is not None and not 0.0 <= v <= 1.0:
                errs.append(f"{name}.{k} = {v} out of [0, 1]")
        if row is not gt.get("mean"):
            errs += [f"{name}: {e}" for e in partition_errors(row, 0.0011)]
            for k in ("match_key", "label", "year", "robots", "replays", "replay_dates", "spread"):
                if k not in row:
                    errs.append(f"{name}.{k} missing")
            if len(row.get("replays") or []) != len(row.get("replay_dates") or []):
                errs.append(f"{name}: replays / replay_dates length differ")
    prev = gt.get("previous") or {}
    if not {"as_of", "mean", "matches", "note", "blog"} <= set(prev):
        errs.append("ground_truth.previous incomplete")
    for k, row in (prev.get("matches") or {}).items():
        errs += [f"previous {k}: {e}" for e in partition_errors(row, 0.0011)]
    for k in ("runtime", "push_effect", "missed_where"):
        if k not in doc:
            errs.append(f"missing {k} (null allowed)")
    rt = doc.get("runtime")
    if rt and not {"gpu", "per_match_min", "median_min", "n_runs", "as_of"} <= set(rt):
        errs.append("runtime incomplete")
    for ev in doc.get("events") or []:
        for k in ("event_key", "name", "year", "n_scheduled", "n_processed", "n_scored",
                  "tracked", "named", "replay_dates", "n_current_pipeline", "current_pipeline",
                  "wrong_team_audit", "runtime", "lost"):
            if k not in ev:
                errs.append(f"events[{ev.get('event_key')}].{k} missing")
        for k in ("tracked", "named"):
            v = ev.get(k)
            if v is not None and not 0.0 <= v <= 1.0:
                errs.append(f"events[{ev.get('event_key')}].{k} out of range")
        if ev.get("event_key", "").startswith(SIM_PREFIXES):
            errs.append(f"simulator event {ev['event_key']} published")
    for b in doc.get("blind_spots") or []:
        if not {"event_key", "n_matches", "as_of", "tiers", "image"} <= set(b):
            errs.append(f"blind_spots[{b.get('event_key')}] incomplete")
        if set((b.get("tiers") or {})) != {"main", "corner_only", "none"}:
            errs.append(f"blind_spots[{b.get('event_key')}].tiers keys")
    if not all(isinstance(n, str) for n in doc.get("notes") or []):
        errs.append("notes must be strings")
    return errs


# ================================================================ IO helpers
def db() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def meta_path(row: dict) -> Optional[Path]:
    from scripts.score_ground_truth import _resolve
    p = REPLAYS_DIR / str(row["id"]) / "meta.json"
    if p.exists():
        return p
    return _resolve(row.get("meta_path"))


def read_meta(row: dict) -> Optional[dict]:
    p = meta_path(row)
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def git_commit_before(created_at: str) -> Optional[str]:
    """Newest main commit at or before a replay's (local, naive) created_at:
    the code that replay most likely ran on. Replays record no commit."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--first-parent",
                              "--format=%h", f"--before={created_at}", "main"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ================================================================ ground truth
def gt_positions(match_key: str) -> dict:
    """{team: {gt frame: field_xy}} from the hand GT docs."""
    from web.field.ground_truth import GT_DIR, list_gt
    from web.field.gt_scoring import norm_team
    out = {}
    for d in list_gt(match_key, Path(GT_DIR)):
        if isinstance(d, dict) and d.get("team") and "keyframes" in d:
            out[norm_team(d["team"])] = {int(k["frame"]): k.get("field_xy")
                                        for k in d["keyframes"] if k.get("frame") is not None}
    return out


def event_calibration_ids(event_key: str) -> Optional[set]:
    try:
        from web.field import store
        return {v["version_id"] for v in store.load_versions(event_key, "main", include_rejected=True)}
    except Exception:
        return None


def unpushed_meta_file(replay_id: str) -> Optional[Path]:
    """A pushed replay's meta.json with the push undone, cached under
    data/showcase_cache/accuracy/unpushed/ (for the push_effect block)."""
    from web.field.output_push import unpush_meta
    out = CACHE / "unpushed" / f"{replay_id}.json"
    if out.is_file():
        return out
    meta = read_meta({"id": replay_id, "meta_path": None})
    if meta is None:
        return None
    raw = unpush_meta(meta)
    raw = {**raw, "summary": {k: v for k, v in (raw.get("summary") or {}).items()
                              if k != "output_center_push"}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(raw))
    return out


def score_runs(match_key: str, runs: list, log, notes: list, label: str,
               audit_rows: Optional[list] = None, push_effect: bool = False) -> tuple:
    """Score [{id, created_at, shift}] -> (per-run rows, all dists, all points,
    dists without the push or None)."""
    from scripts.score_ground_truth import replay_row, score_replay
    gt_xy = gt_positions(match_key)
    rows, all_d, all_p, nopush_d = [], [], [], ([] if push_effect else None)
    for c in runs:
        res = score_replay(c["id"], match_radius_m=MATCH_RADIUS_M, eval_step_s=GRID_S,
                           score_shift_m=c["shift"], details=True)
        if "error" in res:
            if audit_rows is not None:
                audit_rows.append((match_key, c["id"][:8], c["created_at"], "ERROR", res["error"]))
            notes.append(f"{label}: replay {c['id'][:8]} could not be scored ({res['error']}).")
            continue
        if res.get("warnings"):
            notes.append(f"{label}: scorer warnings on {c['id'][:8]}: {'; '.join(res['warnings'])}.")
        m = gt_run_metrics(res)
        d, p = run_samples(res, gt_xy)
        all_d += d
        all_p += p
        rows.append({**c, "id": res["replay_id"], "created_at": res["created_at"], "m": m})
        if audit_rows is not None:
            audit_rows.append((match_key, c["id"][:8], res["created_at"], f"CHOSEN shift {c['shift']:g}",
                               f"tracked {m['tracked']:.2%} right {m['right_team']:.2%} "
                               f"wrong {m['wrong_team']:.2%} none {m['no_team']:.2%} misID "
                               f"{m['misid_s']} s err {m['pos_err_med_m']}/{m['pos_err_p90_m']}"))
        if nopush_d is not None:
            if c["shift"]:
                r0 = score_replay(c["id"], match_radius_m=MATCH_RADIUS_M, eval_step_s=GRID_S,
                                  details=True)
            else:
                mp = unpushed_meta_file(res["replay_id"])
                r0 = (score_replay(c["id"], match_radius_m=MATCH_RADIUS_M, eval_step_s=GRID_S,
                                   details=True, meta_path=str(mp)) if mp else {"error": "no meta"})
            if "error" in r0:
                nopush_d = None
            else:
                nopush_d += run_samples(r0)[0]
    return rows, all_d, all_p, nopush_d


def build_ground_truth(runs: int, since: str, log) -> tuple:
    from web import job_config as jc
    profile = launch_profile(START_ALL.read_text() if START_ALL.exists() else "")
    defaults = {k.name: k.default for k in jc.KNOBS}
    con = db()
    notes, rows, audit_rows = [], [], []
    pooled_d, nopush_d, where = [], [], {}
    runtimes = []
    for mk, label, year in GT_MATCHES:
        cands = []
        for r in con.execute("SELECT id, created_at, meta_path, processing_sec FROM replays "
                             "WHERE match_key = ? AND status = 'complete' AND created_at >= ? "
                             "ORDER BY created_at DESC", (mk, since)):
            meta = read_meta(dict(r))
            if meta is None:
                continue
            cands.append({"id": r["id"], "created_at": r["created_at"],
                          "processing_sec": r["processing_sec"],
                          "summary": meta.get("summary") or {}})
            meta = None
        sig = lambda c: track_signature(read_meta({"id": c["id"], "meta_path": None}) or {})
        chosen, rejected = select_runs(cands, runs, profile, defaults, since,
                                       event_calibration_ids(mk.split("_")[0]), sig)
        for c in rejected:
            audit_rows.append((mk, c["id"][:8], c["created_at"], "REJECTED", c["reason"]))
        scored, d, p, d0 = score_runs(mk, chosen, log, notes, label, audit_rows, push_effect=True)
        if not scored:
            notes.append(f"{label}: no replay since {since} matches the current pipeline, "
                         "so it has no current numbers.")
            rows.append({"match_key": mk, "label": label, "year": year, "robots": None,
                         "replays": [], "replay_dates": [], "score_shift_m": [],
                         **{k: None for k in SHARE_KEYS + ERR_KEYS}, "misid_s": None,
                         "spread": None})
            continue
        if len(scored) < runs:
            notes.append(f"{label}: only {len(scored)} distinct replay(s) since {since} match the "
                         f"current pipeline (wanted {runs}).")
        pooled_d += d
        if nopush_d is not None and d0 is not None:
            nopush_d += d0
        else:
            nopush_d = None
        L, W = FIELD_M[year]
        where.setdefault("parts", []).append(missed_where(p, L, W))
        runtimes += [s["processing_sec"] for s in scored if s.get("processing_sec")]
        rows.append({"match_key": mk, "label": label, "year": year,
                     "robots": scored[0]["m"]["robots"],
                     "replays": [s["id"][:8] for s in scored],
                     "replay_dates": [day(s["created_at"]) for s in scored],
                     "score_shift_m": [s["shift"] for s in scored],
                     **combine_runs([s["m"] for s in scored], d)})
    con.close()

    ok_rows = [r for r in rows if r.get("tracked") is not None]
    mean = mean_of_matches(ok_rows)
    mean["pos_err_med_m"], mean["pos_err_p90_m"] = err_stats(pooled_d)
    previous = build_previous(notes, log)
    years = {r["year"] for r in ok_rows}
    gt = {"n_matches": len(ok_rows),
          "n_robots": sum(r["robots"] or 0 for r in ok_rows),
          "n_events": len({r["match_key"].split("_")[0] for r in ok_rows}),
          "n_seasons": len(years), "runs_per_match": runs,
          "match_radius_m": MATCH_RADIUS_M, "grid_s": GRID_S,
          "mean": round_row(mean),
          "matches": [round_row(r) for r in rows],
          "previous": previous}
    created = [s for r in ok_rows for s in r["replay_dates"]]
    as_of = max(created) if created else None
    extras = {}
    if nopush_d and pooled_d:
        m0, p0 = err_stats(nopush_d)
        m1, p1 = err_stats(pooled_d)
        extras["push_effect"] = {"push_m": profile.get(PUSH_KNOB),
                                 "without": {"pos_err_med_m": rnd(m0, 3), "pos_err_p90_m": rnd(p0, 3)},
                                 "with": {"pos_err_med_m": rnd(m1, 3), "pos_err_p90_m": rnd(p1, 3)},
                                 "n_samples": len(pooled_d)}
    parts = [x for x in where.get("parts") or [] if x]
    if parts:
        extras["missed_where"] = merge_missed_where(parts)
    if runtimes:
        mins = sorted(s / 60.0 for s in runtimes)
        extras["runtime"] = {"gpu": LOCAL_GPU,
                             "per_match_min": [int(mins[0] // 1), int(-(-mins[-1] // 1))],
                             "median_min": rnd(median(mins), 1), "n_runs": len(mins),
                             "as_of": as_of,
                             "source": "processing_sec of the ground-truth runs above"}
    return gt, notes, audit_rows, as_of, extras


def build_previous(notes: list, log) -> dict:
    """The mid-November default runs (PREVIOUS_RUNS) re-scored with today's
    method; the blog's printed figures as ``blog``."""
    from scripts.score_ground_truth import replay_row
    rows, pooled = {}, []
    dates = []
    for mk, ids in PREVIOUS_RUNS.items():
        label = next(lbl for k, lbl, _ in GT_MATCHES if k == mk)
        runs = []
        for rid in ids:
            try:
                row = replay_row(rid)
            except LookupError:
                notes.append(f"Previous {mk}: replay {rid} is gone.")
                continue
            meta = read_meta(row)
            if meta is None:
                notes.append(f"Previous {mk}: replay {rid} has no meta.json.")
                continue
            shift = max(0.0, round(0.35 - applied_push(meta.get("summary") or {}), 4))
            runs.append({"id": row["id"], "created_at": row["created_at"], "shift": shift})
        scored, d, _, _ = score_runs(mk, runs, log, notes, f"Previous {label}")
        if not scored:
            continue
        pooled += d
        dates += [day(s["created_at"]) for s in scored]
        c = combine_runs([s["m"] for s in scored], d)
        rows[mk] = round_row({**{k: c[k] for k in SHARE_KEYS + ERR_KEYS + ("misid_s",)},
                              "replays": [s["id"][:8] for s in scored],
                              "replay_dates": [day(s["created_at"]) for s in scored]})
    mean = mean_of_matches(list(rows.values()))
    mean["pos_err_med_m"], mean["pos_err_p90_m"] = err_stats(pooled)
    dates.sort()
    return {"as_of": dates[-1] if dates else None,
            "replay_dates": {"first": dates[0] if dates else None,
                             "last": dates[-1] if dates else None},
            "note": ("The mid-November default-config runs, re-scored with the current scorer and "
                     "the 0.35 m output push, so they compare like for like with today's numbers. "
                     "The blog's published 86% tracked / 75% right team / 1.1% wrong team used an "
                     "older scorer setting (positions shifted 0.475 m)."),
            "mean": round_row(mean), "matches": rows, "blog": dict(BLOG_NOV15)}


# ================================================================ events
def scheduled_matches(con, event_key: str) -> list:
    return [dict(r) for r in con.execute(
        "SELECT m.tba_match_key AS match_key, m.tba_video_key AS video_key "
        "FROM matches m JOIN events e ON e.id = m.event_id WHERE e.event_key = ?",
        (event_key,))]


def event_candidates(con) -> list:
    rows = con.execute("SELECT event_key, COUNT(DISTINCT match_key) n FROM replays "
                       "WHERE status = 'complete' AND match_key IS NOT NULL AND match_key != '' "
                       "GROUP BY event_key HAVING n >= ? ORDER BY n DESC",
                       (MIN_EVENT_MATCHES,)).fetchall()
    return [r["event_key"] for r in rows if r["event_key"] and not r["event_key"].startswith(SIM_PREFIXES)]


def load_audits(event_key: str) -> list:
    """Existing audits of the event with the event-wide judge's answers, each
    with its misid_estimate (scripts/audit_replay.py, the README's pooling)."""
    from scripts.audit_replay import misid_estimate, parse_answer, read_jsonl, sample_weights
    out = []
    for d in sorted(AUDIT_ROOT.glob(f"{event_key}_*")):
        ans_p, aud_p, smp_p = d / AUDIT_ANSWERS, d / "audit.json", d / "samples.jsonl"
        if not (ans_p.exists() and aud_p.exists() and smp_p.exists()):
            continue
        try:
            audit = json.loads(aud_p.read_text())
            samples = read_jsonl(smp_p)
            roster = set(audit["roster"]["red"]) | set(audit["roster"]["blue"])
            judgeable = [s for s in samples if s["views"]]
            w = sample_weights(judgeable, audit["strata"], audit["frame_period_s"])
            answers = {a["sample_id"]: parse_answer(a, roster) for a in read_jsonl(ans_p)}
        except (OSError, ValueError, KeyError):
            continue
        recs = [{**s, "w": w[s["sample_id"]], "pipe": s["pipeline_label"],
                 "ans": answers.get(s["sample_id"])} for s in judgeable]
        est = misid_estimate([r for r in recs if r["pipe"] is not None], AUDIT_MIN_CONF)
        out.append({"dir": d.name, "match_key": audit["match_key"], "replay": audit["replay"],
                    "replay_created_at": audit.get("replay_created_at"),
                    "created": audit.get("created"), "est": est})
    return out


def build_event(con, event_key: str, since: str, log, notes: list) -> tuple:
    from web.scouting import loader
    info = con.execute("SELECT event_name, year FROM events WHERE event_key = ?",
                       (event_key,)).fetchone()
    sched = scheduled_matches(con, event_key)
    cands = loader.candidate_replays(con, event_key)
    con.row_factory = sqlite3.Row
    lost_known = KNOWN_LOST.get(event_key, {})
    chosen, lost, per, per_cur, partial = {}, [], [], [], []
    runtimes, runtimes_cur = [], []
    for mk, rows in sorted(cands.items()):
        row, meta, _legacy = loader.pick_replay(rows)
        if row is None:
            lost.append({"match_key": mk, "why": "no readable replay"})
            continue
        if mk in lost_known:
            lost.append({"match_key": mk, "why": lost_known[mk]})
            continue
        summary = meta.get("summary") or {}
        if not has_match_footage(summary):
            lost.append({"match_key": mk, "why": "no replay with match periods"})
            continue
        if not is_full_match(summary):
            partial.append(mk)
        sh = replay_shares(meta)
        if sh is None:
            lost.append({"match_key": mk, "why": "replay has no processed frames"})
            continue
        chosen[mk] = {"id": row["id"], "created_at": row["created_at"], "shares": sh}
        per.append(sh)
        ps = con.execute("SELECT processing_sec FROM replays WHERE id = ?", (row["id"],)).fetchone()
        sec = float(ps[0]) if ps and ps[0] else None
        if sec:
            runtimes.append(sec)
        if (row["created_at"] or "") >= since:
            per_cur.append(sh)
            if sec:
                runtimes_cur.append(sec)
        meta = None
    if partial:
        notes.append(f"{event_key}: {len(partial)} scored replay(s) cover only part of the match "
                     f"(no teleop period, e.g. the broadcast cut away): "
                     f"{', '.join(m.split('_')[1] for m in partial)}.")
    sched_keys = {s["match_key"] for s in sched}
    for s in sorted(sched, key=lambda s: s["match_key"]):
        if s["match_key"] in cands:
            continue
        why = lost_known.get(s["match_key"]) or (
            "no match video listed" if not s["video_key"] else "no finished replay")
        lost.append({"match_key": s["match_key"], "why": why})
    lost.sort(key=lambda x: x["match_key"])

    allv = event_shares(per)
    cur = event_shares(per_cur) if len(per_cur) >= MIN_CURRENT else None
    if len(per_cur) < MIN_CURRENT:
        notes.append(f"{event_key}: only {len(per_cur)} chosen replays since {since}, "
                     "too few for a current-pipeline number.")
    dates = sorted(c["created_at"] for c in chosen.values())

    # wrong-team audit: pooled existing audits, never re-run
    audits = newest_audit_per_match([a for a in load_audits(event_key)
                                     if a["match_key"] in chosen])
    pooled = pool_audits([a["est"] for a in audits.values()])
    audit = None
    if pooled and pooled["rate"] is not None:
        adates = sorted(day(a["created"]) for a in audits.values() if a.get("created"))
        rdates = sorted(day(a["replay_created_at"]) for a in audits.values() if a.get("replay_created_at"))
        still = sum(1 for mk, a in audits.items() if a["replay"] == chosen[mk]["id"])
        audit = {"rate": rnd(pooled["rate"]), "n_items": pooled["n_items"],
                 "judge_coverage": rnd(pooled["judge_coverage"], 3),
                 "as_of": adates[-1] if adates else None,
                 "audited": {"first": adates[0] if adates else None,
                             "last": adates[-1] if adates else None},
                 "audited_replays": {"first": rdates[0] if rdates else None,
                                     "last": rdates[-1] if rdates else None},
                 "n_replays_audited": len(audits),
                 "n_replays_still_current": still}
        n_cur_aud = sum(1 for mk, a in audits.items() if a["replay"] == chosen[mk]["id"]
                        and (chosen[mk]["created_at"] or "") >= since)
        notes.append(f"{event_key}: the wrong-team audit covers replays made "
                     f"{audit['audited_replays']['first']} to {audit['audited_replays']['last']}; "
                     f"{still} of the {len(audits)} audited replays are still the ones the site "
                     f"uses, and {n_cur_aud} of the {len(per_cur)} current-pipeline replays "
                     "have been audited. Audits are not re-run here (they call a paid judge).")
    runtime = None
    if runtimes:
        runtime = {"median_min": rnd(median(runtimes) / 60.0, 1), "gpu": None,
                   "total_h": rnd(sum(runtimes) / 3600.0, 1), "n_replays": len(runtimes),
                   "current_pipeline_median_min": (rnd(median(runtimes_cur) / 60.0, 1)
                                                   if len(runtimes_cur) >= MIN_CURRENT else None)}
    ev = {"event_key": event_key, "name": info["event_name"] if info else event_key,
          "year": int(info["year"]) if info else int(event_key[:4]),
          "n_scheduled": len(sched) or None,
          "n_processed": len(cands),
          "n_scored": len(chosen),
          "tracked": rnd(allv["tracked"]) if allv else None,
          "named": rnd(allv["named"]) if allv else None,
          "replay_dates": {"first": day(dates[0]) if dates else None,
                           "last": day(dates[-1]) if dates else None},
          "n_current_pipeline": len(per_cur),
          "current_pipeline": ({"tracked": rnd(cur["tracked"]), "named": rnd(cur["named"])}
                               if cur else None),
          "wrong_team_audit": audit,
          "runtime": runtime,
          "lost": lost}
    if not sched_keys:
        notes.append(f"{event_key}: no match schedule in the database, so n_scheduled is unknown.")
    return ev, chosen


# ================================================================ blind spots
def load_blindspots_module():
    spec = importlib.util.spec_from_file_location("blog_blindspots", BLINDSPOTS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DATA_DIR = CACHE          # its aggregate() cache and render() image go here,
    mod.IMG_DIR = CACHE           # never into docs/blog/
    return mod


def tiers_unseen(bs, data: dict, event_key: str) -> dict:
    st = bs.stats(data, bs.tiers(data, bs.EVENTS[event_key])[0])
    return {"main": rnd(st["main"]["unseen"], 3), "corner_only": rnd(st["corner"]["unseen"], 3),
            "none": rnd(st["blind"]["unseen"], 3), "all": rnd(st["all"]["unseen"], 3)}


def build_blind_spots(event_key: str, chosen: dict, log, notes: list) -> tuple:
    """-> (entry or None, image path or None)."""
    bs = load_blindspots_module()
    skip = BLINDSPOT_SKIP.get(event_key, set())
    reps = {mk: c["id"] for mk, c in chosen.items()
            if f"{event_key}_qm" in mk and mk not in skip
            and (REPLAYS_DIR / c["id"] / "draw.jsonl.gz").is_file()}
    missing = sorted(mk for mk, c in chosen.items() if f"{event_key}_qm" in mk and mk not in skip
                     and mk not in reps)
    if missing:
        notes.append(f"{event_key} blind spots: {len(missing)} chosen replays have no draw log "
                     f"and are left out ({', '.join(m.split('_')[1] for m in missing)}).")
    if not reps:
        return None, None
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = bs.cache_path(event_key)
    img = CACHE / f"blindspots_{event_key}.png"
    data = None
    if cache.is_file():
        try:
            old = json.loads(cache.read_text())
            if sorted(old.get("replays") or []) == sorted(reps.values()):
                data = old
        except ValueError:
            data = None
    fresh = data is None
    if fresh:
        log(f"  blind spots {event_key}: reading {len(reps)} draw logs ...")
        bs.EVENTS[event_key]["replays"] = lambda: dict(reps)
        data = bs.aggregate(event_key)
    if fresh or not img.is_file():
        log(f"  blind spots {event_key}: rendering {img.relative_to(REPO)}")
        bs.render(event_key, data)
    tiers = tiers_unseen(bs, data, event_key)
    cdates = sorted(chosen[mk]["created_at"] for mk in data["matches"] if mk in chosen)
    entry = {"event_key": event_key, "n_matches": len(data["matches"]),
             "as_of": day(cdates[-1]) if cdates else None,
             "replay_dates": {"first": day(cdates[0]) if cdates else None,
                              "last": day(cdates[-1]) if cdates else None},
             "tiers": {k: tiers[k] for k in ("main", "corner_only", "none")},
             "unseen_overall": tiers["all"],
             "image": f"accuracy/blindspots_{event_key}.png"}
    prev_p = BLOG_BLINDSPOT_CACHE / f"blindspots_{event_key}.json"
    if prev_p.is_file():
        try:
            prev = json.loads(prev_p.read_text())
            pt = tiers_unseen(bs, prev, event_key)
            entry["previous"] = {"as_of": BLINDSPOT_PREVIOUS_AS_OF.get(event_key),
                                 "n_matches": len(prev.get("matches") or []),
                                 "tiers": {k: pt[k] for k in ("main", "corner_only", "none")},
                                 "unseen_overall": pt["all"]}
        except (OSError, ValueError, KeyError):
            pass
    return entry, img


# ================================================================ printing
def pct(v, nd=1) -> str:
    return "-" if v is None else f"{100 * v:.{nd}f}%"


def print_tables(doc: dict, audit_rows: list) -> None:
    gt = doc["ground_truth"]
    print("\nGROUND TRUTH replay choice (newest first; rejected = newer than the oldest chosen):")
    for mk, rid, ca, what, detail in audit_rows:
        print(f"  {mk:16s} {rid} {ca}  {what:16s} {detail}")
    prev = gt["previous"]
    print(f"\nGROUND TRUTH: current ({doc['pipeline']['as_of']}) vs previous ({prev['as_of']})")
    print(f"  {'match':16s} {'replays (shift m)':34s} {'tracked':>15s} {'right':>15s} "
          f"{'no team':>7s} {'wrong':>13s} {'err med/p90':>11s}")
    for r in gt["matches"] + [dict(gt["mean"], match_key="MEAN")]:
        p = prev["mean"] if r["match_key"] == "MEAN" else prev["matches"].get(r["match_key"], {})
        reps = " ".join(f"{a}({s:g})" for a, s in zip(r.get("replays", []), r.get("score_shift_m", [])))
        print(f"  {r['match_key']:16s} {reps:34s} {pct(r['tracked']):>6s} ({pct(p.get('tracked')):>6s}) "
              f"{pct(r['right_team']):>6s} ({pct(p.get('right_team')):>6s}) {pct(r['no_team']):>7s} "
              f"{pct(r['wrong_team'], 2):>5s} ({pct(p.get('wrong_team'), 2):>5s}) "
              f"{r['pos_err_med_m'] if r['pos_err_med_m'] is not None else '-'}/"
              f"{r['pos_err_p90_m'] if r['pos_err_p90_m'] is not None else '-'}")
    print("  (previous in brackets)")
    print(f"  misID s per match: " + "  ".join(f"{r['match_key']} {r.get('misid_s')} "
          f"({prev['matches'].get(r['match_key'], {}).get('misid_s')})" for r in gt["matches"])
          + f"  MEAN {gt['mean'].get('misid_s')} ({prev['mean'].get('misid_s')})")
    print(f"  previous err med/p90 {prev['mean'].get('pos_err_med_m')}/{prev['mean'].get('pos_err_p90_m')}"
          f"; previous runs " + "; ".join(f"{k}: {' '.join(v['replays'])}" for k, v in prev["matches"].items()))
    print(f"  blog (older scorer): {prev.get('blog')}")
    if doc.get("push_effect"):
        print(f"  push effect: {doc['push_effect']}")
    if doc.get("missed_where"):
        print(f"  missed where: {doc['missed_where']}")
    if doc.get("runtime"):
        print(f"  runtime: {doc['runtime']}")
    print("\nEVENTS: tracked / named, all chosen replays vs current-pipeline subset")
    for ev in doc["events"]:
        cur = ev["current_pipeline"] or {}
        a = ev["wrong_team_audit"]
        aud = (f"audit {pct(a['rate'], 2)} ({a['n_items']} items, coverage {pct(a['judge_coverage'], 0)}, "
               f"{a['n_replays_still_current']}/{a['n_replays_audited']} audited replays still current)"
               if a else "audit -")
        rt = ev["runtime"]
        rts = (f"runtime median {rt['median_min']} min over {rt['n_replays']} "
               f"(current {rt['current_pipeline_median_min']})" if rt else "runtime -")
        print(f"  {ev['event_key']:11s} sched {ev['n_scheduled']} proc {ev['n_processed']} "
              f"scored {ev['n_scored']}  all {pct(ev['tracked'])} / {pct(ev['named'])}  "
              f"current (n={ev['n_current_pipeline']}) {pct(cur.get('tracked'))} / "
              f"{pct(cur.get('named'))}  {aud}  {rts}")
        if ev["lost"]:
            print(f"    lost: {', '.join(x['match_key'].split('_')[1] + ' (' + x['why'] + ')' for x in ev['lost'])}")
    for b in doc["blind_spots"]:
        p = b.get("previous") or {}
        pt = p.get("tiers") or {}
        print(f"\nBLIND SPOTS {b['event_key']} ({b['n_matches']} matches, as of {b['as_of']}; "
              f"previous {p.get('n_matches')} matches, {p.get('as_of')}): unseen share per tier")
        for k in ("main", "corner_only", "none"):
            print(f"  {k:12s} {pct(b['tiers'][k])} (previous {pct(pt.get(k))})")
        print(f"  {'overall':12s} {pct(b.get('unseen_overall'))} (previous {pct(p.get('unseen_overall'))})")
    if doc["notes"]:
        print("\nNOTES:")
        for n in doc["notes"]:
            print(f"  - {n}")


# ================================================================ main
def build(runs: int, since: str, log=print) -> tuple:
    notes = []
    gt, gt_notes, audit_rows, as_of, extras = build_ground_truth(runs, since, log)
    notes += gt_notes
    con = db()
    ids = [r for m in gt["matches"] for r in m["replays"]]
    created = [con.execute("SELECT created_at FROM replays WHERE id LIKE ?", (f"{i}%",)).fetchone()
               for i in ids]
    newest_created = max((c[0] for c in created if c), default=None)
    notes.append("Ground truth: tracked is the share of the time a robot was visible to at least "
                 "one camera that the pipeline had a robot within 1 m of the hand-tracked spot, "
                 "pooled over the match's robots, so right + no team + wrong add up to it exactly. "
                 "Position error is the median / 90th percentile over every matched sample of the "
                 "runs (the match's runs per match, all matches' runs for the mean).")
    notes.append("Ground truth: replays made before the 0.35 m output push existed are scored with "
                 "the same push applied afterwards, so every run is compared as today's pipeline "
                 "would output it.")
    events, blind, images = [], [], []
    for ek in event_candidates(con):
        log(f"event {ek} ...")
        ev, chosen = build_event(con, ek, since, log, notes)
        if ev["n_scored"] < MIN_EVENT_MATCHES:
            continue
        events.append(ev)
        if ek in BLINDSPOT_EVENTS:
            entry, img = build_blind_spots(ek, chosen, log, notes)
            if entry:
                blind.append(entry)
                images.append((f"site/{entry['image']}", img))
    con.close()
    if "2025hop" not in {b["event_key"] for b in blind}:
        notes.append("Blind spots: the 2025 Hopper map is not recomputed; two of its three "
                     "matches have no replay newer than Nov 12 2026, so it would not show the "
                     "current pipeline.")
    notes.append("Runtime is the wall-clock processing time the replays recorded. Replays do "
                 "not record their GPU; the top-level runtime names the local machine's GPU, "
                 "which ran the ground-truth jobs. The older 7 to 9 minutes per match predates "
                 "the 10 fps tracking default, and there is no current RTX 5090 measurement.")
    commit = git_commit_before(newest_created) if newest_created else None
    doc = {"schema": SCHEMA, "version": VERSION, "generated_at": now_iso(),
           "pipeline": {"commit": commit, "as_of": as_of, "since": since},
           "ground_truth": gt, "runtime": extras.get("runtime"),
           "push_effect": extras.get("push_effect"), "missed_where": extras.get("missed_where"),
           "events": events, "blind_spots": blind, "notes": notes}
    return doc, images, audit_rows


def main(argv=None) -> int:
    from scripts.publish_showcase import Writer, load_env
    from showcase import config as sc_config
    from showcase.storage import from_settings

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", choices=("local", "s3"), default=None,
                    help="default: s3 when a bucket is configured, else local")
    ap.add_argument("--dry-run", action="store_true", help="compute and print, write nothing")
    ap.add_argument("--runs", type=int, default=2, help="replays per ground-truth match (default 2)")
    ap.add_argument("--since", default="2026-12-01",
                    help="replays made on/after this date count as the current pipeline")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be at least 1")

    load_env()
    try:
        storage = from_settings(sc_config.load(), args.dest)
    except ImportError:
        print("S3 storage needs boto3: .venv/bin/pip install boto3", file=sys.stderr)
        return 2
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"accuracy -> {storage.describe()}{' (dry run)' if args.dry_run else ''}")
    t0 = time.time()
    doc, images, audit_rows = build(args.runs, args.since)
    errs = validate(doc)
    print_tables(doc, audit_rows)
    if errs:
        print("\naccuracy.json INVALID:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1
    writer = Writer(storage, args.dry_run)
    for key, path in images:
        writer.put_file(key, path, "image/png", "image")
    writer.put_json("site/accuracy.json", doc, "accuracy json")
    print(f"\n{'DRY RUN: nothing written. ' if args.dry_run else ''}summary ({time.time() - t0:.0f} s):")
    for kind, s in sorted(writer.stats.items()):
        print(f"  {kind:14s} {s['written']:3d} written ({s['bytes'] / 1e6:6.2f} MB), "
              f"{s['skipped']:3d} unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
