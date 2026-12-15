"""Label fill: the final naming pass over a finished replay's per-frame labels.

Runs after every other labelling step (identity resolve, window labels) and
names robot rows the pipeline left unnamed, from the labels the same track
already carries. Existing labels are never changed; a filled row gets the
team unconfirmed (``confirmed`` False, HUD "1234?").

A *run* is one slot's consecutive presence: the rows of one slot key (the slot
label, "B1#2" for a second B1 row in the same frame) in time order, split
where the slot is gone for more than GAP_S, or steps more than TELEPORT_MIN_M
faster than TELEPORT_M_S (the tracker jumped to another robot). Rows without
a field position belong to no run.

Modes (the label_fill knob):

  bracketed  an unnamed stretch of a run is named only when the labels just
             before AND just after it in the same run are the same team.
  persist    forward over the match, an unnamed row takes its run's top team
             so far, only when that team holds >= TOP_SHARE of the run's
             labels so far (no fallback to a second team); then the same pass
             backward with fresh counts (the forward fills now count), so a
             run's unnamed start is named too.
  off        nothing.

Both keep one team per alliance per frame: a team shown on one row is never
given to another row of the same alliance in that frame.

Offline (Dec 11, 26 replays: 4 hand-GT real matches x 2 run sets + 9 sim
matches; data/sonar/manta_vision_compare_dec11/naming_fill): bracketed adds
+0.6 to +1.3 pts of correctly named GT time for ~+0.03 pts wrong; persist
+3 to +7 pts right for +0.4 to +1.5 pts wrong (filled labels ~85% precise).
A third rule, handing a team to a nearby unnamed robot after its row lost
it, was tested and rejected. Numbers per check set: web/job_config.py.

Everything here is pure (no I/O). Callers: web/app.py
(InferenceJob._apply_label_fill) and scripts/label_fill_replay.py.
"""
from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict
from typing import Optional

from web.field.track_evidence import slot_label_to_id
from web.field.window_labels import restamp_events

GAP_S = 1.0                       # a run ends when its slot is gone longer than this
TELEPORT_MIN_M = 1.0              # ... or steps further than this
TELEPORT_M_S = 8.0                #     and faster than this
TOP_SHARE = 0.8                   # persist: the run's top team needs this share of its labels
MODES = ("off", "bracketed", "persist")
SOURCE = {"bracketed": "label_fill_bracketed", "persist": "label_fill_persist"}
_UNNAMED = frozenset({"", "none", "unknown", "?", "ambiguous"})


def team_or_none(team) -> Optional[str]:
    """A row's team as a string, or None when it names nobody (None, "",
    "None", "unknown", "?", "AMBIGUOUS"; case and spaces ignored)."""
    if team is None:
        return None
    s = str(team).strip()
    return None if s.lower() in _UNNAMED else s


def build_runs(frames: list) -> dict:
    """(frame index, robot index) -> run id, run ids numbered in order of
    each run's first row. ``frames``: replay frames ({t, robots: [{slot,
    field_pos, ...}]}) in order; a frame without ``t`` belongs to no run."""
    run_of: dict = {}
    last: dict = {}                               # slot key -> (t, xy, run id)
    n_runs = 0
    for fi, f in enumerate(frames):
        if f.get("t") is None:
            continue
        t = float(f["t"])
        seen: Counter = Counter()
        for ri, r in enumerate(f.get("robots") or []):
            pos = r.get("field_pos")
            if not pos or pos[0] is None:
                continue
            base = str(r.get("slot") or "?")
            seen[base] += 1
            key = base if seen[base] == 1 else f"{base}#{seen[base]}"
            prev = last.get(key)
            new = prev is None or t - prev[0] > GAP_S
            if not new:
                d = math.dist(pos[:2], prev[1])
                new = d > TELEPORT_MIN_M and d / max(t - prev[0], 1e-6) > TELEPORT_M_S
            if new:
                rid = n_runs
                n_runs += 1
            else:
                rid = prev[2]
            run_of[(fi, ri)] = rid
            last[key] = (t, tuple(pos[:2]), rid)
    return run_of


def _fill(row: dict, team: str) -> None:
    row["team_number"] = team
    row["confirmed"] = False


def fill_bracketed(frames: list, run_of: dict) -> tuple:
    """Bracketed mode, in place. Returns (fills, stats): fills are
    (frame index, robot index, team) in the order written."""
    seq: dict = defaultdict(list)                 # run id -> [(fi, ri)] in time order
    for (fi, ri), rid in sorted(run_of.items()):
        seq[rid].append((fi, ri))
    shown: dict = defaultdict(set)                # (fi, alliance) -> teams on screen
    for fi, f in enumerate(frames):
        for r in f.get("robots") or []:
            team = team_or_none(r.get("team_number"))
            if team:
                shown[(fi, r.get("alliance"))].add(team)
    fills: list = []
    stretches = blocked = 0
    for rid in sorted(seq):                       # = order of each run's first row
        pts = seq[rid]
        labs = [team_or_none(frames[fi]["robots"][ri].get("team_number")) for fi, ri in pts]
        i = 0
        while i < len(pts):
            if labs[i] is not None:
                i += 1
                continue
            j = i
            while j < len(pts) and labs[j] is None:
                j += 1
            before = labs[i - 1] if i > 0 else None
            after = labs[j] if j < len(pts) else None
            if before and before == after:
                stretches += 1
                for fi, ri in pts[i:j]:
                    row = frames[fi]["robots"][ri]
                    on_screen = shown[(fi, row.get("alliance"))]
                    if before in on_screen:
                        blocked += 1
                        continue
                    _fill(row, before)
                    on_screen.add(before)
                    fills.append((fi, ri, before))
            i = j
    return fills, {"stretches": stretches, "blocked_by_alliance": blocked}


def _persist_pass(frames: list, order, run_of: dict, top_share: float) -> list:
    """One time-ordered persistence pass, in place. Each row's label counts
    for its run when its frame comes up (fills made in this pass do not);
    an unnamed row then takes its run's top team if that team holds >=
    ``top_share`` of the run's count, strongest run first, one team per
    alliance per frame."""
    votes: dict = defaultdict(dict)               # run id -> {team: count}, insertion-ordered
    fills: list = []
    for fi in order:
        robots = frames[fi].get("robots") or []
        idx = [ri for ri in range(len(robots)) if (fi, ri) in run_of]
        orig = {ri: team_or_none(robots[ri].get("team_number")) for ri in idx}
        for ri in idx:
            if orig[ri]:
                rv = votes[run_of[(fi, ri)]]
                rv[orig[ri]] = rv.get(orig[ri], 0) + 1
        name = dict(orig)
        by_alliance: dict = defaultdict(list)
        for ri in idx:
            by_alliance[robots[ri].get("alliance")].append(ri)
        for ris in by_alliance.values():
            used = {name[ri] for ri in ris if name[ri]}
            cand = []
            for ri in ris:
                if name[ri]:
                    continue
                rv = votes.get(run_of[(fi, ri)])
                if rv:
                    team, v = max(rv.items(), key=lambda kv: kv[1])
                    if v >= top_share * sum(rv.values()):
                        cand.append((v, ri, team))
            for _v, ri, team in sorted(cand, reverse=True):
                if name[ri] or team in used:
                    continue
                name[ri] = team
                used.add(team)
        for ri in idx:
            if name[ri] != orig[ri]:
                _fill(robots[ri], name[ri])
                fills.append((fi, ri, name[ri]))
    return fills


def fill_persist(frames: list, run_of: dict, top_share: float = TOP_SHARE) -> tuple:
    """Persist mode, in place: a forward pass, then a backward one with fresh
    counts whose input includes the forward fills. Returns (fills, stats);
    fills are (frame index, robot index, team), forward ones first."""
    order = list(range(len(frames)))
    fwd = _persist_pass(frames, order, run_of, top_share)
    bwd = _persist_pass(frames, order[::-1], run_of, top_share)
    return fwd + bwd, {"filled_forward": len(fwd), "filled_backward": len(bwd)}


def apply_label_fill(frames: list, mode: str) -> tuple:
    """Run ``mode`` over ``frames`` in place. Returns (fills, stats): fills
    are (frame index, slot label, team) for every row named; stats carry
    mode, runs, unnamed_robot_frames (rows in runs unnamed before the pass),
    filled_robot_frames, filled_frames and the mode's own counters."""
    if mode not in MODES:
        raise ValueError(f"label_fill mode {mode!r} is not one of {MODES}")
    if mode == "off":
        return [], {"mode": "off"}
    run_of = build_runs(frames)
    unnamed = sum(1 for fi, ri in run_of
                  if team_or_none(frames[fi]["robots"][ri].get("team_number")) is None)
    if mode == "bracketed":
        raw, extra = fill_bracketed(frames, run_of)
    else:
        raw, extra = fill_persist(frames, run_of)
    fills = [(fi, frames[fi]["robots"][ri].get("slot"), team) for fi, ri, team in raw]
    stats = {"mode": mode, "runs": len(set(run_of.values())),
             "unnamed_robot_frames": unnamed, "filled_robot_frames": len(fills),
             "filled_frames": len({fi for fi, _s, _t in fills}), **extra}
    return fills, stats


def restamp_filled_events(frames: list, events: list, fills: list) -> int:
    """Re-stamp the events that sit on a filled row (same processed-frame
    index and slot) with window_labels.restamp_events; every other event is
    left alone. Returns the number of events whose team changed."""
    keys = {(fi, slot) for fi, slot, _team in fills}
    return restamp_events(frames, [ev for ev in events or []
                                   if (ev.get("frame_num"), ev.get("slot")) in keys])


def _part(row: dict, start: int, end: int, team: Optional[str], source: str) -> dict:
    if team is None:
        return {**row, "start_frame": start, "end_frame": end}
    return {**row, "start_frame": start, "end_frame": end, "team_number": team,
            "confirmed": False, "score": None, "source": source}


def patch_segments(segments_by_slot: dict, frames: list, fills: list, source: str) -> dict:
    """The identity segment rows (slot id -> time-ordered contiguous rows
    {start_frame, end_frame, team_number, confirmed, score[, source]} in
    source frame numbers, as window_segments / the identity resolvers make
    them) with the fills written in. Returns a new dict; the input is not
    changed.

    Only unnamed rows change: one holding filled frames of its slot is cut
    at the replay's frame grid into contiguous sub-rows, a filled stretch
    getting its team (confirmed False, score None, ``source``) and the rest
    keeping team None and the row's own source. Other keys are copied from
    the row cut. Frames where the slot is absent stay unnamed. Named rows
    are never changed, nor is a frame whose fills disagree (two rows of one
    slot filled with different teams) or one outside every row.

    Readers map a frame before a slot's first row to that row, so when
    persist names the start of the first row those frames (the slot not yet
    on the field) read the fill too; every lookup from the first row's start
    to the last row's end is exact (checked on the 26 naming_fill replays'
    stored rows: bracketed cannot fill a run's leading edge)."""
    marks: dict = defaultdict(dict)               # slot id -> {frame_num: team}
    clash = set()
    for fi, slot, team in fills:
        sid = slot_label_to_id(slot)
        num = frames[fi].get("frame_num")
        if sid is None or num is None:
            continue
        num = int(num)
        if marks[sid].get(num, team) != team:
            clash.add((sid, num))
        marks[sid][num] = team
    for sid, num in clash:
        marks[sid].pop(num, None)
    grid = sorted({int(f["frame_num"]) for f in frames if f.get("frame_num") is not None})
    out: dict = {}
    for sid, rows in segments_by_slot.items():
        filled = marks.get(sid)
        if not filled:
            out[sid] = list(rows)
            continue
        new_rows: list = []
        for row in rows:
            start, end = int(row["start_frame"]), int(row["end_frame"])
            inside = {n: t for n, t in filled.items() if start <= n <= end}
            if team_or_none(row.get("team_number")) is not None or not inside:
                new_rows.append(row)
                continue
            pts = sorted({start, end,
                          *grid[bisect.bisect_left(grid, start):bisect.bisect_right(grid, end)]})
            first, cur = pts[0], inside.get(pts[0])
            for prev, p in zip(pts, pts[1:]):
                team = inside.get(p)
                if team != cur:
                    new_rows.append(_part(row, first, prev, cur, source))
                    first, cur = p, team
            new_rows.append(_part(row, first, pts[-1], cur, source))
        out[sid] = new_rows
    return out
