#!/usr/bin/env python
"""Apply the pass gate (web/field/pass_gate.py) to SAVED floor-fuel docs.

The 60 Hz airborne tracker used to call every ball whose robot stood outside
its own alliance zone a pass; the pass gate (knob airborne_pass_gate) now also
requires the ball to fly from that robot into its own zone. This script
re-gates docs written before the gate, without re-running video:

  * ``ball_tracking.events``: every "passing" ball is gated (one seen heading into a HUB is never a pass); a
    ball that fails becomes kind "airborne" (neither pass nor shot). Each gated
    event gets ``pass_gate`` (verdict) and ``pass_gate_was`` ("passing", the
    pre-gate kind, so a re-run gates the same balls again: idempotent);
  * pass totals are moved by the per-robot change: ``ball_tracking.
    passes_by_robot``, ``point_attribution.robots[*].passes_counted_60hz`` and
    the ball counts / fire rates of "passing" volleys; ``ball_tracking.pass_gate``
    gets the verdict counts. Shots, hub-bound balls and shooting volleys are
    untouched;
  * ``ball_tracking.corner_events`` are left as they are: corner balls are
    attribution evidence only (never counted), and the live tracker does not
    gate them either.

Docs: the replay sidecar ``<replay dir>/floor_fuel.json.gz`` and, with
``--event``, also ``data/fuel_attribution/<event>/matches/<match>.json``
(scripts/fuel_attribution_batch.py; its event summary is rebuilt after a write).

DRY-RUN BY DEFAULT: prints per-match / per-team pass counts before -> after and
a verdict histogram. ``--write`` saves, keeping the original next to each doc
as ``<name>.pre_pass_gate.bak`` (an existing .bak is never overwritten).

    .venv/bin/python scripts/regate_passes.py --replay 64bffd4f
    .venv/bin/python scripts/regate_passes.py --event 2026cur [--write]
    .venv/bin/python scripts/regate_passes.py --doc path/floor_fuel.json.gz --replay 64bffd4f
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from web import hud_render  # noqa: E402
from web.field.pass_gate import BallisticCam, PassGateConfig, evaluate_pass, event_obs  # noqa: E402

FUEL_ATTR_DIR = REPO / "data" / "fuel_attribution"


# ------------------------------------------------------------------ inputs

def replay_row(con, prefix: str) -> dict:
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT id, meta_path, event_key, match_key FROM replays WHERE id LIKE ?",
                       (prefix + "%",)).fetchall()
    if not rows:
        raise SystemExit(f"no replay {prefix!r}")
    if len(rows) > 1:
        raise SystemExit(f"replay prefix {prefix!r} is ambiguous: {[r['id'][:12] for r in rows]}")
    return dict(rows[0])


def meta_path_of(row: dict):
    from web.scouting.loader import _meta_path
    return _meta_path(row)


def main_calibration(row: dict, warnings: list):
    """The main calibration the replay ran with (as scripts/reattribute_shots.py)."""
    mp = meta_path_of(row)
    if mp is None:
        warnings.append("meta.json not found")
        return None
    st = (json.loads(mp.read_text()).get("summary") or {}).get("hud_static") or {}
    return hud_render._main_calibration(row["event_key"] or st.get("event_key"), st.get("camera"),
                                        st.get("calibration_version"), row["match_key"], warnings)


def alliance_zone_x(event_key: str, field_length: float) -> float:
    from web.scouting import field_rules
    from web.scouting.loader import event_season_year
    try:
        rules = field_rules.auto_rules(event_season_year(event_key))
    except Exception:
        rules = None
    return rules.alliance_zone_x if rules else field_length / 3.0


def field_length_of(doc: dict) -> float:
    dims = doc.get("field_m") or doc.get("field_dims_m")
    if dims:
        return float(dims[0])
    from web.field.field_model import FieldModel
    return float(FieldModel.load(doc.get("season") or "2026-rebuilt-welded").length_m)


def load_doc(p: Path) -> dict:
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def save_doc(p: Path, doc: dict) -> Path:
    bak = p.with_name(p.name + ".pre_pass_gate.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    tmp = p.with_name(p.name + ".tmp")
    if p.suffix == ".gz":     # web/field/floor_fuel.save_floor_fuel format
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, separators=(",", ":")))
    else:                     # scripts/fuel_attribution_batch.py format
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(p)
    return bak


# ------------------------------------------------------------------ re-gate

def _passes(events, kinds) -> Counter:
    c: Counter = Counter()
    for ev, k in zip(events, kinds):
        if k == "passing" and ev.get("robot") is not None:
            c[str(ev["robot"])] += int(ev.get("mult") or 1)
    return c


def _volley_passes(v: dict, events, kinds) -> tuple:
    """(balls, clean balls) of a passing volley, as score_attribution.enrich_volleys_with_balls."""
    rk = str(v.get("robot") or "")
    t0 = float(v.get("t_start") or 0.0)
    t1 = float(v.get("t_end") or t0)
    balls = clean = 0
    for ev, k in zip(events, kinds):
        if k != "passing" or str(ev.get("robot") or "") != rk:
            continue
        if not (t0 - 0.35 <= float(ev.get("t_launch") or 0.0) <= t1 + 0.35):
            continue
        m = int(ev.get("mult") or 1)
        balls += m
        clean += 0 if ev.get("ambiguous") else m
    return balls, clean


def regate_doc(doc: dict, cal, field_length: float, az: float, cfg: PassGateConfig) -> dict:
    """Re-gate ``doc`` in place; returns a report."""
    bt = doc.get("ball_tracking") or {}
    events = bt.get("events") or []
    rep: dict = {"events": len(events), "reasons": Counter(), "issues": [], "volleys_changed": 0,
                 "no_obs": 0}
    if not events:
        rep["issues"].append("no ball_tracking.events")
        rep.update(before=Counter(), after=Counter(), hub_passes=0)
        return rep
    cam = BallisticCam(cal)
    kinds0 = [ev.get("kind") for ev in events]
    for ev in events:
        orig = ev.get("pass_gate_was") or ("passing" if ev.get("pass_gate") is not None else ev.get("kind"))
        if orig != "passing":
            continue
        # hub_bound is an image test a lob into the zone trips too (it flies past
        # the HUB in the image): the gate decides, as in the live tracker. A
        # verified pass loses the flag ("hub_bound_was" keeps it for a re-gate).
        hub = bool(ev.get("hub_bound_was", ev.get("hub_bound")))
        ts, uv = event_obs(ev)
        if ts is None and hub:
            ev["kind"], ev["pass_gate"], ev["pass_gate_was"] = "airborne", "hub_bound", "passing"
            rep["reasons"]["hub_bound"] += 1
            continue
        if ts is None:
            # written before events kept their raw 60 Hz detections: can't be
            # gated offline (re-run the floor-fuel pass), left as it is
            rep["no_obs"] += 1
            continue
        v = evaluate_pass(ts, uv, ev.get("robot_pos"), ev.get("alliance"), cal, field_length, az, cfg,
                          cam=cam)
        ev["kind"] = "passing" if v.ok else "airborne"
        ev["pass_gate"] = v.reason
        ev["pass_gate_was"] = "passing"
        if hub:
            ev["hub_bound_was"] = True
            ev["hub_bound"] = not v.ok
        rep["reasons"][v.reason] += 1
    if rep["no_obs"]:
        rep["issues"].append(f"{rep['no_obs']} passing balls have no raw 'obs' (doc predates them): "
                             "not gated, still counted as passes; re-run the floor-fuel pass")
    kinds1 = [ev.get("kind") for ev in events]
    before, after = _passes(events, kinds0), _passes(events, kinds1)
    rep.update(before=before, after=after,
               hub_passes=sum(int(e.get("mult") or 1) for e in events
                              if e.get("kind") == "passing" and e.get("hub_bound")))

    # ball_tracking.passes_by_robot (moved by the change, so a stored total that
    # was keyed differently keeps its offset; the check below reports that)
    pbr = bt.get("passes_by_robot")
    if isinstance(pbr, dict):
        if {k: v for k, v in pbr.items() if v} != {k: v for k, v in before.items() if v}:
            rep["issues"].append(f"stored passes_by_robot {pbr} != events {dict(before)}")
        new = dict(pbr)
        for rk in set(before) | set(after):
            n = int(new.get(rk, 0)) + after[rk] - before[rk]
            if n > 0:
                new[rk] = n
            else:
                new.pop(rk, None)
        bt["passes_by_robot"] = new
    bt["pass_gate"] = {"checked": sum(rep["reasons"].values()), "passed": rep["reasons"].get("pass", 0),
                       "reasons": dict(rep["reasons"].most_common()), "source": "scripts/regate_passes.py"}

    # point_attribution.robots[*].passes_counted_60hz
    robots = ((doc.get("point_attribution") or {}).get("robots")) or {}
    for rk in set(before) | set(after):
        d = after[rk] - before[rk]
        if not d:
            continue
        r = robots.get(rk)
        if isinstance(r, dict) and "passes_counted_60hz" in r:
            r["passes_counted_60hz"] = max(0, int(r["passes_counted_60hz"]) + d)
        elif robots:
            rep["issues"].append(f"point_attribution has no robot {rk!r}: its {d:+d} passes not applied")

    # passing volleys: ball counts + fire rate
    nv = 0
    for v in doc.get("volleys") or ():
        if v.get("action") != "passing" or "balls_counted" not in v:
            continue
        b0, c0 = _volley_passes(v, events, kinds0)
        b1, c1 = _volley_passes(v, events, kinds1)
        if (b0, c0) == (b1, c1):
            continue
        nv += 1
        balls = max(0, int(v["balls_counted"]) + b1 - b0)
        v["balls_counted"] = balls
        if "clean_balls_counted" in v:
            v["clean_balls_counted"] = max(0, int(v["clean_balls_counted"]) + c1 - c0)
        t0 = float(v.get("t_start") or 0.0)
        dur = max(0.1, float(v.get("duration_s") or (float(v.get("t_end") or t0) - t0)))
        v["fire_rate_bps"] = round(balls / dur, 2) if balls > 0 else 0.0
    rep["volleys_changed"] = nv
    return rep


# ------------------------------------------------------------------ driver

def targets(con, a) -> list:
    """[(label, doc path, replay row)]."""
    out = []
    if a.doc:
        row = replay_row(con, a.replay)
        out.append((row["match_key"] or row["id"][:8], Path(a.doc), row))
        return out
    if a.replay:
        row = replay_row(con, a.replay)
        mp = meta_path_of(row)
        p = mp.parent / "floor_fuel.json.gz" if mp else None
        if p is None or not p.is_file():
            raise SystemExit(f"no floor_fuel.json.gz next to {mp}")
        out.append((row["match_key"] or row["id"][:8], p, row))
        return out
    from web.scouting import loader
    from scripts.fuel_attribution_batch import _match_sort_key
    cands = loader.candidate_replays(con, a.event)
    con.row_factory = sqlite3.Row
    for mk in sorted(cands, key=_match_sort_key):
        row, _meta, _legacy = loader.pick_replay(cands[mk])
        if row:
            mp = loader._meta_path(row)
            p = mp.parent / "floor_fuel.json.gz" if mp else None
            if p is not None and p.is_file():
                out.append((mk, p, dict(row, event_key=a.event)))
        fa = FUEL_ATTR_DIR / a.event / "matches" / f"{mk}.json"
        if a.fuel_attr and fa.is_file():
            try:
                rid = json.loads(fa.read_text()).get("replay_id")
                frow = replay_row(con, rid) if rid else None
            except SystemExit:
                frow = None
            if frow:
                out.append((mk + " [fuel_attr]", fa, frow))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--replay", help="replay id prefix (its floor_fuel.json.gz; with --doc: whose calibration)")
    g.add_argument("--event", help="every scouting-picked replay of an event, + its fuel_attribution docs")
    ap.add_argument("--doc", type=Path, help="gate this doc (needs --replay for the calibration)")
    ap.add_argument("--no-fuel-attr", dest="fuel_attr", action="store_false",
                    help="with --event: skip data/fuel_attribution/<event>/matches docs")
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--write", action="store_true", help="save (default: dry run)")
    a = ap.parse_args(argv)
    if a.doc and not a.replay:
        ap.error("--doc needs --replay (for the calibration)")

    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    cfg = PassGateConfig()
    tot_b, tot_a, tot_r = Counter(), Counter(), Counter()
    fa_written = False
    rows_out = []
    for label, p, row in targets(con, a):
        warn: list = []
        cal = main_calibration(row, warn)
        if cal is None or getattr(cal, "mode", "") == "homography" or cal.rvec is None:
            print(f"{label:24s} SKIP: no pose calibration {warn}")
            continue
        doc = load_doc(p)
        L = field_length_of(doc)
        az = alliance_zone_x(row["event_key"] or "", L)
        rep = regate_doc(doc, cal, L, az, cfg)
        b, af = rep["before"], rep["after"]
        nb, na = sum(b.values()), sum(af.values())
        rows_out.append((label, b, af))
        tot_b.update({f"{k}": v for k, v in b.items()})
        tot_a.update({f"{k}": v for k, v in af.items()})
        tot_r.update(rep["reasons"])
        print(f"{label:24s} passes {nb:4d} -> {na:4d}  (gated {sum(rep['reasons'].values())}, "
              f"hub-bound 'passing' not gated: {rep['hub_passes']}; passing volleys changed "
              f"{rep['volleys_changed']}"
              + (f"; NOT GATED, no raw obs: {rep['no_obs']}" if rep["no_obs"] else "")
              + f")  {dict(rep['reasons'].most_common())}"
              + (f"  [{'; '.join(warn)}]" if warn else ""))
        for rk in sorted(set(b) | set(af), key=lambda k: -b[k]):
            print(f"    {rk:>6s}  {b[rk]:4d} -> {af[rk]:4d}")
        for msg in rep["issues"]:
            print(f"    ! {msg}")
        if a.write:
            bak = save_doc(p, doc)
            fa_written |= "[fuel_attr]" in label
            print(f"    wrote {p} (original: {bak})")
    if len(rows_out) > 1:
        print(f"\nALL {len(rows_out)} docs: passes {sum(tot_b.values())} -> {sum(tot_a.values())}  "
              f"{dict(tot_r.most_common())}")
        print("per team (summed over the docs above):")
        for rk in sorted(set(tot_b) | set(tot_a), key=lambda k: -tot_b[k]):
            print(f"    {rk:>6s}  {tot_b[rk]:5d} -> {tot_a[rk]:5d}")
    if a.write and fa_written and a.event:
        from scripts.fuel_attribution_batch import build_event_summary
        out_dir = FUEL_ATTR_DIR / a.event
        summ_p = out_dir / f"{a.event}_fuel_attribution_summary.json"
        if summ_p.is_file():
            bak = summ_p.with_name(summ_p.name + ".pre_pass_gate.bak")
            if not bak.exists():
                shutil.copy2(summ_p, bak)
        build_event_summary(a.event, out_dir / "matches", summ_p)
        print(f"rebuilt {summ_p}")
    if not a.write:
        print("\n(dry run: nothing written; --write to save)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
