#!/usr/bin/env python3
"""Convert a Manta Sim 2025 truth dump into our REEF terms.

The dump (made locally from team 3128's headless legacy engine) has, per score
or miss: time, robot, target (L1-L4 / processor / net), and the sim's branch
index ``(level - 2) * 12 + face * 2 + pipe``. Sim face ``f`` points at
``f * 60 deg`` (+180 deg for red) from the REEF centre, and pipe 1 is the one
counter-clockwise along the face. This maps each index to the FMS branch letter
by geometry (nearest slot in web/field/reef_geometry.py) and rebuilds
TBA-style ``autoReef`` / ``teleopReef`` snapshots, so web/field/reef_gt.py reads
sim and real matches the same way.

  .venv/bin/python scripts/manta_sim_2025_truth.py data/sonar/legacy2025/out/seed1.json [--out events.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.field import reef_geometry as rgeo  # noqa: E402
from web.field import reef_gt as rg  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

SIM_APOTHEM_M = 0.8317
SIM_TIP_BACK_M = 0.06
BLUE_REEF = (4.4893, 4.0259)
LEVEL_ROW = {"L4": "topRow", "L3": "midRow", "L2": "botRow"}


def sim_branch_xy(side: str, index: int, field) -> tuple:
    level = 2 + index // 12
    face, pipe = (index % 12) // 2, index % 2
    cx, cy = BLUE_REEF
    if side == "red":                       # 2025 is rotationally symmetric
        cx, cy = field.length_m - cx, field.width_m - cy
    a = face * math.pi / 3 + (math.pi if side == "red" else 0.0)
    n = np.array([math.cos(a), math.sin(a)])
    t = np.array([-math.sin(a), math.cos(a)])
    xy = np.array([cx, cy]) + n * (SIM_APOTHEM_M - SIM_TIP_BACK_M) \
        + t * (rgeo.PIPE_HALF_SPACING_M if pipe == 1 else -rgeo.PIPE_HALF_SPACING_M)
    return f"L{level}", xy


def branch_letter_map(field) -> dict:
    """(side, sim index) -> FMS letter, by nearest slot of the same level."""
    slots = rgeo.coral_slots(field)
    out = {}
    for side in ("red", "blue"):
        for idx in range(36):
            level, xy = sim_branch_xy(side, idx, field)
            cands = [s for s in slots if s.alliance == side and s.level == level]
            best = min(cands, key=lambda s: float(np.linalg.norm(s.tip[:2] - xy)))
            out[(side, idx)] = best.branch
    return out


def snapshot(bits: str, side: str, letters: dict, trough: int) -> dict:
    reef = {row: {f"node{b}": False for b in rgeo.BRANCH_LETTERS} for row in LEVEL_ROW.values()}
    for idx, ch in enumerate(bits):
        if ch == "1":
            reef[LEVEL_ROW[f"L{2 + idx // 12}"]][f"node{letters[(side, idx)]}"] = True
    reef["trough"] = trough
    return reef


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out")
    args = ap.parse_args()
    d = json.loads(Path(args.dump).read_text())
    field = FieldModel.load("2025-reefscape-welded")
    letters = branch_letter_map(field)
    # Sanity: every sim index maps to a distinct letter per side and level.
    for side in ("red", "blue"):
        for lv in range(3):
            got = {letters[(side, lv * 12 + k)] for k in range(12)}
            assert len(got) == 12, (side, lv, got)

    events = []
    for e in d["events"]:
        b = e.get("branch")
        ev = {k: e[k] for k in ("t", "period", "robot", "side", "kind", "target", "missed")}
        ev["team"] = d["lineup"][e["robot"]].get("team")
        if b:
            ev["reef"] = b["side"]
            ev["branch"] = letters[(b["side"], b["index"])]
            ev["level"] = f"L{2 + b['index'] // 12}"
        events.append(ev)

    # TBA-style snapshots: end of AUTO (last AUTO frame) and end of match.
    frames = d["frames"]
    auto_f = [f for f in frames if f["period"] == "AUTO"][-1]
    end_f = frames[-1]
    l1 = Counter((e["side"], e["period"]) for e in events
                 if e["target"] == "L1" and not e["missed"])
    for side in ("red", "blue"):
        side_bd = {
            "autoReef": snapshot(auto_f["branches"][side], side, letters, l1[(side, "AUTO")]),
            "teleopReef": snapshot(end_f["branches"][side], side, letters, l1[(side, "TELEOP")]),
            "netAlgaeCount": sum(1 for e in events if e["side"] == side and e["target"] == "net" and not e["missed"]),
            "wallAlgaeCount": sum(1 for e in events if e["side"] == side and e["target"] == "processor" and not e["missed"]),
        }
        gt = rg.alliance_gt(side_bd)
        scored = [e for e in events if e["side"] == side and not e["missed"]]
        print(f"{side}: AUTO {gt.auto_coral}  TELEOP {gt.teleop_coral}  net {gt.net_algae}  processor {gt.processor_algae}  "
              f"({len(scored)} scores, {sum(e['missed'] for e in events if e['side'] == side)} misses)")
    by_robot = Counter((e["robot"], e.get("level") or e["target"]) for e in events if not e["missed"])
    for i, rb in enumerate(d["lineup"]):
        row = ", ".join(f"{k[1]}x{n}" for k, n in sorted(by_robot.items()) if k[0] == i)
        print(f"  robot {i} {rb['side']:<4} {row}")
    if args.out:
        Path(args.out).write_text(json.dumps({"seed": d["seed"], "events": events}, indent=1))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
