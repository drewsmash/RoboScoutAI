"""2025 REEFSCAPE ground truth from TBA / FMS score breakdowns.

Each alliance's breakdown carries two REEF snapshots:

* ``autoReef``   - the REEF at the end of AUTO.
* ``teleopReef`` - the REEF at the end of the MATCH. The branch booleans are
  cumulative (auto coral still on a branch is still ``true``), but
  ``teleopReef.trough`` counts only the L1 coral scored in TELEOP.

Branches are lettered A-L (12 per level). ``topRow`` is L4, ``midRow`` L3 and
``botRow`` L2; one coral fits on a branch at each level. L1 (the trough) is
unbounded, so it is a count, not a set of branches.

Manual §6.5.1: a CORAL scored in AUTO and removed from its BRANCH in TELEOP
loses its AUTO points (they come back if a CORAL is re-scored there). So the
official ``autoCoralPoints`` counts only AUTO branches still full at the end of
the match, and ``knocked_off`` lists the AUTO branches that were emptied.

``coral_points_consistent`` says whether the branch booleans reproduce both
official coral point totals under these rules. A scorer should leave out the
alliances where they don't; the misses look like head-referee adjustments.

Branch letters (manual Figure 5-8, WPILib frame, viewed from above): A-L run
COUNTER-CLOCKWISE in pairs, one pair per REEF face, starting on the face nearest
the alliance's own wall with A as the drivers' left pipe. Red is blue rotated
180 degrees: blue A/B face -x (A at +y), red A/B face +x (A at -y).

The GT is per ALLIANCE, not per robot. Per-robot coral and algae numbers come
from match scouting (3128's 2025 rows), which this module does not read.

Pure: no I/O, no TBA calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

BRANCHES = "ABCDEFGHIJKL"
ROW_LEVEL = {"topRow": "L4", "midRow": "L3", "botRow": "L2"}
BRANCH_LEVELS = ("L4", "L3", "L2")
LEVELS = ("L4", "L3", "L2", "L1")

AUTO_POINTS = {"L1": 3, "L2": 4, "L3": 6, "L4": 7}
TELEOP_POINTS = {"L1": 2, "L2": 3, "L3": 4, "L4": 5}
NET_POINTS = 4
PROCESSOR_POINTS = 6


@dataclass(frozen=True)
class ReefSnapshot:
    """Branches holding coral per level, plus the trough count."""
    branches: Mapping[str, frozenset] = field(default_factory=dict)
    trough: int = 0

    def count(self, level: str) -> int:
        if level == "L1":
            return self.trough
        return len(self.branches.get(level, ()))

    def counts(self) -> dict:
        return {lv: self.count(lv) for lv in LEVELS}


def parse_reef(reef: Optional[Mapping]) -> ReefSnapshot:
    """``autoReef`` / ``teleopReef`` dict -> ReefSnapshot (missing = empty)."""
    reef = reef or {}
    branches = {}
    for row, level in ROW_LEVEL.items():
        nodes = reef.get(row) or {}
        branches[level] = frozenset(
            k[len("node"):] for k, v in nodes.items()
            if v and k.startswith("node") and k[len("node"):] in BRANCHES)
    return ReefSnapshot(branches=branches, trough=int(reef.get("trough") or 0))


@dataclass(frozen=True)
class AllianceReefGT:
    auto: ReefSnapshot            # REEF at the end of AUTO
    final: ReefSnapshot           # REEF at the end of the match (trough = TELEOP L1 only)
    auto_coral: dict              # level -> coral scored in AUTO
    teleop_coral: dict            # level -> coral scored in TELEOP (net of AUTO)
    knocked_off: dict             # level -> AUTO branches empty at the end
    net_algae: int
    processor_algae: int
    leave: tuple                  # per driver station 1..3: bool
    endgame: tuple                # per driver station 1..3: "None"/"Parked"/"ShallowCage"/"DeepCage"
    coral_points_consistent: bool


def alliance_gt(side: Mapping) -> AllianceReefGT:
    """One alliance's ``score_breakdown`` dict -> AllianceReefGT."""
    auto = parse_reef(side.get("autoReef"))
    final = parse_reef(side.get("teleopReef"))
    auto_coral = auto.counts()
    teleop_coral = {lv: len(final.branches[lv] - auto.branches[lv])
                    for lv in BRANCH_LEVELS}
    teleop_coral["L1"] = final.trough
    knocked = {lv: len(auto.branches[lv] - final.branches[lv])
               for lv in BRANCH_LEVELS}

    # Official AUTO points only keep AUTO branches still full at the end (§6.5.1).
    auto_pts = (sum(AUTO_POINTS[lv] * len(auto.branches[lv] & final.branches[lv])
                    for lv in BRANCH_LEVELS)
                + AUTO_POINTS["L1"] * auto.trough)
    tele_pts = sum(TELEOP_POINTS[lv] * n for lv, n in teleop_coral.items())
    consistent = (
        side.get("autoCoralPoints") in (None, auto_pts)
        and side.get("teleopCoralPoints") in (None, tele_pts))

    return AllianceReefGT(
        auto=auto, final=final, auto_coral=auto_coral,
        teleop_coral=teleop_coral, knocked_off=knocked,
        net_algae=int(side.get("netAlgaeCount") or 0),
        processor_algae=int(side.get("wallAlgaeCount") or 0),
        leave=tuple(side.get(f"autoLineRobot{i}") == "Yes" for i in (1, 2, 3)),
        endgame=tuple(side.get(f"endGameRobot{i}") or "None" for i in (1, 2, 3)),
        coral_points_consistent=consistent,
    )


def match_gt(match: Mapping) -> Optional[dict]:
    """TBA match dict -> {"red": AllianceReefGT, "blue": AllianceReefGT}, or None
    when the match has no 2025 breakdown (not played, or not a 2025 match)."""
    sb = match.get("score_breakdown") or {}
    if not all("autoReef" in (sb.get(a) or {}) for a in ("red", "blue")):
        return None
    return {a: alliance_gt(sb[a]) for a in ("red", "blue")}


def to_json(gt: AllianceReefGT) -> dict:
    """JSON-safe form (sets -> sorted strings) for caching next to a video."""
    snap = lambda s: {"branches": {lv: "".join(sorted(b)) for lv, b in s.branches.items()},
                      "trough": s.trough}
    return {
        "auto": snap(gt.auto), "final": snap(gt.final),
        "auto_coral": gt.auto_coral, "teleop_coral": gt.teleop_coral,
        "knocked_off": gt.knocked_off,
        "net_algae": gt.net_algae, "processor_algae": gt.processor_algae,
        "leave": list(gt.leave), "endgame": list(gt.endgame),
        "coral_points_consistent": gt.coral_points_consistent,
    }
