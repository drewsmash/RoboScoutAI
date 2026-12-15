"""2025 REEF ground truth from TBA breakdowns (web/field/reef_gt.py)."""
import json
from pathlib import Path

from web.field import reef_gt as rg

FIXTURE = Path(__file__).parent / "fixtures" / "tba_2025gal_reef.json"


def _match(key):
    return next(m for m in json.loads(FIXTURE.read_text()) if m["key"] == key)


def test_rows_map_to_levels_and_branch_letters():
    snap = rg.parse_reef({"topRow": {"nodeA": True, "nodeL": True, "nodeB": False},
                          "midRow": {"nodeC": True}, "botRow": {}, "trough": 2})
    assert snap.branches["L4"] == frozenset("AL")
    assert snap.branches["L3"] == frozenset("C")
    assert snap.branches["L2"] == frozenset()
    assert snap.counts() == {"L4": 2, "L3": 1, "L2": 0, "L1": 2}


def test_missing_reef_is_empty():
    assert rg.parse_reef(None).counts() == {"L4": 0, "L3": 0, "L2": 0, "L1": 0}


def test_teleop_coral_is_net_of_auto_and_trough_is_teleop_only():
    # 2025gal_qm1 blue: AUTO 4 L4 (E J K L) + 1 trough; end of match L4 full,
    # L3 8, L2 8, teleopReef.trough 3 -> teleopCoralPoints 102.
    gt = rg.match_gt(_match("2025gal_qm1"))["blue"]
    assert gt.auto.branches["L4"] == frozenset("EJKL")
    assert gt.auto_coral == {"L4": 4, "L3": 0, "L2": 0, "L1": 1}
    assert gt.teleop_coral == {"L4": 8, "L3": 8, "L2": 8, "L1": 3}
    assert gt.coral_points_consistent
    assert gt.net_algae == 3 and gt.processor_algae == 0
    assert gt.leave == (True, True, True)


def test_auto_coral_knocked_off_loses_its_auto_points():
    # 2025gal_qm42 blue: autoReef shows 5 L4 + 1 trough (38 pts by the AUTO
    # snapshot), but L4 branch E was emptied in TELEOP, so per manual §6.5.1
    # the official autoCoralPoints is 31 (4 L4 + 1 trough). Still consistent.
    side = _match("2025gal_qm42")["score_breakdown"]["blue"]
    gt = rg.alliance_gt(side)
    assert gt.knocked_off["L4"] == 1
    assert "E" in gt.auto.branches["L4"] and "E" not in gt.final.branches["L4"]
    assert gt.auto_coral["L4"] == 5          # what was scored in AUTO
    assert side["autoCoralPoints"] == 31
    assert gt.coral_points_consistent
    assert gt.processor_algae == 2


def test_official_points_disagreeing_with_branches_is_inconsistent():
    side = dict(_match("2025gal_qm1")["score_breakdown"]["blue"])
    side["teleopCoralPoints"] += 5            # e.g. a referee adjustment
    assert not rg.alliance_gt(side).coral_points_consistent


def test_unplayed_or_non_2025_match_has_no_gt():
    assert rg.match_gt({"score_breakdown": None}) is None
    assert rg.match_gt({"score_breakdown": {"red": {"hubScore": {}}, "blue": {}}}) is None


def test_to_json_round_trips_sets_as_strings():
    gt = rg.match_gt(_match("2025gal_qm1"))["red"]
    j = rg.to_json(gt)
    json.dumps(j)
    assert j["auto"]["branches"]["L4"] == "DJ"
    assert j["endgame"] == ["DeepCage", "Parked", "Parked"]
