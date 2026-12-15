"""scripts/archetype_vs_manta.py: pit-truth parsing, voting and confusion counts (synthetic docs only)."""
from __future__ import annotations

import json

import pytest

from scripts import archetype_vs_manta as avm


def _doc(*entries):
    """entries: (archetype, navigation list or None)."""
    return {"year": 2026, "team_number": 1,
            "entries": [{"location": "X", "data": {"responses": {
                **({"Robot Archetype": a} if a is not None else {}),
                **({"Obstacle Navigation": n} if n is not None else {})}}} for a, n in entries]}


@pytest.mark.parametrize("text,cls", [
    ("Turret", "turret"), ("Double Turret", "turret"), ("Single-Shooter", "single"),
    ("Double-Shooter", "drum"), ("Triple-Shooter", "drum"), ("Quad-Shooter", "drum"), ("Drum", "drum"),
    ("full width", "drum"), ("4 wide", "drum"), ("Wide shooter", "drum"),
    ("Shotgun shooter, can shoot 3 balls at a time", "drum"), ("turreted drum", "drum"),
    ("Dumper", None), ("Defence", None), ("Fan feeding", None), ("Sotm movable shooter", None),
    ("", None), (None, None)])
def test_archetype_class(text, cls):
    assert avm.archetype_class(text) == cls


def test_shooter_truth_vote_and_conflict():
    t = avm.shooter_truth(_doc(("Quad-Shooter", None), ("Double-Shooter", None), ("Turret", None)))
    assert t["class"] == "drum" and t["conflict"] is True and len(t["answers"]) == 3
    t = avm.shooter_truth(_doc(("Turret", None), ("Double Turret", None), ("Dumper", None)))
    assert (t["class"], t["conflict"]) == ("turret", False)
    t = avm.shooter_truth(_doc(("Drum", None), ("Turret", None)))          # tie
    assert (t["class"], t["conflict"]) == (None, True)
    assert avm.shooter_truth(_doc(("Defence", None)))["class"] is None
    assert avm.shooter_truth({})["class"] is None


def test_height_truth():
    tr, bu = "Cross Trench", "Cross Bump"
    assert avm.height_truth(_doc((None, [bu]), (None, [bu])))["class"] == "bump"
    assert avm.height_truth(_doc((None, [tr, bu]), (None, [bu])))["class"] == "trench"    # half
    assert avm.height_truth(_doc((None, [tr]), (None, [bu]), (None, [bu])))["class"] is None
    h = avm.height_truth(_doc((None, None), (None, [])))
    assert h["class"] is None and h["answered"] == 0
    assert avm.height_truth(_doc((None, [tr]), (None, None)))["class"] == "trench"       # unanswered ignored


def test_shooter_confusion_and_calls():
    rows = [{"team": 1, "pit": "drum", "conflict": False, "guess": "drum", "rel": 1.5},
            {"team": 2, "pit": "drum", "conflict": True, "guess": "turret", "rel": 0.6},
            {"team": 3, "pit": "turret", "conflict": False, "guess": "turret", "rel": 0.5},
            {"team": 4, "pit": "single", "conflict": False, "guess": "turret", "rel": 0.7},
            {"team": 5, "pit": "single", "conflict": False, "guess": "drum", "rel": 1.3},
            {"team": 6, "pit": "turret", "conflict": False, "guess": "unknown", "rel": 1.0},
            {"team": 7, "pit": "drum", "conflict": False, "guess": None, "rel": None}]
    s = avm.shooter_confusion(rows)
    assert s["confusion"]["drum"] == {"drum": 1, "turret": 1, "unknown": 1}
    assert s["confusion"]["single"] == {"drum": 1, "turret": 1, "unknown": 0}
    assert (s["calls"], s["right"]) == (5, 3)
    assert (s["calls_no_conflict"], s["right_no_conflict"]) == (4, 3)
    assert [w["team"] for w in s["wrong"]] == [2, 5]


def test_height_confusion_and_auc():
    rows = [{"team": 1, "pit": "trench", "ours": "trench"}, {"team": 2, "pit": "trench", "ours": "bump"},
            {"team": 3, "pit": "bump", "ours": "unknown"}, {"team": 4, "pit": "bump", "ours": "bump"}]
    h = avm.height_confusion(rows)
    assert h["confusion"] == {"trench": {"trench": 1, "bump": 1, "unknown": 0},
                              "bump": {"trench": 0, "bump": 1, "unknown": 1}}
    assert (h["decided"], h["agree"]) == (3, 2) and [d["team"] for d in h["disagree"]] == [2]
    assert avm.auc([2, 3], [1, 1]) == 1.0 and avm.auc([1], [1]) == 0.5
    assert avm.auc([1, None], []) is None


def test_check_event_from_a_given_result(tmp_path, monkeypatch):
    from web.scouting.metrics import archetype
    monkeypatch.setattr(archetype, "KNOWN_SHOOTERS_PATH", tmp_path / "labels.json")
    (tmp_path / "labels.json").write_text(json.dumps({"2026": {"drum": [11], "turret": [12]}}))
    cache = tmp_path / "cache"
    cache.mkdir()
    for team, doc in {11: _doc(("Turret", ["Cross Bump"])), 12: _doc(("Turret", ["Cross Trench"]))}.items():
        (cache / f"pit_2026_{team}.json").write_text(json.dumps(doc))

    def team(h, g, rel, conf="confident", lean=None):
        return {"height": {"class": h, "image": {"height_in": 22.0}},
                "shooter": {"type": "x", "computed_type": g, "side_by_side_rel": rel, "confidence": conf,
                            "lean": lean or g}}
    result = {"teams": {"11": team("bump", "turret", 0.6), "12": team("bump", "drum", 1.4),
                        "13": team("trench", "drum", 1.3), "14": team("trench", None, 0.9, "verify", "turret")}}
    (cache / "pit_2026_14.json").write_text(json.dumps(_doc(("Single-Shooter", ["Cross Trench"]))))
    r = avm.check_event("2026tst", 2026, cache, result)
    assert r["with_pit"] == 3 and r["missing"] == [13]
    assert r["confident_calls"] == 3 and r["verify_teams"] == 1
    assert r["verify_lean"]["verify_with_pit"] == 1 and r["verify_lean"]["lean_right"] == 1
    assert r["fetch_cmd"] == "scripts/manta_client.py 2026tst --pit --teams 13"
    assert (r["shooter"]["calls"], r["shooter"]["right"]) == (2, 1)
    assert [d["team"] for d in r["height"]["disagree"]] == [12]
    assert [d["team"] for d in r["label_vs_pit"]] == [11]
    assert "2026tst" in avm.report(r)


def test_lean_check():
    rows = [{"team": 1, "pit": "drum", "confidence": "verify", "lean": "drum"},
            {"team": 2, "pit": "single", "confidence": "verify", "lean": "turret"},
            {"team": 3, "pit": "turret", "confidence": "verify", "lean": "drum"},
            {"team": 4, "pit": "turret", "confidence": "verify", "lean": None},
            {"team": 5, "pit": "drum", "confidence": "confident", "lean": "turret"},
            {"team": 6, "pit": "drum", "confidence": "scout", "lean": "turret"}]
    v = avm.lean_check(rows)
    assert (v["verify_with_pit"], v["with_lean"], v["lean_right"]) == (4, 3, 2)
    assert [w["team"] for w in v["lean_wrong"]] == [3]
