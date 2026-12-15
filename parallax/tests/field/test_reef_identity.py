"""Robot identity before CORAL attribution (web/field/reef_identity.py) and
the attribution rules that lean on it (unseen robot, adjacent-pipe double,
soft-step fill times), on synthetic tracks."""
import numpy as np
import pytest

from web.field import reef_attribution as ra
from web.field import reef_identity as ri
from web.field import reef_timeline as rt

from tests.field.test_reef_attribution import blue_reef, path_rows

FPS = 10.0
BLUE = ["2080", "7421", "2470"]
RED = ["10224", "51", "5985"]
LINEUPS = {"blue": BLUE, "red": RED}


def tracks_of(rows):
    """reef_attribution test rows (t s, ...) -> RobotTracks (frames)."""
    return rt.RobotTracks([(round(r[0] * FPS),) + tuple(r[1:]) for r in rows], fps=FPS)


def label(rows, team, t0=-1.0, t1=1e9):
    """Set the team label on rows with t0 <= t < t1 (None = unlabelled)."""
    return [r[:3] + ((team if t0 <= r[0] < t1 else r[3]),) + r[4:] for r in rows]


def parked(tid, team, x, y, t1=10.0, alliance="blue"):
    return path_rows(tid, team, [(0, x, y), (t1, x + 0.01, y)], alliance=alliance)


def resolved(ident, src, t):
    return ident.team_at(src, t)


def test_slot_swap_is_relinked_by_position():
    # B1 follows 2080 along y=2 until 5 s, then the slot jumps 4 m onto 7421;
    # B2 does the reverse. After the swap neither slot carries a label.
    a = path_rows("B1", "2080", [(0, 1.0, 2.0), (5, 3.0, 2.0)])
    a += path_rows("B1", None, [(5, 6.0, 6.0), (10, 6.5, 6.5)])
    b = path_rows("B2", "7421", [(0, 5.5, 5.5), (5, 6.0, 6.0)])
    b += path_rows("B2", None, [(5, 3.0, 2.0), (10, 5.0, 2.0)])
    c = parked("B3", "2470", 7.5, 1.0)
    ident = ri.resolve(tracks_of(a + b + c), LINEUPS)
    assert resolved(ident, "B1", 2.0)[0] == "2080"
    k1, p1 = resolved(ident, "B1", 8.0)
    k2, p2 = resolved(ident, "B2", 8.0)
    assert (k1, k2) == ("7421", "2080")
    assert p1 >= 0.8 and p2 >= 0.8


def test_the_last_unlabelled_robot_is_named_by_elimination():
    a = parked("B1", "2080", 2.0, 2.0)
    b = parked("B2", "7421", 2.0, 6.0)
    c = parked("B3", None, 6.0, 4.0)                    # never labelled
    ident = ri.resolve(tracks_of(a + b + c), LINEUPS)
    k, p = resolved(ident, "B3", 5.0)
    assert k == "2470" and p >= 0.8


def test_other_alliance_label_is_evidence_against():
    # All three blue robots labelled elsewhere; a fourth "blue" track keeps
    # reading a red team: a red robot under a blue slot, not a blue robot.
    rows = parked("B1", "2080", 2.0, 2.0) + parked("B2", "7421", 2.0, 6.0) + parked("B3", "2470", 6.0, 6.0)
    rows += parked("B4", "51", 6.0, 1.0)
    ident = ri.resolve(tracks_of(rows), LINEUPS)
    tk = next(t for t in ident.tracklets if t.src == "B4")
    assert tk.wrong_labels and not tk.votes
    assert ident.map_team(tk.id)[0] == ri.NONE


def test_duplicate_label_goes_to_the_better_supported_tracklet():
    a = parked("B1", "2080", 2.0, 2.0)                  # 10 s of 2080
    b = label(parked("B2", None, 6.0, 6.0), "2080", 0.0, 0.8)   # 0.8 s of 2080, then nothing
    c = parked("B3", "2470", 7.5, 1.0)
    ident = ri.resolve(tracks_of(a + b + c), LINEUPS)
    assert resolved(ident, "B1", 5.0)[0] == "2080" and resolved(ident, "B1", 5.0)[1] >= 0.8
    assert resolved(ident, "B2", 5.0)[0] != "2080"


def test_a_lone_wrong_label_does_not_flip_a_long_track():
    a = label(parked("B1", "2080", 2.0, 2.0), "7421", 4.0, 4.2)
    b = parked("B2", "7421", 2.0, 6.0)
    c = parked("B3", "2470", 6.0, 6.0)
    ident = ri.resolve(tracks_of(a + b + c), LINEUPS)
    for t in (1.0, 4.1, 8.0):
        k, p = resolved(ident, "B1", t)
        assert k == "2080" and p >= 0.8, t


def test_team_tracks_trust_follows_identity_confidence():
    a = parked("B1", "2080", 2.0, 2.0)
    b = parked("B2", "7421", 2.0, 6.0)
    c = parked("B3", "2470", 6.0, 6.0)
    tt, ident = ra.team_tracks(tracks_of(a + b + c), LINEUPS)
    assert ident is not None
    assert tt.get("2080")["trust"].min() > 0.8
    tt0, none = ra.team_tracks(tracks_of(a + b + c), LINEUPS, identity=False)
    assert none is None and tt0.get("7421") is not None


def test_soft_step_fill_is_not_well_timed():
    p = ra.Params()
    assert ra.timed_well({"conf_level": "high", "read_step": 0.7}, p)
    assert ra.timed_well({"conf_level": "high"}, p)
    assert not ra.timed_well({"conf_level": "high", "read_step": 0.18}, p)
    assert not ra.timed_well({"conf_level": "low", "read_step": 0.9}, p)
    assert ra.window_for({"conf_level": "high", "read_step": 0.18}, p) == ra.window_for({"conf_level": "low"}, p)


def _solve(rows, events, lineup=BLUE):
    tt = ra.TeamTracks(rows, {"blue": list(lineup)})
    return ra.solve_alliance(events, list(lineup), tt, blue_reef(), ra.Params())


def test_robot_never_tracked_stays_a_candidate_as_a_guess():
    # 7421 is never tracked; AB is hidden from the camera; the other two are
    # parked far from it the whole time: 7421 is the only robot that could.
    rows = parked("B1", "2080", 8.0, 7.5, t1=16)
    rows += parked("B3", "2470", 8.0, 0.5, t1=16)
    ev = [{"t": 8.0, "face": "AB", "conf_level": "low", "back": True, "slot": "blue_AL4", "level": "L4",
           "branch": "A"}]
    r = _solve(rows, ev)[0]
    assert r["best_guess"] == "7421"
    assert r["status"] == "guess"
    assert r["evidence"]["7421"]["how"] == "unseen"
    assert r["attr_conf"] < ra.Params().attr_min_conf


def test_long_unseen_gap_is_bridged_not_unseen():
    # Seen leaving the upper station at 2 s, next seen low at 14 s; nobody
    # else near AB: the bridge carries it (confident is fine here).
    rows = path_rows("B2", "7421", [(0, 1.0, 7.0), (2, 1.2, 6.8)])
    rows += path_rows("B2", "7421", [(14, 1.2, 1.0), (16, 1.0, 0.8)])
    rows += parked("B1", "2080", 8.0, 7.5, t1=16)
    rows += parked("B3", "2470", 8.0, 0.5, t1=16)
    ev = [{"t": 8.0, "face": "AB", "conf_level": "low", "back": True, "slot": "blue_AL4", "level": "L4",
           "branch": "A"}]
    r = _solve(rows, ev)[0]
    assert r["best_guess"] == "7421" and r["status"] != "unknown"
    assert r["evidence"]["7421"]["how"] == "bridged"


def test_adjacent_pipe_double_is_not_pushed_to_unknown():
    reef = blue_reef()
    p = reef.pose("GH")
    rows = path_rows("B1", "2080", [(0, 8, 2), (4, *p), (7, *p), (10, 8, 2)])
    rows += parked("B2", "7421", 1.5, 7.0)
    rows += parked("B3", "2470", 7.0, 7.0)
    ev = [{"t": 5.2, "face": "GH", "conf_level": "high", "read_step": 0.8, "back": False, "slot": "blue_GL4",
           "level": "L4", "branch": "G"},
          {"t": 5.4, "face": "GH", "conf_level": "high", "read_step": 0.8, "back": False, "slot": "blue_HL4",
           "level": "L4", "branch": "H"}]
    res = _solve(rows, ev)
    assert all(r["best_guess"] == "2080" for r in res)
    assert all(r["status"] != "unknown" for r in res)
    doubles = [r for r in res if r["status"] == "guess"]
    assert doubles and all("double" in (r.get("note") or "") for r in doubles)
    assert all(r["cap"] == "guess" for r in doubles)


def test_double_with_a_soft_second_read_becomes_a_guess():
    # G-L4 read sharply; H-L4's read creeps up (soft step): its window is the
    # wide one, physics leaves it unknown, the double rule names 2080.
    reef = blue_reef()
    p = reef.pose("GH")
    rows = path_rows("B1", "2080", [(0, 8, 2), (4, *p), (7, *p), (10, 8, 2)])
    rows += parked("B2", "7421", 1.5, 7.0)
    rows += parked("B3", "2470", 7.0, 7.0)
    ev = [{"t": 5.2, "face": "GH", "conf_level": "high", "read_step": 0.8, "back": False, "slot": "blue_GL4",
           "level": "L4", "branch": "G"},
          {"t": 6.4, "face": "GH", "conf_level": "high", "read_step": 0.15, "back": False, "slot": "blue_HL4",
           "level": "L4", "branch": "H"}]
    res = _solve(rows, ev)
    assert res[0]["best_guess"] == "2080" and res[0]["status"] == "confident"
    assert res[1]["best_guess"] == "2080" and res[1]["status"] != "unknown"


def test_unseen_robot_needs_time_for_a_station_between_placements():
    # Not tracked at all between two GH placements: 3 s is too short for a
    # CORAL-station round trip (only a floor pickup), 9 s is not.
    reef = blue_reef()
    tt = ra.TeamTracks(parked("B1", "2080", 8.0, 7.5), {"blue": BLUE})
    p = ra.Params()
    ei = {"t": 10.0, "face": "GH", "conf_level": "low"}
    short, why = ra.pair_penalty("7421", ei, 10.0, dict(ei, t=13.0), 13.0, tt, reef, p)
    long_, _ = ra.pair_penalty("7421", ei, 10.0, dict(ei, t=19.0), 19.0, tt, reef, p)
    assert short == pytest.approx(-p.reload_penalty) and "too short" in why
    assert long_ == pytest.approx(-p.reload_unseen_penalty)
