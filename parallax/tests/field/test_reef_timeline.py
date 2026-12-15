"""2025 REEF fill-time solver (web/field/reef_timeline.py) on synthetic series."""
import numpy as np
import pytest

from web.field import reef_timeline as rt

FPS = 10.0


@pytest.fixture
def periods():
    # AUTO 5-20 s, TELEOP 23-160 s (video seconds).
    return rt.Periods(auto_start=5.0, auto_end=20.0, teleop_start=23.0, match_end=160.0, fps=30.0)


def series(t_fill=None, t_remove=None, T=170.0, full=0.7, empty=0.02, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T, 1 / FPS)
    s = np.full_like(t, empty)
    if t_fill is not None:
        s[t >= t_fill] = full
    if t_remove is not None:
        s[t >= t_remove] = empty
    s = s + rng.normal(0, noise, len(t))
    return t, s, np.ones_like(t)


def test_teleop_fill_found_and_confident(periods):
    t, s, w = series(t_fill=74.3)
    sol = rt.solve_slot("blue_FL4", t, s, w, in_auto=False, in_final=True, periods=periods)
    assert sol.case == "teleop"
    assert sol.fill_t == pytest.approx(74.3, abs=0.15)
    assert sol.conf_level == "high"
    assert sol.n_before >= rt.SIDE_MIN and sol.n_after >= rt.SIDE_MIN


def test_auto_fill_respects_auto_window(periods):
    # The reads say "full from 40 s" but TBA says the CORAL was there at the
    # end of AUTO: the change point can't leave [auto start, auto end + 3 s].
    t, s, w = series(t_fill=40.0)
    sol = rt.solve_slot("red_IL4", t, s, w, in_auto=True, in_final=True, periods=periods)
    lo, hi = periods.auto_start, periods.auto_end + rt.AUTO_HOLD_S
    assert lo <= sol.fill_t <= hi
    assert "pinned" in sol.note          # data disagree with TBA's timing
    assert sol.conf_level != "high"


def test_teleop_fill_never_before_auto_end(periods):
    # A real fill in AUTO the scorekeepers put in TELEOP is clamped to AUTO end.
    t, s, w = series(t_fill=12.0)
    sol = rt.solve_slot("red_KL4", t, s, w, in_auto=False, in_final=True, periods=periods)
    assert sol.fill_t >= periods.auto_end
    assert sol.conf_level != "high"


def test_occluded_samples_are_ignored(periods):
    # A robot stands in front from 60 s to 75 s; its white frame reads "full".
    # The CORAL actually goes on at 90 s. With the occluded samples weighted 0
    # the solver must not take the robot for the CORAL.
    t, s, w = series(t_fill=90.0)
    occ = (t >= 60) & (t < 75)
    s[occ] = 0.8
    w_occ = np.where(occ, 0.0, 1.0)
    sol = rt.solve_slot("blue_HL3", t, s, w_occ, in_auto=False, in_final=True, periods=periods)
    assert sol.fill_t == pytest.approx(90.0, abs=0.3)
    # Without the occlusion mask the robot's 15 s of "full" pull the answer
    # away from 90 s (or at least cut the margin).
    sol_raw = rt.solve_slot("blue_HL3", t, s, w, in_auto=False, in_final=True, periods=periods)
    assert sol_raw.margin < sol.margin


def test_knocked_off_two_change_points(periods):
    t, s, w = series(t_fill=9.0, t_remove=101.0)
    sol = rt.solve_slot("blue_GL4", t, s, w, in_auto=True, in_final=False, periods=periods)
    assert sol.case == "knocked_off"
    assert sol.fill_t == pytest.approx(9.0, abs=0.2)
    assert sol.remove_t == pytest.approx(101.0, abs=0.2)
    assert periods.auto_end <= sol.remove_t <= periods.match_end + rt.MATCH_HOLD_S
    assert sol.remove_conf > 0.5


def test_unseen_slot_has_no_time(periods):
    t, s, w = series(t_fill=50.0)
    w = np.zeros_like(w)                     # no camera reads this slot
    sol = rt.solve_slot("blue_AL2", t, s, w, in_auto=False, in_final=True, periods=periods,
                        best_valid=0.0)
    assert sol.fill_t is None
    assert sol.conf_level == "none"
    assert sol.note == "unseen"


def test_barely_seen_slot_is_low_confidence(periods):
    # Only an oblique camera: the step is there but confidence is capped.
    t, s, w = series(t_fill=50.0)
    sol = rt.solve_slot("red_EL3", t, s, 0.2 * w, in_auto=False, in_final=True, periods=periods,
                        best_valid=0.15)
    assert sol.fill_t == pytest.approx(50.0, abs=0.3)
    assert sol.conf_level in ("low", "none")


def test_flat_series_gives_low_confidence(periods):
    # TBA says full at the end, but the reads never change: no confident time.
    t, s, w = series(t_fill=None)
    sol = rt.solve_slot("red_GL2", t, s, w, in_auto=False, in_final=True, periods=periods)
    assert sol.conf_level != "high"


def test_empty_slot_reports_false_full_runs(periods):
    t, s, w = series(t_fill=None)
    s[(t > 100) & (t < 106)] = 0.9           # 6 s of a confident (false) "full"
    sol = rt.solve_slot("blue_CL3", t, s, w, in_auto=False, in_final=False, periods=periods)
    assert sol.case == "empty" and sol.fill_t is None
    assert sol.false_full_run_s == pytest.approx(5.9, abs=0.3)


def test_change_point_margin_against_distant_alternatives():
    t = np.arange(0, 60, 0.1)
    x = np.where(t >= 30, 2.0, -2.0)
    r = rt.change_point(t, x, 10, 50)
    assert r["t"] == pytest.approx(30.0, abs=0.05)
    assert r["margin"] > 10


def test_periods_clock(periods):
    assert periods.clock(periods.auto_start) == "A 0:15"
    # Countdown display: 119.8 s left still shows 2:00; 119.0 shows 1:59.
    assert periods.clock(periods.teleop_start + 15.2) == "T 2:00"
    assert periods.clock(periods.teleop_start + 16.0) == "T 1:59"


def test_attribution_prefers_robot_square_in_front():
    face_c = np.array([4.9, 3.31, 0.31])
    face_n = np.array([0.5, -0.866, 0.0])
    fps = 30.0
    # Robot A squarely in front (0.7 m out along the normal); robot B closer to
    # the face centre's corner but off to the side (60+ degrees off normal).
    a = face_c[:2] + face_n[:2] * 0.7
    side = np.array([face_n[1], -face_n[0]])
    b = face_c[:2] + face_n[:2] * 0.25 + side * 0.7
    rows = []
    for f in range(0, 120, 3):
        rows.append((f, "B1", "blue", "2080", a[0], a[1]))
        rows.append((f, "B2", "blue", "7421", b[0], b[1]))
        rows.append((f, "R1", "red", "51", a[0] + 0.1, a[1]))      # other alliance: ignored
    tracks = rt.RobotTracks(rows, fps=fps)
    res = rt.attribute(2.0, "blue", face_c, face_n, tracks)
    assert res["team"] == "2080"
    assert res["runner_up"] == "7421"
    assert res["conf"] > 0.3


def test_attribution_none_when_nobody_near():
    face_c = np.array([4.9, 3.31, 0.31])
    face_n = np.array([0.5, -0.866, 0.0])
    rows = [(f, "B1", "blue", "2080", 1.0, 7.0) for f in range(0, 120, 3)]
    res = rt.attribute(2.0, "blue", face_c, face_n, rt.RobotTracks(rows, fps=30.0))
    assert res["team"] is None


def test_attribution_ignores_out_of_lineup_labels():
    face_c = np.array([4.9, 3.31, 0.31])
    face_n = np.array([0.5, -0.866, 0.0])
    a = face_c[:2] + face_n[:2] * 0.7
    rows = [(f, "B1", "blue", "9450" if f < 60 else "2080", a[0], a[1]) for f in range(0, 120, 3)]
    res = rt.attribute(2.0, "blue", face_c, face_n, rt.RobotTracks(rows, fps=30.0),
                       lineup=["2080", "7421", "2470"])
    assert res["team"] == "2080"


def test_fast_pairs():
    ev = [{"team": "51", "t": 10.0, "slot": "red_IL4"}, {"team": "51", "t": 11.5, "slot": "red_JL4"},
          {"team": "51", "t": 30.0, "slot": "red_KL4"}, {"team": "5985", "t": 11.0, "slot": "red_GL4"}]
    fp = rt.fast_pairs(ev, 3.0)
    assert len(fp) == 1 and fp[0]["gap_s"] == pytest.approx(1.5)


def test_robot_present_needs_alliance_robot_in_front_at_the_time():
    face_c = np.array([4.9, 3.31, 0.31])
    face_n = np.array([0.5, -0.866, 0.0])
    front = face_c[:2] + face_n[:2] * 0.8
    behind = face_c[:2] - face_n[:2] * 0.8
    rows = [(f, "B1", "blue", "2080", *front) for f in range(150, 180, 3)]        # 5.0-6.0 s
    rows += [(f, "B2", "blue", "7421", *behind) for f in range(0, 300, 3)]       # always behind
    rows += [(f, "R1", "red", "51", *front) for f in range(0, 300, 3)]           # wrong alliance
    tracks = rt.RobotTracks(rows, fps=30.0)
    assert rt.robot_present(5.5, "blue", face_c, face_n, tracks)
    assert rt.robot_present(7.0, "blue", face_c, face_n, tracks)                 # within +-1.5 s
    assert not rt.robot_present(8.0, "blue", face_c, face_n, tracks)
    assert rt.robot_present(8.0, "red", face_c, face_n, tracks)
