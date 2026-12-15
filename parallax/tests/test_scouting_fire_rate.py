"""Peak fire rate (web/scouting/fire_rate.py) and its place in the shooting & passing metric."""
from __future__ import annotations

from web.scouting import fire_rate, loader
from web.scouting.metrics.shooting_passing import ShootingPassingMetric
from web.scouting.model import MatchData


def _burst(t0: float, n: int, span_s: float = 0.9) -> list[float]:
    return [t0 + span_s * i / max(1, n - 1) for i in range(n)]


def test_top_windows_are_non_overlapping_and_best_first():
    ts = _burst(10.0, 30) + _burst(40.0, 12) + _burst(40.95, 6, 0.5) + [70.0]
    wins = fire_rate.top_windows(ts)
    assert wins[0] == 30
    assert wins[1] >= 12 and sum(wins) == len(ts)          # every ball is in one window only
    assert wins == sorted(wins, reverse=True)
    assert fire_rate.top_windows([]) == []
    assert fire_rate.top_windows(ts, keep=2) == wins[:2]
    # a 2 s steady stream at 20 balls/s is two full windows, not one window counted twice
    steady = [5.0 + i / 20.0 for i in range(40)]
    assert fire_rate.top_windows(steady)[:2] == [20, 20]


def test_sustained_peak_needs_min_hits():
    assert fire_rate.sustained_peak([41, 41, 38, 37, 36, 20]) == 36
    assert fire_rate.sustained_peak([33, 18, 17, 15]) is None       # only four windows
    assert fire_rate.sustained_peak([33, 18, 17, 15], min_hits=1) == 33
    assert fire_rate.sustained_peak([33, 18, 17, 15, 14]) == 14     # one fluke window does not set it


def _events(robot: str, bursts: list[tuple[float, int]], kind: str = "shooting") -> list[dict]:
    return [{"t_launch": t, "robot": robot, "kind": kind, "ambiguous": False}
            for t0, n in bursts for t in _burst(t0, n)]


def test_events_filter_and_loader_keeps_only_the_windows():
    ev = (_events("254", [(10.0, 40), (30.0, 35)])
          + _events("254", [(50.0, 9)], kind="airborne")             # gated-out balls do not count
          + [{"t_launch": 10.2, "robot": "254", "kind": "shooting", "ambiguous": True}]
          + _events("R2", [(12.0, 7)]))
    by = fire_rate.peak_windows_by_robot(ev)
    assert by["254"][:2] == [40, 35] and by["R2"] == [7]
    doc = {"point_attribution": {"robots": {}}, "volleys": [],
           "ball_tracking": {"events": ev, "air_samples": [1], "shots_by_robot": {"254": 75}}}
    out = loader._strip_heavy_ball_events(doc)
    bt = out["ball_tracking"]
    assert "events" not in bt and "air_samples" not in bt
    assert bt["peak_windows_by_robot"]["254"][:2] == [40, 35] and bt["peak_window_s"] == 1.0


def _match(mk: str, n: int, bursts: list[tuple[float, int]]) -> MatchData:
    fa = {
        "point_attribution": {"robots": {"254": {
            "robot": "254", "alliance": "red", "auto_points": 20.0, "teleop_points": 80.0,
            "total_points": 100.0, "shooting_s": 15.0, "passing_s": 0.0, "estimated_fire_rate_bps": 6.7}}},
        "volleys": [],
        "ball_tracking": {"peak_windows_by_robot": fire_rate.peak_windows_by_robot(_events("254", bursts)),
                          "peak_window_s": 1.0},
    }
    return MatchData(event_key="2026tst", match_key=mk, comp_level="qm", match_number=n, set_number=1,
                     year=2026, replay_id=f"r{n}", replay_created_at="2026-04-01T12:00:00Z",
                     legacy_labels=False, alliances={"blue": [1, 2, 3], "red": [254, 5, 6]},
                     hub_auto={"blue": 0, "red": 20}, frame_period_s=0.2, fuel_attribution=fa)


def test_metric_reports_the_rate_hit_five_times_across_matches():
    m1 = _match("2026tst_qm1", 1, [(10.0, 41), (30.0, 38), (50.0, 12)])
    m2 = _match("2026tst_qm2", 2, [(10.0, 39), (30.0, 37), (50.0, 36), (70.0, 10)])
    res = ShootingPassingMetric().compute([m1, m2], {"min_matches": 2, "cell_m": 0.5})
    t = res["teams"]["254"]
    assert t["peak_fire_rate_bps"] == 36.0                 # 41, 39, 38, 37, 36: the fifth best
    assert t["peak_fire_rate_best_bps"] == 41.0
    assert t["fire_rate_bps"] == 6.7                       # the average scored rate is still there
    assert [m["peak_fire_rate_bps"] for m in t["matches"]] == [41.0, 39.0]
    sc = next(s for s in res["event_summary"]["scatter"] if s["team"] == 254)
    assert sc["peak_rate"] == 36.0
    assert res["event_summary"]["peak_min_hits"] == 5 and res["event_summary"]["peak_window_s"] == 1.0
    one = ShootingPassingMetric().compute([m1], {"min_matches": 1, "cell_m": 0.5})
    assert one["teams"]["254"]["peak_fire_rate_bps"] is None      # three windows only: not hit five times
    assert one["teams"]["254"]["peak_fire_rate_best_bps"] == 41.0


# --- one count per ball: a track the tracker picked up again is not a launch ---

G = 600.0     # image gravity, px/s^2


def _ball(robot: str, t0: float, u0: float, v0: float, vu: float, vv: float, n: int) -> dict:
    """A 60 Hz track from (u0, v0) moving (vu, vv) px/s under image gravity."""
    obs = [[round(k * 1000 / 60), round(u0 + vu * k / 60), round(v0 + vv * k / 60 + 0.5 * G * (k / 60) ** 2)]
           for k in range(n)]
    return {"t_launch": t0, "t_end": t0 + (n - 1) / 60, "robot": robot, "kind": "shooting",
            "ambiguous": False, "view": "main", "obs": obs}


def _picked_up_again(robot: str, t0: float, u0: float, v0: float, vu: float, vv: float,
                     n0: int, gap_s: float, n1: int) -> list[dict]:
    """One ball tracked for n0 steps, lost for gap_s, then tracked again for n1."""
    a = _ball(robot, t0, u0, v0, vu, vv, n0)
    tb = a["t_end"] + gap_s
    s = tb - t0
    b = _ball(robot, tb, u0 + vu * s, v0 + vv * s + 0.5 * G * s * s, vu, vv + G * s, n1)
    return [a, b]


def test_a_ball_picked_up_again_mid_air_counts_once():
    ev = _picked_up_again("254", 10.0, 1000, 400, -60, -900, 6, 0.15, 10)
    ev.append(_ball("254", 10.05, 1000, 400, -60, -900, 6))    # in the air with the first: a second ball
    ev.append(_ball("254", 10.25, 1000, 400, -60, -900, 6))    # launched from the robot again: a third
    assert fire_rate.continuations(ev) == {1}
    assert fire_rate.peak_windows_by_robot(ev) == {"254": [3]}
    assert fire_rate.peak_windows_by_robot(ev, dedup=False) == {"254": [4]}


def test_continuation_needs_the_same_robot_and_a_short_gap():
    a, b = _picked_up_again("254", 10.0, 1000, 400, -60, -900, 6, 0.15, 10)
    b["robot"] = "R2"                                           # another robot's ball: left alone
    assert fire_rate.continuations([a, b]) == set()
    a, b = _picked_up_again("254", 10.0, 1000, 400, -60, -900, 6, 0.6, 10)
    assert fire_rate.continuations([a, b]) == set()             # gone too long to call it the same ball
    no_obs = [{k: v for k, v in e.items() if k != "obs"}
              for e in _picked_up_again("254", 10.0, 1000, 400, -60, -900, 6, 0.15, 10)]
    assert fire_rate.peak_windows_by_robot(no_obs) == {"254": [2]}   # no raw detections: counted as is


def test_a_stream_of_fragmented_balls_counts_each_ball_once():
    ev = []
    for k in range(10):                                         # 10 balls in 1 s, each lost once mid-climb
        ev += _picked_up_again("254", 20.0 + 0.1 * k, 1000, 400, -60, -900, 6, 0.1, 12)
    whole = [_ball("254", 20.0 + 0.1 * k, 1000, 400, -60, -900, 30) for k in range(10)]
    assert fire_rate.peak_windows_by_robot(ev) == {"254": [10]}
    assert sum(fire_rate.peak_windows_by_robot(ev, dedup=False)["254"]) == 20   # 19 in the first window
    assert fire_rate.peak_windows_by_robot(whole) == {"254": [10]}   # balls tracked whole: none dropped
