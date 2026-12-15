"""Pass gate (web/field/pass_gate.py) on synthetic 60 Hz ball tracks."""
from __future__ import annotations

import numpy as np

from tests.test_fuel_launch import _make_side_cal
from web.field.airborne_ball_tracker import (
    AirborneBallTracker,
    AirborneTrackerConfig,
    CountedBallEvent,
)
from web.field.floor_fuel import ViewSpec
from web.field.pass_gate import PassGateConfig, ballistic_traj, evaluate_pass, robust_parabola

L, W, ZONE = 16.54, 8.07, 4.03
G = 9.81


def _track(cal, p0, v, t0=0.05, t1=0.85, hz=60.0, g=G):
    """(times, uv) of a ball at p0 + v t - g t^2/2 z, seen from t0 to t1 while in frame."""
    ts = np.arange(t0, t1 + 1e-9, 1.0 / hz)
    P = ballistic_traj(np.asarray(p0, float), np.asarray(v, float), ts, g)
    uv, ok = cal.project_checked(P, margin_px=0.0)
    ok &= P[:, 2] > 0.05
    return ts[ok], uv[ok]


def _pass_velocity(speed, elev_deg, toward_x):
    e = np.radians(elev_deg)
    return np.array([toward_x * speed * np.cos(e), 0.0, speed * np.sin(e)])


def test_true_pass_from_neutral_zone_into_own_zone_is_kept():
    cal = _make_side_cal(L, W)
    robot = (7.0, 4.0)        # blue robot in the neutral zone, passing toward its own wall
    ts, uv = _track(cal, (*robot, 0.6), _pass_velocity(8.0, 45.0, -1.0))
    assert len(ts) >= 30
    v = evaluate_pass(ts, uv, robot, "blue", cal, L, ZONE)
    assert v.ok and v.reason == "pass", v
    m = v.metrics
    assert 0.6 <= m["g_ratio"] <= 1.6
    assert abs(m["speed_mps"] - 8.0) < 1.0 and m["up_mps"] > 4.0
    assert m["land_ax_m"] <= ZONE + 1.0 and m["launch_ax_m"] > ZONE
    assert m["inlier_frac"] == 1.0


def test_true_pass_survives_outliers_and_noise():
    """Red mirror of the pass, 2 px noise and 15 % of the detections on another ball."""
    cal = _make_side_cal(L, W)
    rng = np.random.default_rng(7)
    robot = (L - 7.0, 4.0)
    ts, uv = _track(cal, (*robot, 0.6), _pass_velocity(8.0, 45.0, +1.0))
    uv = uv + rng.normal(0.0, 2.0, uv.shape)
    k = rng.choice(len(ts), int(round(0.15 * len(ts))), replace=False)
    uv[k] += rng.choice([-1.0, 1.0], (len(k), 2)) * rng.uniform(30.0, 80.0, (len(k), 2))
    v = evaluate_pass(ts, uv, robot, "red", cal, L, ZONE)
    assert v.ok and v.reason == "pass", v
    assert 0.7 <= v.metrics["inlier_frac"] < 1.0


def test_ball_rolling_on_the_carpet_is_not_flying():
    cal = _make_side_cal(L, W)
    robot = (7.0, 4.0)
    ts, uv = _track(cal, (6.8, 4.0, 0.075), (-2.0, 0.3, 0.0), g=0.0)
    v = evaluate_pass(ts, uv, robot, "blue", cal, L, ZONE)
    assert not v.ok and v.reason == "not_flying", v
    assert abs(v.metrics["g_ratio"]) < 0.2


def test_ball_carried_by_a_moving_robot_is_rejected():
    """A ball jostling in the hopper of a robot driving at 3 m/s: no free flight."""
    cal = _make_side_cal(L, W)
    ts = np.arange(0.05, 0.85, 1.0 / 60.0)
    P = np.stack([7.0 - 3.0 * ts, np.full_like(ts, 4.0),
                  0.5 + 0.04 * np.sin(2 * np.pi * 3.0 * ts)], axis=1)
    uv, ok = cal.project_checked(P, margin_px=0.0)
    assert ok.all()
    v = evaluate_pass(ts, uv, (7.0, 4.0), "blue", cal, L, ZONE)
    assert not v.ok and v.reason in ("not_flying", "flat"), v


def test_five_sample_track_is_brief():
    cal = _make_side_cal(L, W)
    robot = (7.0, 4.0)
    ts, uv = _track(cal, (*robot, 0.6), _pass_velocity(8.0, 45.0, -1.0))
    v = evaluate_pass(ts[:5], uv[:5], robot, "blue", cal, L, ZONE)
    assert not v.ok and v.reason == "brief"


def test_hop_landing_beside_the_robot_lands_outside():
    cal = _make_side_cal(L, W)
    robot = (10.0, 4.0)
    ts, uv = _track(cal, (*robot, 0.6), _pass_velocity(4.0, 70.0, -1.0))   # comes down ~1 m away
    v = evaluate_pass(ts, uv, robot, "blue", cal, L, ZONE)
    assert not v.ok and v.reason == "lands_outside", v
    assert v.metrics["land_ax_m"] > ZONE + 1.0
    # so does a long throw toward home that still comes down in the neutral zone
    ts3, uv3 = _track(cal, (13.0, 4.0, 0.6), _pass_velocity(7.0, 45.0, -1.0))
    v3 = evaluate_pass(ts3, uv3, (13.0, 4.0), "blue", cal, L, ZONE)
    assert not v3.ok and v3.reason == "lands_outside", v3
    # the same arc passes every other stage
    v2 = evaluate_pass(ts, uv, robot, "blue", cal, L, ZONE, PassGateConfig(check_landing=False))
    assert v2.ok


def test_robust_parabola_ignores_a_few_outliers():
    t = np.arange(20) / 60.0
    uv = np.stack([100 + 300 * t, 400 - 500 * t + 350 * t ** 2], axis=1)
    uv[[3, 11]] += 60.0
    cu, cv, inl, rms = robust_parabola(t, uv)
    assert inl.sum() == 18 and not inl[3] and not inl[11]
    assert abs(cv[0] - 350.0) < 1e-6 and rms < 1e-6


def _event(eid, kind, robot, robot_pos, ts, uv, hub=False):
    t0 = float(ts[0])
    return CountedBallEvent(
        event_id=eid, t_launch=t0, t_end=float(ts[-1]), view="main", kind=kind, alliance="blue",
        robot=robot, ambiguous=False, hub_bound=hub, min_hopper_norm_dist=0.3 if hub else 5.0,
        robot_pos=list(robot_pos),
        obs=[[int(round((t - t0) * 1000)), int(round(u)), int(round(v))] for t, (u, v) in zip(ts, uv)])


def test_tracker_counts_a_gated_ball_as_neither_pass_nor_shot():
    cal = _make_side_cal(L, W)
    tr = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(),
                             alliance_zone_x=ZONE)
    assert tr.cfg.pass_gate
    vs = tr.views["main"]
    ts, uv = _track(cal, (7.0, 4.0, 0.6), _pass_velocity(8.0, 45.0, -1.0))
    real = _event(1, "passing", "3128", (7.0, 4.0), ts, uv)
    ts_r, uv_r = _track(cal, (7.2, 3.0, 0.075), (-2.0, 0.3, 0.0), g=0.0)
    rolling = _event(2, "passing", "254", (7.2, 3.0), ts_r, uv_r)
    shot = _event(3, "shooting", "1678", (2.5, 4.0), ts, uv, hub=True)
    for ev in (real, rolling, shot):
        tr._apply_pass_gate(ev, vs)
        tr.events.append(ev)
    assert (real.kind, real.pass_gate) == ("passing", "pass")
    assert (rolling.kind, rolling.pass_gate) == ("airborne", "not_flying")
    assert (shot.kind, shot.pass_gate) == ("shooting", None)
    s = tr.summary()
    assert s["passes_by_robot"] == {"3128": 1}
    assert s["shots_by_robot"] == {"1678": 1}
    assert s["pass_gate"] == {"checked": 2, "passed": 1, "reasons": {"pass": 1, "not_flying": 1}}
    d = {e["id"]: e for e in s["events"]}
    assert d[2]["kind"] == "airborne" and d[2]["pass_gate"] == "not_flying"
    assert "pass_gate" not in d[3]                       # shots serialise exactly as before
    assert CountedBallEvent.from_dict(d[2]).pass_gate == "not_flying"


def test_hub_bound_flag_does_not_veto_a_verified_pass():
    """The image hub test also fires on a lob that flies past the HUB into the
    zone: the gate decides. A verified pass loses hub_bound; a rejected ball
    keeps it and is neither a pass nor a shot."""
    cal = _make_side_cal(L, W)
    tr = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(),
                             alliance_zone_x=ZONE)
    vs = tr.views["main"]
    ts, uv = _track(cal, (7.0, 4.0, 0.6), _pass_velocity(8.0, 45.0, -1.0))
    lob = _event(1, "passing", "6800", (7.0, 4.0), ts, uv, hub=True)
    ts_r, uv_r = _track(cal, (7.2, 3.0, 0.075), (-2.0, 0.3, 0.0), g=0.0)
    rolling = _event(2, "passing", "254", (7.2, 3.0), ts_r, uv_r, hub=True)
    for ev in (lob, rolling):
        tr._apply_pass_gate(ev, vs)
    assert (lob.kind, lob.pass_gate, lob.hub_bound) == ("passing", "pass", False)
    assert (rolling.kind, rolling.pass_gate, rolling.hub_bound) == ("airborne", "not_flying", True)


def test_tracker_without_gate_keeps_zone_rule():
    cal = _make_side_cal(L, W)
    tr = AirborneBallTracker((L, W), [ViewSpec("main", cal)],
                             cfg=AirborneTrackerConfig(pass_gate=False), alliance_zone_x=ZONE)
    ts_r, uv_r = _track(cal, (7.2, 3.0, 0.075), (-2.0, 0.3, 0.0), g=0.0)
    ev = _event(2, "passing", "254", (7.2, 3.0), ts_r, uv_r)
    tr._apply_pass_gate(ev, tr.views["main"])
    tr.events.append(ev)
    s = tr.summary()
    assert ev.kind == "passing" and ev.pass_gate is None
    assert s["passes_by_robot"] == {"254": 1} and "pass_gate" not in s


def test_corner_fusion_reassignment_gates_the_ball_again():
    """A gated (airborne) main ball moved by corner fusion to another neutral-zone
    robot is gated again from the new robot: it does not turn back into a pass."""
    cal = _make_side_cal(L, W)
    tr = AirborneBallTracker((L, W), [ViewSpec("main", cal), ViewSpec("corner_left", cal, is_corner=True)],
                             cfg=AirborneTrackerConfig(main_only_high_hz=False), alliance_zone_x=ZONE)
    ts_r, uv_r = _track(cal, (7.2, 3.0, 0.075), (-2.0, 0.3, 0.0), g=0.0)
    ev = _event(1, "passing", "9023", (7.2, 3.0), ts_r, uv_r)
    ev.cands = [["9023", 0.30, 7.2, 3.0, "blue"], ["254", 0.90, 7.6, 3.2, "blue"]]
    tr._apply_pass_gate(ev, tr.views["main"])
    assert ev.kind == "airborne"
    tr.events = [ev]
    tr.corner_events = [CountedBallEvent(
        event_id=2, t_launch=ev.t_launch + 0.02, t_end=ev.t_end, view="corner_left", kind="passing",
        alliance="blue", robot="254", ambiguous=False, hub_bound=False, min_hopper_norm_dist=5.0,
        cands=[["254", 0.20, 7.6, 3.2, "blue"]])]
    s = tr.summary()
    assert (ev.robot, ev.fusion) == ("254", "reassigned")
    assert (ev.kind, ev.pass_gate) == ("airborne", "not_flying")
    assert s["passes_by_robot"] == {} and s["shots_by_robot"] == {}
