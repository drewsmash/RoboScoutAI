"""Launch-stream width (web/scouting/shooter_stream.py) and 0.25 s burst windows."""
from __future__ import annotations

import numpy as np

from web.scouting import fire_rate, loader, shooter_stream as ss

BALL_PX = 10.0


def _ball_px_at(x, y):
    return BALL_PX


def _ball(t_launch, offset_px, rng, robot="254", pos=(3.0, 4.0), noise=0.7, kind="shooting"):
    """One ball's raw image track: an arc up-right, shifted ``offset_px`` across it."""
    d = np.array([1.0, -0.6]) / np.hypot(1.0, -0.6)
    n = np.array([-d[1], d[0]])
    obs = []
    for t in range(0, 400, 33):
        p = np.array([800.0, 500.0]) + d * 0.6 * t + np.array([0.0, 0.0004 * t * t]) + n * offset_px
        p += rng.normal(0, noise, 2)
        obs.append([t, round(float(p[0]), 1), round(float(p[1]), 1)])
    return {"t_launch": t_launch, "robot": robot, "kind": kind, "ambiguous": False,
            "robot_pos": list(pos), "obs": obs}


def _stream(t0, n, rng, abreast=1, dt=0.06, **kw):
    offs = (np.arange(abreast) - (abreast - 1) / 2) * BALL_PX
    return [_ball(t0 + (i // abreast) * dt, float(offs[i % abreast]), rng, **kw) for i in range(n)]


def test_single_file_stream_is_narrow_and_abreast_is_wide():
    rng = np.random.default_rng(1)
    single = ss.stream_widths_by_robot(_stream(10.0, 6, rng), _ball_px_at)
    wide = ss.stream_widths_by_robot(_stream(10.0, 8, rng, abreast=4, dt=0.1), _ball_px_at)
    (w1, n1), = single["254"]
    (w4, n4), = wide["254"]
    assert n1 == 6 and n4 == 8
    assert w1 < 0.3
    assert w4 > 0.8 and w4 > 3 * w1


def test_chunking_rules():
    rng = np.random.default_rng(2)
    l = _stream(10.0, 6, rng) + _stream(20.0, 6, rng)            # two separate bursts
    assert [len(c) for c in ss.chunks(l)] == [6, 6]
    # a 0.3 s pause splits a stream; a chunk is capped at 0.4 s
    l = _stream(10.0, 5, rng, dt=0.05) + _stream(10.5, 5, rng, dt=0.05)
    assert [len(c) for c in ss.chunks(l)] == [5, 5]
    assert [len(c) for c in ss.chunks(_stream(10.0, 10, rng, dt=0.06))] == [7]    # 7 in 0.4 s, 3 left: < 4
    # fewer than 4 balls with obs
    l = _stream(10.0, 5, rng)
    for e in l[:2]:
        e["obs"] = []
    assert ss.chunks(l) == []
    # the robot moved during the burst
    l = _stream(10.0, 6, rng)
    l[-1]["robot_pos"] = [3.5, 4.0]
    assert ss.chunks(l) == []


def test_width_skips_short_or_tiny_chunks_and_filters_events():
    rng = np.random.default_rng(3)
    l = _stream(10.0, 5, rng)
    for e in l:
        e["obs"] = e["obs"][:2]                                # too few points in 33..300 ms
    assert ss.stream_widths_by_robot(l, _ball_px_at) == {}
    assert ss.stream_widths_by_robot(_stream(10.0, 6, rng), lambda x, y: 3.0) == {}   # ball < 4 px
    ev = (_stream(10.0, 6, rng, robot="R1") + _stream(20.0, 6, rng, kind="airborne")
          + [dict(e, ambiguous=True) for e in _stream(30.0, 6, rng)])
    assert set(ss.stream_widths_by_robot(ev, _ball_px_at)) == {"R1"}
    assert ss.has_obs(ev) and not ss.has_obs([{"t_launch": 1.0}]) and not ss.has_obs(None)


def test_ball_px_from_calibration():
    assert ss.ball_px_from_calibration(None) is None
    from web.field.calibration import CameraCalibration
    assert ss.ball_px_from_calibration(CameraCalibration(mode="homography", H=np.eye(3),
                                                         image_size=(1, 1), field_season="t")) is None
    from tests.test_scouting_robot_height import _look_at_cal
    f = ss.ball_px_from_calibration(_look_at_cal())
    near, far = f(8.0, 1.0), f(8.0, 7.0)
    assert near > far > 4.0                                    # nearer the camera = bigger


def test_burst_windows_and_loader_stream_widths():
    rng = np.random.default_rng(4)
    ev = _stream(10.0, 8, rng, abreast=4, dt=0.1) + _stream(20.0, 6, rng)
    by = fire_rate.peak_windows_by_robot(ev, window_s=fire_rate.BURST_WINDOW_S)
    assert by["254"][0] == 8                                   # 4 abreast at t, t+0.1: all in 0.25 s
    doc = {"point_attribution": {"robots": {}}, "volleys": [], "ball_tracking": {"events": ev}}
    out = loader._strip_heavy_ball_events(doc)["ball_tracking"]
    assert out["burst_windows_by_robot"] == by and out["burst_window_s"] == 0.25
    assert out["peak_windows_by_robot"]["254"][0] == 8 and "stream_width_by_robot" not in out
    out = loader._strip_heavy_ball_events(doc, _ball_px_at)["ball_tracking"]
    assert "events" not in out and len(out["stream_width_by_robot"]["254"]) == 2
    # events without obs: the other source's events feed the widths only
    bare = [{k: v for k, v in e.items() if k != "obs"} for e in ev]
    doc2 = {"point_attribution": {"robots": {}}, "ball_tracking": {"events": bare}}
    assert "stream_width_by_robot" not in loader._strip_heavy_ball_events(doc2, _ball_px_at)["ball_tracking"]
    out2 = loader._strip_heavy_ball_events(doc2, _ball_px_at, obs_events=ev)["ball_tracking"]
    assert out2["stream_width_by_robot"] == out["stream_width_by_robot"]
    assert out2["burst_windows_by_robot"] == by


# ------------------------------------------------------------- side-by-side share
def _frame_ball(frame0, across_bd=0.0, robot="254", pos=(3.0, 4.0), view=None, kind="shooting"):
    """A straight track sampled every video frame (60 fps), 1 ball diameter per
    frame, launched at video frame ``frame0`` and shifted ``across_bd`` sideways."""
    d = np.array([1.0, -0.6]) / np.hypot(1.0, -0.6)
    n = np.array([-d[1], d[0]])
    obs = []
    for k in range(0, 25):
        p = np.array([800.0, 500.0]) + d * BALL_PX * k + n * across_bd * BALL_PX
        obs.append([round(k * 1000 / 60, 1), round(float(p[0]), 2), round(float(p[1]), 2)])
    e = {"t_launch": frame0 / 60, "robot": robot, "kind": kind, "ambiguous": False,
         "robot_pos": list(pos), "obs": obs}
    if view:
        e["view"] = view
    return e


def test_side_by_side_abreast_vs_in_line():
    abreast = ss.side_by_side_by_robot([_frame_ball(600, 0.0), _frame_ball(600, 1.2)], _ball_px_at)
    a = abreast["254"]
    assert a["n"] == 20 and a["beside"] == 20 and a["share"] == 1.0   # 10 young samples per ball
    in_line = ss.side_by_side_by_robot([_frame_ball(600), _frame_ball(601)], _ball_px_at)
    b = in_line["254"]
    assert b["n"] > 10 and b["beside"] == 0 and b["share"] == 0.0     # 1 bd behind, not beside
    # abreast but too far apart (3 ball diameters) is not "beside"
    far = ss.side_by_side_by_robot([_frame_ball(600, 0.0), _frame_ball(600, 3.0)], _ball_px_at)
    assert far["254"]["beside"] == 0


def test_side_by_side_filters():
    assert ss.side_by_side_by_robot([_frame_ball(600)], _ball_px_at) == {}       # one ball: no pairs
    pair = [_frame_ball(600, 0.0), _frame_ball(600, 1.2)]
    assert ss.side_by_side_by_robot(pair, lambda x, y: 3.0) == {}               # ball < 4 px
    for bad in ({"view": "corner_left"}, {"kind": "airborne"}, {"ambiguous": True}, {"robot_pos": None},
                {"obs": []}):
        assert ss.side_by_side_by_robot([dict(e, **bad) for e in pair], _ball_px_at) == {}
    two = ss.side_by_side_by_robot(pair + [_frame_ball(900, 0.0, robot="R1"), _frame_ball(900, 1.2, robot="R1")],
                                   _ball_px_at)
    assert set(two) == {"254", "R1"}
    # a static ball (no direction) is skipped
    still = [dict(e, obs=[[t, 800.0, 500.0] for t, _, _ in e["obs"]]) for e in pair]
    assert ss.side_by_side_by_robot(still, _ball_px_at) == {}


def test_loader_side_by_side():
    ev = [_frame_ball(600, 0.0), _frame_ball(600, 1.2)]
    doc = {"point_attribution": {"robots": {}}, "ball_tracking": {"events": ev}}
    assert "side_by_side_by_robot" not in loader._strip_heavy_ball_events(doc)["ball_tracking"]
    out = loader._strip_heavy_ball_events(doc, _ball_px_at)["ball_tracking"]
    assert out["side_by_side_by_robot"] == {"254": {"beside": 20, "n": 20, "share": 1.0}}
    bare = [{k: v for k, v in e.items() if k != "obs"} for e in ev]
    doc2 = {"point_attribution": {"robots": {}}, "ball_tracking": {"events": bare}}
    out2 = loader._strip_heavy_ball_events(doc2, _ball_px_at, obs_events=ev)["ball_tracking"]
    assert out2["side_by_side_by_robot"] == out["side_by_side_by_robot"]
