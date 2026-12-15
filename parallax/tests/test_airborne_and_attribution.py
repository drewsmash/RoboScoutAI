"""Unit tests for adaptive 60 Hz airborne ball tracking, Match13 xP, and point attribution."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from tests.test_fuel_launch import _make_side_cal, _weave_fields
from web import match13
from web.field.airborne_ball_tracker import (
    AirborneBallTracker,
    AirborneTrackerConfig,
    CountedBallEvent,
)
from web.field.floor_fuel import ViewSpec
from web.field.score_attribution import (
    AttributionConfig,
    attribute_live_increment,
    attribute_match_points,
    enrich_volleys_with_balls,
)


def _render_parabolic_balls_60hz(
    cal,
    launches: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]],
    t_end: float = 1.6,
    fps: float = 60.0,
) -> list[tuple[float, np.ndarray]]:
    """Render 3-D parabolic yellow balls at 60 Hz into synthetic broadcast frames.

    Each entry in ``launches`` is ``(t0, (x0, y0, z0), (vx, vy, vz))`` in WPILib metres.
    """
    w, h = cal.image_size
    n_frames = int(round(t_end * fps))
    g = 9.81
    out = []
    for k in range(n_frames):
        t = k / fps
        img = np.full((h, w, 3), 42, np.uint8)
        for t0, (x0, y0, z0), (vx, vy, vz) in launches:
            dt = t - t0
            if dt < 0.0 or dt > 0.75:
                continue
            x = x0 + vx * dt
            y = y0 + vy * dt
            z = z0 + vz * dt - 0.5 * g * (dt ** 2)
            if z < 0.25:
                continue
            uv = cal.field_to_image_visible((x, y, z), margin_px=0.0, image_size=(w, h))
            if uv is not None:
                cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 7, (20, 225, 245), -1)
        out.append((t, img))
    return out


def test_airborne_tracker_sleeps_when_idle_and_counts_hub_bound_balls_at_60hz():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    tracker = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(), alliance_zone_x=4.03)

    # Blue robot at (2.2, 4.0) firing 4 balls into blue hub opening at (4.62, 4.03, 1.85)
    # Solve ballistic velocity for flight time T = 0.50 s from z0 = 0.90 m to z1 = 1.85 m:
    T = 0.50
    vx = (4.62 - 2.2) / T
    vy = (4.03 - 4.0) / T
    vz = (1.85 - 0.90 + 0.5 * 9.81 * T * T) / T

    uR, vR = cal.field_to_image((2.2, 4.0, 0.35))
    boxR = [uR - 32, vR - 32, uR + 32, vR + 32]
    robots = {"main": [{"key": "3128", "alliance": "blue", "x": 2.2, "y": 4.0, "box": boxR}]}

    # Idle before trigger -> stays asleep
    assert not tracker.update_launch_state(
        0.0, {"3128": {"robot": "3128", "alliance": "blue", "action": "idle", "shoot_score": 0.05, "pass_score": 0.0}}, robots
    )
    assert not tracker.is_high_hz_active(0.05)

    # Trigger shooting -> wakes up at 60 Hz!
    assert tracker.update_launch_state(
        0.05, {"3128": {"robot": "3128", "alliance": "blue", "action": "shooting", "shoot_score": 0.85, "pass_score": 0.0}}, robots
    )
    assert tracker.is_high_hz_active(0.10)

    # Fire 4 balls spaced 0.22 s apart toward the hopper entrance on top
    launches = [(0.10 + i * 0.22, (2.2, 4.0, 0.90), (vx, vy, vz)) for i in range(4)]
    frames = _render_parabolic_balls_60hz(cal, launches, t_end=1.45, fps=60.0)
    for t, img in frames:
        if int(round(t * 60)) % 6 == 0 and t <= 0.95:
            tracker.update_launch_state(
                t, {"3128": {"robot": "3128", "alliance": "blue", "action": "shooting", "shoot_score": 0.85, "pass_score": 0.0}}, robots
            )
        tracker.step_raw_frame(t, {"main": img})
    tracker.flush()

    summ = tracker.summary()
    assert summ["high_hz_steps"] > 50
    # Every launched ball arcs right into the projected hub top opening -> counted for 3128
    assert summ["shots_by_robot"].get("3128", 0) >= 3
    assert summ["clean_shots_by_robot"].get("3128", 0) >= 3
    assert summ["hub_balls_by_alliance"]["blue"] >= 3


def test_airborne_tracker_handles_interlaced_30i_duplicate_frames():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    tracker = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(), alliance_zone_x=4.03)

    T = 0.50
    vx = (4.62 - 2.2) / T
    vz = (1.85 - 0.90 + 0.5 * 9.81 * T * T) / T
    uR, vR = cal.field_to_image((2.2, 4.0, 0.35))
    robots = {"main": [{"key": "3128", "alliance": "blue", "x": 2.2, "y": 4.0, "box": [uR - 32, vR - 32, uR + 32, vR + 32]}]}
    tracker.update_launch_state(
        0.0, {"3128": {"robot": "3128", "alliance": "blue", "action": "shooting", "shoot_score": 0.9, "pass_score": 0.0}}, robots
    )

    # Render 60 Hz fields, weave into 30i pairs, and duplicate each woven frame (like YouTube 30i-in-60p)
    fields = _render_parabolic_balls_60hz(
        cal, [(0.10, (2.2, 4.0, 0.90), (vx, 0.0, vz)), (0.36, (2.2, 4.0, 0.90), (vx, 0.0, vz))],
        t_end=1.1, fps=60.0,
    )
    for idx in range(0, len(fields) - 1, 2):
        t0, f0 = fields[idx]
        t1, f1 = fields[idx + 1]
        woven = _weave_fields(f0, f1)
        # Feed unique woven frame + duplicate frame right after
        tracker.step_raw_frame(t0, {"main": woven})
        tracker.step_raw_frame(t1, {"main": woven.copy()})
    tracker.flush()

    assert tracker.summary()["shots_by_robot"].get("3128", 0) >= 2


def test_airborne_tracker_separates_two_shooters_and_flags_overlap_ambiguity():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    T = 0.50
    vz = (1.85 - 0.90 + 0.5 * 9.81 * T * T) / T

    # Case A: Two well-separated blue shooters (x=1.4 vs x=3.1) -> unambiguous separation
    tr_sep = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(), alliance_zone_x=4.03)
    uA, vA = cal.field_to_image((1.4, 4.0, 0.35))
    uB, vB = cal.field_to_image((3.1, 4.0, 0.35))
    robots_sep = {"main": [
        {"key": "125", "alliance": "blue", "x": 1.4, "y": 4.0, "box": [uA - 30, vA - 30, uA + 30, vA + 30]},
        {"key": "3128", "alliance": "blue", "x": 3.1, "y": 4.0, "box": [uB - 30, vB - 30, uB + 30, vB + 30]},
    ]}
    st_sep = {
        "125": {"robot": "125", "alliance": "blue", "action": "shooting", "shoot_score": 0.9, "pass_score": 0.0},
        "3128": {"robot": "3128", "alliance": "blue", "action": "shooting", "shoot_score": 0.9, "pass_score": 0.0},
    }
    tr_sep.update_launch_state(0.0, st_sep, robots_sep)
    launches = [
        (0.08, (1.4, 4.0, 0.90), ((4.62 - 1.4) / T, 0.0, vz)),
        (0.32, (1.4, 4.0, 0.90), ((4.62 - 1.4) / T, 0.0, vz)),
        (0.18, (3.1, 4.0, 0.90), ((4.62 - 3.1) / T, 0.0, vz)),
    ]
    for t, img in _render_parabolic_balls_60hz(cal, launches, t_end=1.2, fps=60.0):
        tr_sep.step_raw_frame(t, {"main": img})
    tr_sep.flush()
    s_sep = tr_sep.summary()
    assert s_sep["clean_shots_by_robot"].get("125", 0) >= 2
    assert s_sep["clean_shots_by_robot"].get("3128", 0) >= 1

    # Case B: Two teammates parked right on top of each other along camera line-of-sight -> ambiguous!
    tr_amb = AirborneBallTracker((L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(), alliance_zone_x=4.03)
    u1, v1 = cal.field_to_image((2.2, 3.8, 0.35))
    u2, v2 = cal.field_to_image((2.25, 4.2, 0.35))
    robots_amb = {"main": [
        {"key": "125", "alliance": "blue", "x": 2.2, "y": 3.8, "box": [u1 - 30, v1 - 30, u1 + 30, v1 + 30]},
        {"key": "3128", "alliance": "blue", "x": 2.25, "y": 4.2, "box": [u2 - 30, v2 - 30, u2 + 30, v2 + 30]},
    ]}
    tr_amb.update_launch_state(0.0, st_sep, robots_amb)
    for t, img in _render_parabolic_balls_60hz(cal, [(0.10, (2.2, 4.0, 0.90), ((4.62 - 2.2) / T, 0.0, vz))], t_end=1.0, fps=60.0):
        tr_amb.step_raw_frame(t, {"main": img})
    tr_amb.flush()
    assert tr_amb.summary()["ambiguous_hub_balls_by_alliance"]["blue"] >= 1


def test_airborne_tracker_caps_hz_to_video_fps():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    T = 0.50
    vx = (4.62 - 2.2) / T
    vy = (4.03 - 4.0) / T
    vz = (1.85 - 0.90 + 0.5 * 9.81 * T * T) / T
    uR, vR = cal.field_to_image((2.2, 4.0, 0.35))
    robots = {"main": [{"key": "3128", "alliance": "blue", "x": 2.2, "y": 4.0, "box": [uR - 32, vR - 32, uR + 32, vR + 32]}]}
    shoot_state = {"3128": {"robot": "3128", "alliance": "blue", "action": "shooting", "shoot_score": 0.9, "pass_score": 0.0}}
    launches = [(0.10 + i * 0.28, (2.2, 4.0, 0.90), (vx, vy, vz)) for i in range(3)]

    # 1) 24 fps and 30 fps videos must cap effective_hz at native video_fps and still track shots cleanly
    for vid_fps in (24.0, 30.0):
        tr = AirborneBallTracker(
            (L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(target_hz=60.0),
            alliance_zone_x=4.03, video_fps=vid_fps,
        )
        assert tr.video_fps == vid_fps
        assert tr.effective_hz == vid_fps
        assert tr.effective_min_track_hits == 3
        assert tr.effective_max_missed_steps == 2
        assert tr.lookback_frames == max(3, int(round(tr.cfg.lookback_s * vid_fps)))

        tr.update_launch_state(0.0, shoot_state, robots)
        frames = _render_parabolic_balls_60hz(cal, launches, t_end=1.40, fps=vid_fps)
        for t, img in frames:
            if t <= 0.95:
                tr.update_launch_state(t, shoot_state, robots)
            tr.step_raw_frame(t, {"main": img})
        tr.flush()

        s = tr.summary()
        assert s["video_fps"] == vid_fps
        assert s["effective_hz"] == vid_fps
        assert s["high_hz_steps"] <= len(frames) - 1
        assert s["shots_by_robot"].get("3128", 0) >= 3
        assert s["hub_balls_by_alliance"]["blue"] >= 3

    # 2) 120 fps video caps to target_hz=60 and throttles steps to <= 60 Hz
    tr120 = AirborneBallTracker(
        (L, W), [ViewSpec("main", cal)], cfg=AirborneTrackerConfig(target_hz=60.0),
        alliance_zone_x=4.03,
    )
    assert tr120.set_video_fps(120.0) == 60.0
    assert tr120.video_fps == 120.0
    assert tr120.effective_hz == 60.0
    tr120.update_launch_state(0.0, shoot_state, robots)
    frames120 = _render_parabolic_balls_60hz(cal, launches[:2], t_end=1.10, fps=120.0)
    for t, img in frames120:
        if t <= 0.85:
            tr120.update_launch_state(t, shoot_state, robots)
        tr120.step_raw_frame(t, {"main": img})
    tr120.flush()
    s120 = tr120.summary()
    assert s120["video_fps"] == 120.0
    assert s120["effective_hz"] == 60.0
    assert s120["high_hz_steps"] <= int(round(1.10 * 60.0)) + 2
    assert s120["shots_by_robot"].get("3128", 0) >= 2


def test_match13_cache_and_xp_ratios(tmp_path):
    match13.clear_cache()
    payload = {
        "eventKey": "2026test",
        "matches": [
            {
                "key": "2026test_qm1",
                "teams": {
                    "254": {"xTelePre": 240.0, "xTelePost": 260.0, "xAutoPre": 70.0, "xpPre": 310.0},
                    "3128": {"xTelePre": 80.0, "xTelePost": 90.0, "xAutoPre": 30.0, "xpPre": 110.0},
                },
            }
        ],
    }
    (tmp_path / "match13_2026test_matches.json").write_text(json.dumps(payload))
    xp = match13.get_match_team_xp("2026test", "2026test_qm1", allow_network=False, cache_dir=tmp_path)
    assert xp["254"]["teleop_xp"] == 240.0
    assert xp["3128"]["teleop_xp"] == 80.0

    ratios, used = match13.xp_ratios(["254", "3128"], xp, period="teleop")
    assert used is True
    assert abs(ratios["254"] - 0.75) < 1e-6
    assert abs(ratios["3128"] - 0.25) < 1e-6

    auto_ratios, used_a = match13.xp_ratios(["254", "3128"], xp, period="auto")
    assert used_a is True
    assert abs(auto_ratios["254"] - 0.70) < 1e-6

    # Missing Match13 -> uniform fallback
    eq, used_none = match13.xp_ratios(["254", "3128"], {}, period="teleop")
    assert used_none is False
    assert abs(eq["254"] - 0.5) < 1e-6


def test_score_attribution_tiered_cascade_solo_direct_solocal_and_match13_xp():
    # Scenario covering ALL 4 tiers in one match:
    #  1) t=10..15s: Solo shooter 254 scores 40 pts (calibrates ~8 bps)
    #  2) t=20..25s: Solo shooter 3128 scores 20 pts (calibrates ~4 bps)
    #  3) t=35..40s: Simultaneous 254 + 3128 with CLEAN 60Hz ball separation (254=12, 3128=4) -> 16 pts -> Tier 2A (12 vs 4)
    #  4) t=50..55s: Simultaneous 254 + 3128 with AMBIGUOUS overlap -> 18 pts -> Tier 2B solo-cal (~2:1 -> 12 vs 6)
    #  5) t=65..70s: Simultaneous 3128 + 6800 (6800 has NO solo cal!) with AMBIGUOUS overlap & balls in air -> 20 pts
    #     -> Tier 3 Match13 teleop xP ratio (3128=150, 6800=50 -> 3:1 -> 15 vs 5)!
    #  6) t=90s: +20 endgame climb while NOBODY shooting and 0 balls in air -> ignored as non-fuel!
    launch_tl = []
    for k in range(0, 950):
        t = k * 0.1
        st = {
            "254": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0},
            "3128": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0},
            "6800": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0},
        }
        if 10.0 <= t <= 15.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.90
        if 20.0 <= t <= 25.0:
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.90
        if 35.0 <= t <= 40.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.90
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.90
        if 50.0 <= t <= 55.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.90
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.90
        if 65.0 <= t <= 70.0:
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.90
            st["6800"]["action"] = "shooting"; st["6800"]["shoot_score"] = 0.90
        launch_tl.append((t, st))

    # Build OCR score timeline (lagged ~1.0s behind launches)
    score_tl = [(0.0, {"blue": 0, "red": 0}, "teleop", 140.0)]
    cur = 0
    for t_sc, delta, rem in [
        (12.0, 16, 128.0), (14.0, 16, 126.0), (16.0, 8, 124.0),   # solo 254 = +40
        (22.0, 8, 118.0), (24.0, 8, 116.0), (26.0, 4, 114.0),     # solo 3128 = +20
        (38.0, 16, 102.0),                                         # direct 60Hz fire rate = +16 (12 vs 4)
        (53.0, 18, 87.0),                                          # solo-cal fire rate = +18 (12 vs 6)
        (68.0, 20, 72.0),                                          # Match13 xP fallback = +20 (15 vs 5)
        (90.0, 20, 10.0),                                          # endgame climb = +20 (ignored!)
    ]:
        cur += delta
        score_tl.append((t_sc, {"blue": cur, "red": 0}, "teleop", rem))

    ball_events = []
    eid = 1
    # Clean 60Hz balls during t=35.5..37.5: 12 for 254, 4 for 3128
    for i in range(12):
        ball_events.append(CountedBallEvent(
            eid, 35.5 + i * 0.15, 36.0 + i * 0.15, "main", "shooting", "blue", "254", False, True, 0.3, 1, 10, 0.2
        )); eid += 1
    for i in range(4):
        ball_events.append(CountedBallEvent(
            eid, 35.6 + i * 0.40, 36.1 + i * 0.40, "main", "shooting", "blue", "3128", False, True, 0.3, 1, 10, 0.2
        )); eid += 1
    # Ambiguous balls during t=50.5..52.5 and t=65.5..67.5 (total balls in air present, but ambiguous!)
    for t_b in (51.0, 51.4, 51.8, 66.0, 66.4, 66.8):
        ball_events.append(CountedBallEvent(
            eid, t_b, t_b + 0.5, "main", "shooting", "blue", "3128", True, True, 0.4, 1, 8, 0.5
        )); eid += 1

    m13_xp = {
        "254": {"teleop_xp": 250.0, "auto_xp": 60.0},
        "3128": {"teleop_xp": 150.0, "auto_xp": 40.0},
        "6800": {"teleop_xp": 50.0, "auto_xp": 20.0},
    }

    res = attribute_match_points(
        launch_tl, score_tl,
        ball_events=ball_events,
        match13_xp=m13_xp,
        alliances={"blue": ["254", "3128", "6800"], "red": []},
    )
    r254 = res["robots"]["254"]
    r3128 = res["robots"]["3128"]
    r6800 = res["robots"]["6800"]

    assert res["alliance_totals"]["blue"]["non_fuel_ignored"] == 20.0
    assert res["method_totals"]["solo"] == 60.0
    assert res["method_totals"]["fire_rate_direct"] == 16.0
    assert res["method_totals"]["fire_rate_solo_cal"] == 18.0
    assert res["method_totals"]["match13_xp"] == 20.0

    # Expected totals:
    # 254: 40 (solo) + 12 (direct) + 12 (solo_cal) = 64
    # 3128: 20 (solo) + 4 (direct) + 6 (solo_cal) + 15 (match13) = 45
    # 6800: 5 (match13) = 5
    assert abs(r254["total_points"] - 64.0) <= 1.5
    assert abs(r3128["total_points"] - 45.0) <= 1.5
    assert abs(r6800["total_points"] - 5.0) <= 1.0

    # Verify live helper returns Match13 xP split for ambiguous overlap at t=68s
    w_live, m_live = attribute_live_increment(
        "blue", 68.0, 20, launch_tl, ball_tracker=None, solo_rates={}, match13_xp=m13_xp, period="teleop",
    )
    assert m_live == "match13_xp"
    assert abs(w_live["3128"] - 0.75) < 0.02
    assert abs(w_live["6800"] - 0.25) < 0.02

    # Verify TBA reconciliation enforces exact official alliance fuel total
    res_tba = attribute_match_points(
        launch_tl, score_tl,
        ball_events=ball_events,
        tba_hub_scores={"blue": {"autoCount": 0, "teleopCount": 100}, "red": {"autoCount": 0, "teleopCount": 0}},
        match13_xp=m13_xp,
        alliances={"blue": ["254", "3128", "6800"], "red": []},
    )
    assert res_tba["reconciled_with_tba"] is True
    assert abs(res_tba["alliance_totals"]["blue"]["total_points"] - 100.0) <= 0.2

    # Verify volley enrichment attaches ball counts, fire rate, and attributed points
    volleys = [
        {"robot": "254", "alliance": "blue", "action": "shooting", "t_start": 35.0, "t_end": 40.0, "duration_s": 5.0},
    ]
    enriched = enrich_volleys_with_balls(volleys, ball_events, res)
    assert enriched[0]["balls_counted"] == 12
    assert enriched[0]["fire_rate_bps"] == 2.4
    assert enriched[0]["attributed_points"] == 12.0


def test_auto_pause_reclaimed_and_low_ocr_blend_guard():
    """Auto->Teleop pause increments count toward Auto, and frozen OCR blends with fallback."""
    launch_tl = []
    for k in range(0, 260):
        t = k * 0.1
        st = {
            "254": {"alliance": "red", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0, "has_box": True, "x": 13.5, "y": 5.5},
            "8725": {"alliance": "red", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0, "has_box": True, "x": 14.0, "y": 2.0},
            "10922": {"alliance": "red", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0, "has_box": True, "x": 12.8, "y": 4.1},
        }
        if 4.0 <= t <= 7.0:
            st["10922"]["action"] = "shooting"; st["10922"]["shoot_score"] = 0.80
        if 17.0 <= t <= 20.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.90
        launch_tl.append((t, st))

    # 1) Late-Auto volley at t=17..20s registers during 'auto_pause' at t=21..22s
    score_tl = [
        (0.0, {"blue": 0, "red": 0}, "auto", 20.0),
        (7.5, {"blue": 0, "red": 20}, "auto", 12.5),
        (21.5, {"blue": 0, "red": 60}, "auto_pause", 0.0),
        (24.0, {"blue": 0, "red": 60}, "teleop", 140.0),
    ]
    res = attribute_match_points(
        launch_tl, score_tl,
        tba_hub_scores={"red": {"autoCount": 60, "transitionCount": 0, "shift1Count": 0, "shift2Count": 0, "shift3Count": 0, "shift4Count": 0, "endgameCount": 0}, "blue": {}},
        alliances={"blue": [], "red": ["254", "8725", "10922"]},
    )
    assert res["robots"]["254"]["auto_points"] >= 38.0
    assert res["robots"]["10922"]["auto_points"] <= 22.0

    # 2) Frozen Auto OCR (only 6 pts vs TBA 120 pts) blends with fallback instead of 20x blow-up
    score_frozen = [
        (0.0, {"blue": 0, "red": 0}, "auto", 20.0),
        (7.5, {"blue": 0, "red": 6}, "auto", 12.5),
    ]
    m13_xp = {
        "254": {"auto_xp": 70.0, "teleop_xp": 250.0},
        "8725": {"auto_xp": 45.0, "teleop_xp": 100.0},
        "10922": {"auto_xp": 5.0, "teleop_xp": 20.0},
    }
    res_f = attribute_match_points(
        launch_tl, score_frozen,
        tba_hub_scores={"red": {"autoCount": 120, "transitionCount": 0, "shift1Count": 0, "shift2Count": 0, "shift3Count": 0, "shift4Count": 0, "endgameCount": 0}, "blue": {}},
        match13_xp=m13_xp,
        alliances={"blue": [], "red": ["254", "8725", "10922"]},
    )
    # Without the guard, 10922 would get 120.0 pts; with the guard, 254 gets the lion's share
    assert res_f["robots"]["10922"]["auto_points"] < 35.0
    assert res_f["robots"]["254"]["auto_points"] > 70.0


def test_missing_unboxed_fast_shooter_prevents_fake_solo():
    """When a fast shooter (254) has no box during a burst, a Hub-front bystander with 0 clean balls cannot claim fake solo."""
    launch_tl = []
    for k in range(0, 120):
        t = k * 0.1
        # Only 4786 & 9066 are boxed; 254 is completely missing/unboxed from the frame!
        st = {
            "4786": {"alliance": "blue", "action": "shooting" if 5.0 <= t <= 9.0 else "idle",
                     "shoot_score": 0.70 if 5.0 <= t <= 9.0 else 0.05, "t_lag_s": 0.0,
                     "has_box": True, "x": 3.4, "y": 4.1},
            "9066": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0,
                     "has_box": True, "x": 12.0, "y": 3.0},
        }
        launch_tl.append((t, st))

    score_tl = [
        (0.0, {"blue": 0, "red": 0}, "teleop", 60.0),
        (7.0, {"blue": 15, "red": 0}, "teleop", 53.0),
        (8.0, {"blue": 30, "red": 0}, "teleop", 52.0),
    ]
    m13_xp = {
        "254": {"auto_xp": 70.0, "teleop_xp": 260.0},
        "4786": {"auto_xp": 5.0, "teleop_xp": 30.0},
        "9066": {"auto_xp": 5.0, "teleop_xp": 20.0},
    }
    res = attribute_match_points(
        launch_tl, score_tl,
        ball_events=[],
        match13_xp=m13_xp,
        alliances={"blue": ["254", "4786", "9066"], "red": []},
    )
    # 254 (unboxed) must recover the majority of the 30 pts instead of 4786 stealing 30 pts as fake solo
    assert res["robots"]["254"]["total_points"] > 22.0
    assert res["robots"]["4786"]["total_points"] < 8.0


def test_ultra_rapid_merged_stream_prefers_solo_cal():
    """Dense >=8.5 b/s merged streams fall through to solo_cal instead of losing in fire_rate_direct."""
    launch_tl = []
    for k in range(0, 500):
        t = k * 0.1
        st = {
            "254": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0},
            "3128": {"alliance": "blue", "action": "idle", "shoot_score": 0.05, "t_lag_s": 0.0},
        }
        if 5.0 <= t <= 10.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.9
        if 15.0 <= t <= 20.0:
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.9
        if 30.0 <= t <= 35.0:
            st["254"]["action"] = "shooting"; st["254"]["shoot_score"] = 0.9
            st["3128"]["action"] = "shooting"; st["3128"]["shoot_score"] = 0.9
        launch_tl.append((t, st))

    score_tl = [
        (0.0, {"blue": 0, "red": 0}, "teleop", 140.0),
        (7.0, {"blue": 30, "red": 0}, "teleop", 133.0),
        (9.0, {"blue": 60, "red": 0}, "teleop", 131.0),   # 254 solo ~12 b/s
        (17.0, {"blue": 70, "red": 0}, "teleop", 123.0),
        (19.0, {"blue": 80, "red": 0}, "teleop", 121.0),  # 3128 solo ~4 b/s
        (33.0, {"blue": 100, "red": 0}, "teleop", 107.0), # overlap +20 pts (merged visual stream)
    ]
    # Visually merged stream: 254 only gets 3 discrete blobs while slower 3128 gets 5!
    ball_events = [
        CountedBallEvent(i, 31.0 + i * 0.3, 31.4 + i * 0.3, "main", "shooting", "blue", "254", False, True, 0.3, 1, 8, 0.2)
        for i in range(1, 4)
    ] + [
        CountedBallEvent(10 + i, 31.0 + i * 0.25, 31.4 + i * 0.25, "main", "shooting", "blue", "3128", False, True, 0.3, 1, 8, 0.2)
        for i in range(1, 6)
    ]
    res = attribute_match_points(
        launch_tl, score_tl,
        ball_events=ball_events,
        alliances={"blue": ["254", "3128"], "red": []},
    )
    assert res["method_totals"].get("fire_rate_solo_cal", 0.0) == 20.0
    # 254 (~12 b/s) gets ~3x more of the +20 overlap than 3128 (~4 b/s), despite fewer discrete blobs!
    assert res["robots"]["254"]["total_points"] > 72.0


def _fusion_tracker():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    return AirborneBallTracker(
        (L, W), [ViewSpec("main", cal), ViewSpec("corner_left", cal, is_corner=True)],
        cfg=AirborneTrackerConfig(main_only_high_hz=False), alliance_zone_x=4.03)


def _ball(eid, view, t, robot, cands, hub=True):
    return CountedBallEvent(
        event_id=eid, t_launch=t, t_end=t + 0.4, view=view, kind="shooting",
        alliance="blue", robot=robot, ambiguous=False, hub_bound=hub,
        min_hopper_norm_dist=0.2, cands=cands)


def test_corner_fusion_moves_line_of_sight_ball_to_the_corner_shooter():
    """Main view: 9023 (far, on the line of sight) wins the 2-D trace; the corner
    sees only 254 shooting -> the ball moves to 254."""
    tr = _fusion_tracker()
    assert tr.corner_fusion_on
    tr.events = [_ball(1, "main", 12.40, "9023",
                       [["9023", 0.30, 1.0, 4.0, "blue"], ["254", 0.90, 3.0, 4.0, "blue"]])]
    tr.corner_events = [_ball(2, "corner_left", 12.45, "254", [["254", 0.20, 3.0, 4.0, "blue"]])]
    stats = tr.fuse_corner_evidence()
    ev = tr.events[0]
    assert (ev.robot, ev.robot_main, ev.fusion) == ("254", "9023", "reassigned")
    assert ev.robot_pos == [3.0, 4.0]
    assert stats["reassigned"] == 1
    s = tr.summary()
    assert s["shots_by_robot"] == {"254": 1}          # corner balls are evidence, not counts
    assert len(s["corner_events"]) == 1 and s["total_events"] == 1


def test_corner_fusion_keeps_main_split_when_both_robots_shoot():
    """Both robots have corner balls at once: the main trace still decides."""
    tr = _fusion_tracker()
    tr.events = [_ball(1, "main", 12.40, "9023",
                       [["9023", 0.30, 1.0, 4.0, "blue"], ["254", 0.90, 3.0, 4.0, "blue"]])]
    tr.corner_events = [
        _ball(2, "corner_left", 12.42, "254", [["254", 0.20, 3.0, 4.0, "blue"]]),
        _ball(3, "corner_left", 12.38, "9023", [["9023", 0.25, 1.0, 4.0, "blue"]]),
    ]
    tr.fuse_corner_evidence()
    assert (tr.events[0].robot, tr.events[0].fusion) == ("9023", "confirmed")


def test_corner_fusion_without_corner_balls_changes_nothing():
    tr = _fusion_tracker()
    tr.events = [_ball(1, "main", 12.40, "9023", [["9023", 0.30, 1.0, 4.0, "blue"]])]
    tr.corner_events = [_ball(2, "corner_left", 30.0, "254", [["254", 0.20, 3.0, 4.0, "blue"]])]
    tr.fuse_corner_evidence()
    assert (tr.events[0].robot, tr.events[0].fusion) == ("9023", None)


# --- final-label swap (web/field/final_label_remap.py, fuel_final_labels knob) ---

def _final_frames():
    """Two 10 Hz replay rows (fps 10): B3 is 254 at (3, 4); 9023 at (1, 4)."""
    rows = [{"slot": "B3", "team_number": 254, "alliance": "blue", "field_pos": [3.0, 4.0]},
            {"slot": "B1", "team_number": 9023, "alliance": "blue", "field_pos": [1.0, 4.0]},
            {"slot": "R1", "team_number": 1678, "alliance": "red", "field_pos": [3.1, 4.0]}]
    return [{"frame_num": 124, "robots": rows}, {"frame_num": 125, "robots": rows}]


def test_final_labels_resolve_by_position_and_alliance():
    from web.field.final_label_remap import FinalLabels
    fl = FinalLabels(_final_frames(), 10.0, {"254": "blue", "9023": "blue", "1678": "red"})
    assert fl.resolve("B3", 12.43, 3.05, 4.0, "blue") == "254"      # slot key -> team
    assert fl.resolve("9023", 12.43, 3.0, 4.1, "blue") == "254"     # live label overruled
    assert fl.resolve("R1", 12.43, 3.05, 4.0, "red") == "1678"      # alliance kept apart
    assert fl.resolve("B2", 12.43, 6.0, 4.0, "blue") == "B2"        # no row near: live key
    assert fl.resolve("B3", 20.0, 3.0, 4.0, "blue") == "B3"         # no row at that time
    # a label off the roster is no label
    fl2 = FinalLabels(_final_frames(), 10.0, {"9023": "blue", "1678": "red"})
    assert fl2.resolve("B3", 12.43, 3.0, 4.0, "blue") == "B3"


def test_relabel_robots_after_fusion_counts_slot_shots_for_the_team():
    from web.field.final_label_remap import FinalLabels
    fl = FinalLabels(_final_frames(), 10.0, {"254": "blue", "9023": "blue"})
    tr = _fusion_tracker()
    # main: the line-of-sight robot B1/9023 wins in 2-D; the corner sees B3 shoot
    tr.events = [_ball(1, "main", 12.40, "9023",
                       [["9023", 0.30, 1.0, 4.0, "blue"], ["B3", 0.90, 3.0, 4.0, "blue"]])]
    tr.events[0].robot_pos = [1.0, 4.0]
    tr.corner_events = [_ball(2, "corner_left", 12.45, "B3", [["B3", 0.20, 3.0, 4.0, "blue"]])]
    s = tr.summary(relabel=fl.resolve)
    ev = tr.events[0]
    assert (ev.robot, ev.robot_live, ev.robot_main, ev.fusion) == ("254", "B3", "9023", "reassigned")
    assert s["shots_by_robot"] == {"254": 1}
    assert s["final_labels"] == {"balls": 2, "relabelled": 2, "slot_to_team": 2}
    assert s["events"][0]["robot_live"] == "B3"
    assert tr.corner_events[0].cands[0][0] == "254"
    # a second summary neither re-fuses nor re-labels
    assert tr.summary(relabel=fl.resolve)["shots_by_robot"] == {"254": 1}


def test_remap_launch_timeline_rekeys_and_keeps_collisions_apart():
    from web.field.final_label_remap import FinalLabels, remap_launch_timeline
    fl = FinalLabels(_final_frames(), 10.0, {"254": "blue", "9023": "blue"})
    st = lambda x: {"action": "shooting", "x": x, "y": 4.0, "alliance": "blue"}
    tl = [(2.4, {"B3": st(3.0), "254": st(3.3), "B1": st(1.0)})]
    out, moved = remap_launch_timeline(tl, [12.4], fl)
    t, states = out[0]
    assert t == 2.4
    # B3 sits on the 254 row and takes "254"; the live "254" track 0.3 m away (a
    # duplicate) has no free key left, so it is dropped, not written over B3's state
    assert states["254"]["x"] == 3.0 and states["9023"]["x"] == 1.0
    assert set(states) == {"254", "9023"} and moved == 2


# --- stream floor: "a robot can't shoot downward" (knob airborne_stream_floor) ---

def _qm102_column_case(stream_floor: bool, ring=True):
    """2026cur qm102 auto, main view: 254's volley rises as a column from its
    hopper (v~415) past 9023's box (v 308-342, farther back = higher in the
    image). A ball first picked up mid-air at (267, 244) is traced back alone to
    9023's box; 254 has only a low projected fallback box. 9023 also has the
    launch detector's SHOOT state (the column passes it)."""
    from collections import deque
    from web.field.airborne_ball_tracker import _BallTrack
    L, W = 16.54, 8.07
    tr = AirborneBallTracker((L, W), [ViewSpec("main", _make_side_cal(L, W))],
                             cfg=AirborneTrackerConfig(stream_floor=stream_floor), alliance_zone_x=4.03)
    tr._hopper_regions = {}
    tr._last_launch_states = {"9023": {"shoot_score": 0.9}}
    robots = [{"key": "9023", "alliance": "blue", "x": 0.05, "y": 6.1, "box": [115, 308, 237, 342]},
              {"key": "254", "alliance": "blue", "x": 2.3, "y": 1.5, "box": [185, 495, 248, 530]}]
    t0 = 12.40
    if ring:   # the column's earlier rising balls (stored ball tracks: v 415 -> 280)
        tr._rising["main"] = deque([(t0 - 0.25, 240, 415), (t0 - 0.20, 242, 385), (t0 - 0.15, 244, 350),
                                    (t0 - 0.10, 246, 315), (t0 - 0.05, 250, 280)])
    ball = _BallTrack(track_id=1, view="main", u=269, v=220, g_px=700.0, hits=3,
                      points=[(t0, 267, 244), (t0 + 1 / 60, 268, 232), (t0 + 2 / 60, 269, 220)])
    tr._attribute_track_origin(ball, tr.views["main"], robots)
    return ball.origin_robot


def test_stream_floor_gives_the_mid_air_fragment_to_the_robot_below():
    assert _qm102_column_case(stream_floor=False) == "9023"     # the bug, knob off
    assert _qm102_column_case(stream_floor=True) == "254"


def test_stream_floor_without_a_stream_below_changes_nothing():
    # no rising balls below the fragment: 9023 is still the best (only) explanation
    assert _qm102_column_case(stream_floor=True, ring=False) == "9023"


def test_stream_floor_ignores_rising_balls_off_the_ball_path():
    """Another robot's column 150 px to the side is outside the corridor."""
    from collections import deque
    from web.field.airborne_ball_tracker import _BallTrack
    L, W = 16.54, 8.07
    tr = AirborneBallTracker((L, W), [ViewSpec("main", _make_side_cal(L, W))],
                             cfg=AirborneTrackerConfig(stream_floor=True), alliance_zone_x=4.03)
    tr._rising["main"] = deque([(12.2, 420, 415), (12.25, 420, 350), (12.3, 421, 300)])
    assert tr._stream_floor("main", 12.4, 267, 244, 60.0, -730.0) == (267, 244)
    tr._rising["main"].extend([(12.3, 250, 280), (12.32, 246, 315)])
    assert tr._stream_floor("main", 12.4, 267, 244, 60.0, -730.0) == (246, 315)


# --- hidden-shooter hub rule (knob airborne_hidden_shooter) ---

def _hub_case(hidden_shooter: bool, first=(330, 190), mate_xy=(4.3, 2.6)):
    """Side camera; 254 parks 1.3 m behind the blue hub (its ground point is in
    the hub's shadow, projected box top v~298 under the hub's top edge v~236).
    A ball is first picked up over the hub (the hub hid the rest of its rise).
    A teammate sits in front of the hub, visible."""
    from web.field.airborne_ball_tracker import _BallTrack
    from web.field.occlusion import Prism
    L, W = 16.54, 8.07

    def hexa(cx, cy, r=0.6):
        return np.array([[cx + r * math.cos(a), cy + r * math.sin(a)]
                         for a in np.linspace(0, 2 * math.pi, 7)[:-1]])

    prisms = [Prism(hexa(4.62, W / 2), 1.3), Prism(hexa(L - 4.62, W / 2), 1.3)]
    tr = AirborneBallTracker((L, W), [ViewSpec("main", _make_side_cal(L, W))],
                             cfg=AirborneTrackerConfig(hidden_shooter=hidden_shooter),
                             prisms=prisms, alliance_zone_x=4.03)
    robots = [{"key": "254", "alliance": "blue", "x": 4.18, "y": 5.26, "box": None},
              {"key": "9023", "alliance": "blue", "x": mate_xy[0], "y": mate_xy[1], "box": None}]
    u, v = first
    t0 = 12.40
    ball = _BallTrack(track_id=1, view="main", u=u + 2, v=v - 16, g_px=700.0, hits=3,
                      points=[(t0, u, v), (t0 + 1 / 60, u + 1, v - 8), (t0 + 2 / 60, u + 2, v - 16)])
    tr._attribute_track_origin(ball, tr.views["main"], robots)
    return tr, ball


def test_hub_rule_geometry_hidden_robot_and_hub_top_edge():
    tr, _ = _hub_case(True)
    assert tr._hub_hidden("main", "blue", 4.18, 5.26)          # behind the hub
    assert not tr._hub_hidden("main", "blue", 4.3, 2.6)        # in front of it
    assert not tr._hub_hidden("main", "red", 4.18, 5.26)       # not behind its own hub
    top = tr._hub_top_v("main", "blue", 330)
    assert top is not None and 225 < top < 245
    assert tr._hub_top_v("main", "blue", 700) is None          # not over the hub


def test_hub_rule_credits_a_ball_rising_over_the_hub_to_the_robot_behind_it():
    _, off = _hub_case(False)
    assert off.origin_robot is None          # the bug: hopper rejection, no one credited
    tr, on = _hub_case(True)
    assert on.origin_robot == "254" and on.origin_alliance == "blue"
    assert on.origin_hidden == ["254"]
    assert on.origin_cost >= tr.cfg.hidden_shooter_penalty
    assert tr.hidden_stats == {"cands": 1, "won": 1}


def test_hub_rule_leaves_a_ball_seen_low_over_a_visible_robot_alone():
    """First point well below the hub's top edge: the hub can't have hidden its
    rise, so the rule does not apply and the result is the knob-off result."""
    first = (95, 360)
    _, off = _hub_case(False, first=first, mate_xy=(2.6, 2.4))
    tr, on = _hub_case(True, first=first, mate_xy=(2.6, 2.4))
    assert on.origin_robot == off.origin_robot
    assert on.origin_hidden == [] and tr.hidden_stats["cands"] == 0


def test_hub_rule_event_and_summary_export():
    tr, ball = _hub_case(True)
    ball.hub_bound = True
    t0 = ball.points[0][0]
    ball.points += [(t0 + k / 60, 330 + k, 190 - 8 * k) for k in range(3, 7)]   # rise 48 px
    ball.hits = 7
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "254"
    d = ev.to_dict()
    assert d["hidden"] == ["254"]
    assert CountedBallEvent.from_dict(d).hidden == ["254"]
    assert tr.summary()["hidden_shooter"] == {"cands": 1, "won": 1}
    assert "hidden" not in CountedBallEvent(1, 0.0, 0.1, "main", "shooting", "blue", "x",
                                            False, True, 0.5).to_dict()


# --- volley mates (diagnostics only): same-instant same-robot tracks dropped as fragments ---

def _volley_tracker():
    L, W = 16.54, 8.07
    tr = AirborneBallTracker((L, W), [ViewSpec("main", _make_side_cal(L, W))],
                             cfg=AirborneTrackerConfig(), alliance_zone_x=4.03)
    tr._hopper_regions = {}
    return tr


def _launch(tid, t0, u, v, robot="254"):
    from web.field.airborne_ball_tracker import _BallTrack
    pts = [(t0 + k / 60, u + k, v - 8 * k) for k in range(7)]
    return _BallTrack(track_id=tid, view="main", u=pts[-1][1], v=pts[-1][2], g_px=700.0,
                      hits=7, points=pts, obs=list(pts), origin_robot=robot,
                      origin_alliance="blue", origin_kind="shooting", hub_bound=True)


def test_volley_mates_are_recorded_without_changing_emission():
    tr = _volley_tracker()
    vs = tr.views["main"]
    bd = tr.cfg.ball_diam_m * tr._view_px_per_m.get("main", tr.cfg.default_px_per_m)
    first = tr._finalize_track(_launch(1, 12.0, 300, 400), vs)
    assert first is not None
    # same instant, same robot: one ball 2 diameters to the side, one fragment 0.3 away
    assert tr._finalize_track(_launch(2, 12.01, 300 + 2 * bd, 400), vs) is None
    assert tr._finalize_track(_launch(3, 12.02, 300, 400 + 0.3 * bd), vs) is None
    # another robot at the same instant, and the same robot 0.1 s later: emitted as before
    assert tr._finalize_track(_launch(4, 12.01, 500, 400, robot="9023"), vs) is not None
    assert tr._finalize_track(_launch(5, 12.10, 300 + 2 * bd, 400), vs) is not None
    assert len(tr.events) == 3
    assert (first.volley, first.frag) == (1, 1)
    assert first.volley_sep_bd == pytest.approx(2.0, abs=0.01)
    assert first.multiplicity == 1
    d = first.to_dict()
    assert (d["volley"], d["volley_sep_bd"], d["frag"]) == (1, 2.0, 1)
    back = CountedBallEvent.from_dict(d)
    assert (back.volley, back.volley_sep_bd, back.frag) == (1, 2.0, 1)
    # untouched events keep the old shape; old dicts read back as zero
    plain = tr.events[2].to_dict()
    assert not {"volley", "volley_sep_bd", "frag"} & set(plain)
    old = CountedBallEvent.from_dict(plain)
    assert (old.volley, old.volley_sep_bd, old.frag) == (0, 0.0, 0)
    s = tr.summary()
    assert s["total_events"] == 3 and s["events"][0]["volley"] == 1


def test_volley_threshold_is_configurable():
    tr = _volley_tracker()
    tr.cfg.volley_min_sep_bd = 3.0
    vs = tr.views["main"]
    bd = tr.cfg.ball_diam_m * tr._view_px_per_m.get("main", tr.cfg.default_px_per_m)
    first = tr._finalize_track(_launch(1, 12.0, 300, 400), vs)
    tr._finalize_track(_launch(2, 12.01, 300 + 2 * bd, 400), vs)
    assert (first.volley, first.frag) == (0, 1)
