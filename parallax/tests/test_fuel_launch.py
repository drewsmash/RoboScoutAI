"""Unit tests for web.field.fuel_launch (shooting & passing detection)."""
from __future__ import annotations

import cv2
import numpy as np

from web.field.calibration import CameraCalibration
from web.field.floor_fuel import ViewSpec
from web.field.fuel_launch import (
    FuelLaunchConfig,
    FuelLaunchDetector,
    extract_field_tracklets,
    extract_volleys,
    is_duplicate_frame,
    pick_motion_prev,
)


def _make_side_cal(L: float = 16.54, W: float = 8.07) -> CameraCalibration:
    """Simple elevated side broadcast pinhole camera looking from y=-6 m toward +y."""
    w, h = 1280, 720
    K = np.array([[900.0, 0.0, w / 2.0], [0.0, 900.0, h / 2.0], [0.0, 0.0, 1.0]], float)
    D = np.zeros(5, float)
    # Camera at (L/2, -6.0, 3.5) looking slightly down at (L/2, 4.0, 0.5)
    cam_pos = np.array([L / 2.0, -6.0, 3.5], float)
    target = np.array([L / 2.0, 4.0, 0.5], float)
    z_axis = target - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    rvec, _ = cv2.Rodrigues(R)
    tvec = (-R @ cam_pos).reshape(3, 1)
    return CameraCalibration(
        K=K, D=D, rvec=rvec, tvec=tvec, image_size=(w, h),
        field_season="2026-rebuilt-welded", mode="pinhole",
    )


def _weave_fields(f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
    out = f0.copy()
    out[1::2] = f1[1::2]
    return out


def test_extract_field_tracklets_detects_upward_arc_and_ignores_static_floor():
    cfg = FuelLaunchConfig()
    bg = np.full((360, 640, 3), 50, np.uint8)
    f0 = bg.copy()
    f1 = bg.copy()
    # Static yellow floor ball at bottom (must be ignored)
    cv2.circle(f0, (120, 300), 8, (20, 220, 240), -1)
    cv2.circle(f1, (120, 300), 8, (20, 220, 240), -1)
    # Launched yellow ball moving steeply UP and RIGHT between f0 -> f1
    cv2.circle(f0, (300, 210), 8, (20, 220, 240), -1)
    cv2.circle(f1, (312, 188), 8, (20, 220, 240), -1)

    woven = _weave_fields(f0, f1)
    tracklets, dt = extract_field_tracklets(woven, cfg)
    assert abs(dt - 1.0 / 60.0) < 1e-4
    assert len(tracklets) == 1
    u0, v0, du, dv = tracklets[0]
    assert abs(u0 - 300) < 4 and abs(v0 - 210) < 4
    assert du > 6 and dv < -12


def test_detector_classifies_shooting_vs_passing_and_extracts_volleys():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    w, h = cal.image_size
    cfg = FuelLaunchConfig(smooth_window_s=0.4, shoot_thresh=0.4, pass_thresh=0.4)
    det = FuelLaunchDetector((L, W), [ViewSpec("main", cal)], cfg=cfg, alliance_zone_x=4.03)

    # Blue robot A in own alliance zone (x=2.5, y=4.0) -> SHOOTING toward blue hub (x=4.62)
    # Blue robot B in neutral zone (x=9.5, y=4.0) -> PASSING back toward blue wall (x=2.2)
    uA, vA = cal.field_to_image((2.5, 4.0, 0.35))
    uB, vB = cal.field_to_image((9.5, 4.0, 0.35))
    boxA = [uA - 35, vA - 35, uA + 35, vA + 35]
    boxB = [uB - 35, vB - 35, uB + 35, vB + 35]

    timeline = []
    for i in range(6):
        t = i * 0.1
        f0 = np.full((h, w, 3), 45, np.uint8)
        f1 = np.full((h, w, 3), 45, np.uint8)
        # Robot A launches UP & RIGHT (toward blue hub at x=4.62)
        cv2.circle(f0, (int(uA + 8), int(vA - 60)), 7, (20, 225, 240), -1)
        cv2.circle(f1, (int(uA + 22), int(vA - 86)), 7, (20, 225, 240), -1)
        # Robot B launches UP & LEFT (passing back toward blue alliance zone)
        cv2.circle(f0, (int(uB - 8), int(vB - 60)), 7, (20, 225, 240), -1)
        cv2.circle(f1, (int(uB - 24), int(vB - 84)), 7, (20, 225, 240), -1)

        woven = _weave_fields(f0, f1)
        robots = {
            "main": [
                {"key": "3128", "alliance": "blue", "x": 2.5, "y": 4.0, "box": boxA},
                {"key": "6773", "alliance": "blue", "x": 9.5, "y": 4.0, "box": boxB},
            ]
        }
        st = det.update(t, {"main": woven}, robots)
        timeline.append((t, st))

    assert timeline[-1][1]["3128"]["action"] == "shooting"
    assert timeline[-1][1]["6773"]["action"] == "passing"

    volleys = extract_volleys(timeline, min_volley_s=0.3)
    by_r = {v["robot"]: v["action"] for v in volleys}
    assert by_r == {"3128": "shooting", "6773": "passing"}


def test_radar_and_hud_lookup_render_launches(tmp_path):
    from web.field.floor_fuel import save_floor_fuel
    from web.field.radar import Radar, RadarTrack
    from web.hud_render import _load_floor_fuel_lookup

    L, W = 16.54, 8.07
    radar = Radar(L, W, px_per_m=30)
    tracks = [
        RadarTrack(pos=(2.5, 4.0), alliance="blue", team="3128"),
        RadarTrack(pos=(9.5, 4.0), alliance="blue", team="6773"),
    ]
    launches = [
        {"robot": "3128", "alliance": "blue", "x": 2.5, "y": 4.0, "action": "shooting", "target": [4.62, 4.03]},
        {"robot": "6773", "alliance": "blue", "x": 9.5, "y": 4.0, "action": "passing", "target": [2.2, 4.0]},
    ]
    base_img = radar.render(tracks)
    launch_img = radar.render(tracks, launches=launches)
    assert launch_img.shape == base_img.shape
    assert not np.array_equal(base_img, launch_img)

    doc = {
        "version": 1,
        "grid": {"nx": 10, "ny": 5, "cell_m": 1.65, "density_scale": 255},
        "volleys": [],
        "frames": [
            {"frame_num": 120, "cells": [[2, 2, 180, 255]], "clusters": [], "pieces": [], "launches": launches},
        ],
    }
    save_floor_fuel(tmp_path / "floor_fuel.json.gz", doc)
    lookup = _load_floor_fuel_lookup(tmp_path)
    assert lookup is not None
    hit = lookup(135)
    assert hit is not None
    assert len(hit["launches"]) == 2
    assert hit["launches"][0]["action"] == "shooting"


def test_scouting_metric_uses_visual_passing_and_shooting_volleys():
    from web.scouting.export import match_row
    from web.scouting.metrics.floor_fuel import FloorFuelMetric
    from web.scouting.model import MatchData, Sample, TeamMatch

    # Two blue teammates (2102, 3128) both spend shift 1 (blue inactive) in the neutral zone.
    # Visual volleys show 3128 did all the passing (8.0 s) while 2102 only shot later (6.0 s).
    frames = [
        {
            "frame_num": 600 + i * 30, "t_match": t, "period": "teleop", "remaining": rem,
            "zones": {
                "blue_alliance": {"mass": bm, "clear_frac": 0.6, "sparse_frac": 0.3, "dense_frac": 0.1, "piece_count": 20},
                "neutral": {"mass": 2.5, "clear_frac": 0.5, "sparse_frac": 0.45, "dense_frac": 0.05, "piece_count": 25},
                "red_alliance": {"mass": 1.0, "clear_frac": 0.7, "sparse_frac": 0.25, "dense_frac": 0.05, "piece_count": 10},
            },
            "clusters": [], "pieces": [], "cells": [[8, 16, 180, 255]],
        }
        for i, (t, rem, bm) in enumerate([(32.0, 128.0, 1.0), (38.0, 122.0, 1.5), (46.0, 114.0, 2.3), (53.0, 107.0, 3.0)])
    ]
    volleys = [
        {"robot": "3128", "alliance": "blue", "action": "passing", "t_start": 35.0, "t_end": 43.0, "duration_s": 8.0, "mean_score": 0.9, "mean_pos": [8.0, 4.0], "target": [2.2, 4.0]},
        {"robot": "2102", "alliance": "blue", "action": "shooting", "t_start": 65.0, "t_end": 71.0, "duration_s": 6.0, "mean_score": 1.1, "mean_pos": [2.5, 4.0], "target": [4.62, 4.03]},
    ]
    samples = [Sample(600 + int(i) * 30, float(t), "teleop", 160.0 - float(t), 8.0, 4.0, 8.0, 4.0, 1.0)
               for i, t in enumerate(np.arange(32.0, 52.0, 1.0))]
    md = MatchData(
        event_key="2026cur", match_key="2026cur_qm1", comp_level="qm",
        match_number=1, set_number=1, year=2026, replay_id="r1",
        replay_created_at=None, legacy_labels=False,
        alliances={"blue": [2102, 3128, None], "red": [None, None, None]},
        hub_auto={"blue": 50, "red": 20}, frame_period_s=0.2,
        teams={
            2102: TeamMatch(team=2102, alliance="blue", station=1, samples=samples),
            3128: TeamMatch(team=3128, alliance="blue", station=2, samples=samples),
        },
        floor_fuel={"version": 1, "sample_hz": 2.0, "grid": {"nx": 66, "ny": 32, "cell_m": 0.25, "density_scale": 255}, "volleys": volleys, "frames": frames},
    )
    res = FloorFuelMetric().compute([md], {"min_matches": 1})
    assert res["teams"]["3128"]["passing_s_per_match"] == 8.0
    assert res["teams"]["3128"]["feeding_inflow_m2_per_match"] == 2.0  # full inflow attributed via visual passing
    assert res["teams"]["2102"]["shooting_s_per_match"] == 6.0
    assert res["teams"]["2102"]["passing_s_per_match"] == 0.0

    row = match_row(md, timeline=None, paths=False)
    assert len(row["floor_fuel"]["volleys"]) == 2


def test_detector_suppresses_opponent_zone_defender_and_loads_net_cleanly():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    w, h = cal.image_size
    cfg = FuelLaunchConfig(use_net=False, smooth_window_s=0.4, shoot_thresh=0.4, pass_thresh=0.4)
    det = FuelLaunchDetector((L, W), [ViewSpec("main", cal)], cfg=cfg, alliance_zone_x=4.03)

    # Blue shooter at (2.5, 4.0) firing right into blue hub; Red defender right beside it at (2.0, 4.2)
    uS, vS = cal.field_to_image((2.5, 4.0, 0.35))
    uD, vD = cal.field_to_image((2.0, 4.2, 0.35))
    boxS = [uS - 30, vS - 30, uS + 30, vS + 30]
    boxD = [uD - 30, vD - 30, uD + 30, vD + 30]
    for i in range(4):
        f0 = np.full((h, w, 3), 45, np.uint8)
        f1 = np.full((h, w, 3), 45, np.uint8)
        cv2.circle(f0, (int(uS + 6), int(vS - 55)), 9, (20, 225, 240), -1)
        cv2.circle(f1, (int(uS + 20), int(vS - 82)), 9, (20, 225, 240), -1)
        cv2.circle(f0, (int(uS + 16), int(vS - 75)), 9, (20, 225, 240), -1)
        cv2.circle(f1, (int(uS + 32), int(vS - 102)), 9, (20, 225, 240), -1)
        st = det.update(i * 0.1, {"main": _weave_fields(f0, f1)}, {"main": [
            {"key": "3128", "alliance": "blue", "x": 2.5, "y": 4.0, "box": boxS},
            {"key": "7539", "alliance": "red", "x": 2.0, "y": 4.2, "box": boxD},
        ]})
    assert st["3128"]["action"] == "shooting"
    assert st["7539"]["action"] == "idle"


def test_yolo_piece_detector_projects_and_merges_with_mock_model():
    from types import SimpleNamespace
    import torch
    from web.field.yolo_piece_detector import YOLOPieceConfig, YOLOPieceDetector

    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    u1, v1 = cal.field_to_image((6.0, 4.0, 0.075))
    u2, v2 = cal.field_to_image((9.0, 4.0, 0.075))

    class _MockBoxes:
        xyxy = torch.tensor([[u1 - 8, v1 - 8, u1 + 8, v1 + 8], [u2 - 8, v2 - 8, u2 + 8, v2 + 8]], dtype=torch.float32)
        conf = torch.tensor([0.92, 0.85], dtype=torch.float32)
        def __len__(self): return 2

    class _MockYOLO:
        def predict(self, imgs, **_kw):
            return [SimpleNamespace(boxes=_MockBoxes()) for _ in imgs]

    det = YOLOPieceDetector((L, W), [ViewSpec("main", cal)], cfg=YOLOPieceConfig(), model=_MockYOLO())
    img = np.zeros((cal.image_size[1], cal.image_size[0], 3), np.uint8)
    pts, _ = det.detect({"main": img})
    assert len(pts) == 2
    xs = sorted(p[0] for p in pts)
    assert abs(xs[0] - 6.0) < 0.15 and abs(xs[1] - 9.0) < 0.15


def test_progressive_60p_detection_and_clip_builder():
    from web.field.fuel_launch import is_interlaced_frame
    from web.field.fuel_launch_net import build_launch_clip

    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    w, h = cal.image_size

    # Verify interlaced vs progressive frame discriminator
    f_prev = np.full((360, 640, 3), 50, np.uint8)
    f_curr = np.full((360, 640, 3), 50, np.uint8)
    cv2.circle(f_prev, (300, 210), 12, (20, 220, 240), -1)
    cv2.circle(f_curr, (320, 180), 12, (20, 220, 240), -1)
    assert is_interlaced_frame(_weave_fields(f_prev, f_curr)) is True
    assert is_interlaced_frame(f_curr) is False

    # Verify progressive LaunchDetector uses prev_view_frames instead of identical scanlines
    cfg = FuelLaunchConfig(use_net=False, smooth_window_s=0.4, shoot_thresh=0.4, pass_thresh=0.4)
    det = FuelLaunchDetector((L, W), [ViewSpec("main", cal)], cfg=cfg, alliance_zone_x=4.03)
    uA, vA = cal.field_to_image((2.5, 4.0, 0.35))
    boxA = [uA - 35, vA - 35, uA + 35, vA + 35]

    clips_frames, clips_prev, clips_boxes = [], [], []
    for i in range(5):
        t = i * 0.1
        f0 = np.full((h, w, 3), 45, np.uint8)
        f1 = np.full((h, w, 3), 45, np.uint8)
        cv2.circle(f0, (int(uA + 8), int(vA - 60)), 7, (20, 225, 240), -1)
        cv2.circle(f1, (int(uA + 22), int(vA - 86)), 7, (20, 225, 240), -1)
        st = det.update(
            t, {"main": f1},
            {"main": [{"key": "3128", "alliance": "blue", "x": 2.5, "y": 4.0, "box": boxA}]},
            prev_view_frames={"main": f0}, prev_dt_s=1.0 / 60.0,
        )
        clips_frames.append(f1)
        clips_prev.append(f0)
        clips_boxes.append(boxA)

    assert st["3128"]["action"] == "shooting"

    # Progressive build_launch_clip must produce strong non-zero yellow motion channels when prev_frames_bgr is given
    clip_prog = build_launch_clip(clips_frames, clips_boxes, dx_tgt=100.0, prev_frames_bgr=clips_prev)
    clip_no_prev = build_launch_clip(clips_frames, clips_boxes, dx_tgt=100.0)
    assert clip_prog.shape == (18, 96, 96)
    # Channels 0..4 (ball in prev only) and 5..9 (ball in curr only) should vastly exceed scanline fringe
    assert int(clip_prog[:5].sum()) > 5000
    assert int(clip_prog[5:10].sum()) > 5000
    assert int(clip_prog[:10].sum()) > 5 * int(clip_no_prev[:10].sum())


def test_duplicate_frame_ignores_animated_overlay_and_picks_fi_minus_2():
    """30p-in-60p broadcast: fi-1 repeats fi's camera image while the scoreboard
    overlay animates; the launch detector must diff fi against fi-2 instead."""
    rng = np.random.default_rng(0)
    base = rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8)
    prev2 = base.copy()                         # the previous distinct camera frame
    cur = base.copy()
    cv2.circle(cur, (400, 300), 12, (0, 220, 230), -1)       # balls moved since fi-2
    cv2.circle(cur, (700, 260), 12, (0, 220, 230), -1)
    cur[200:420, 900:1100] = rng.integers(0, 255, (220, 200, 3), dtype=np.uint8)  # a robot moved
    prev1 = cur.copy()                          # H.264 copy of cur ...
    prev1[20:84, 600:648] = 255 - prev1[20:84, 600:648]       # ... except a ticking clock digit
    prev1 = cv2.add(prev1, 2)                   # + re-encode noise
    assert is_duplicate_frame(prev1, cur)       # max < 90 calls this a real step
    assert not is_duplicate_frame(prev2, cur)
    assert pick_motion_prev(cur, prev1, prev2) is prev2
    assert pick_motion_prev(cur, prev2, None) is prev2       # a real fi-1 is kept
    assert pick_motion_prev(cur, prev1, None) is prev1       # nothing better: keep fi-1
    assert pick_motion_prev(cur, None, None) is None
    # fi-2 may be handed over as a function: called only when fi-1 does not do
    asked = []
    lazy2 = lambda: asked.append(1) or prev2
    assert pick_motion_prev(cur, prev2, lazy2) is prev2 and not asked
    assert pick_motion_prev(cur, prev1, lazy2) is prev2 and asked == [1]
    assert pick_motion_prev(cur, prev1, lambda: None) is prev1


def _striped_scene(dx: int = 0) -> np.ndarray:
    """Progressive frame: a patch of 1-px horizontal stripes (bleacher slats / striped
    tape at scan-line pitch, static) and a yellow ball that moves by ``dx``."""
    f = np.full((360, 640, 3), 60, np.uint8)
    f[200:212:2, 40:100] = 230                       # static texture at line pitch
    cv2.circle(f, (300 + dx, 120), 10, (20, 220, 240), -1)
    return f


def test_static_line_pitch_texture_is_not_interlacing():
    from web.field.fuel_launch import interlace_vote, is_interlaced_frame
    prev, cur = _striped_scene(0), _striped_scene(14)
    assert is_interlaced_frame(cur) is True             # the old single-frame test is fooled
    assert is_interlaced_frame(cur, prev_bgr=prev) is False
    assert interlace_vote(cur, prev) is False
    assert interlace_vote(cur, cur.copy()) is None      # nothing moved: no opinion


def test_woven_fields_still_read_interlaced_with_a_previous_frame():
    from web.field.fuel_launch import interlace_vote, is_interlaced_frame
    f_a, f_b, f_c = (np.full((360, 640, 3), 50, np.uint8) for _ in range(3))
    for f, (x, y) in zip((f_a, f_b, f_c), ((280, 230), (300, 210), (320, 190))):
        cv2.rectangle(f, (x, y), (x + 40, y + 40), (20, 220, 240), -1)
    prev, cur = _weave_fields(f_a, f_b), _weave_fields(f_b, f_c)
    assert is_interlaced_frame(cur, prev_bgr=prev) is True
    assert interlace_vote(cur, prev) is True


def test_field_tracklets_use_the_frame_pair_on_striped_progressive_video():
    cfg = FuelLaunchConfig()
    prev, cur = _striped_scene(0), _striped_scene(14)
    _, dt = extract_field_tracklets(cur, cfg, prev_bgr=prev, dt_prev_s=1.0 / 30.0)
    assert abs(dt - 1.0 / 30.0) < 1e-9                  # progressive pair, not in-frame fields (1/60)
