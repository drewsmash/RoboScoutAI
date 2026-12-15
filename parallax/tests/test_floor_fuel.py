"""Unit tests for web.field.floor_fuel."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from web.field.calibration import CameraCalibration
from web.field.floor_fuel import (
    FloorFuelConfig,
    FloorFuelTracker,
    ViewSpec,
    _ray_hits_prism_3d,
    decode_grid,
    load_floor_fuel,
    save_floor_fuel,
    score_yellow_fuel,
)
from web.field.occlusion import Prism


def _make_topdown_cal(L: float = 16.54, W: float = 8.07,
                      px_per_m: float = 40.0) -> CameraCalibration:
    """Synthetic overhead pinhole camera directly above field centre."""
    w = int(round(L * px_per_m))
    h = int(round(W * px_per_m))
    f = 1000.0
    z_cam = f / px_per_m  # so 1 m on z=0 projects to px_per_m px
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], float)
    D = np.zeros(5, float)
    # Camera looking straight down (-Z world = +Z cam), +X right, -Y down
    R = np.array([[1.0, 0.0, 0.0],
                  [0.0, -1.0, 0.0],
                  [0.0, 0.0, -1.0]], float)
    rvec, _ = cv2.Rodrigues(R)
    cam_pos = np.array([L / 2.0, W / 2.0, z_cam], float)
    tvec = (-R @ cam_pos).reshape(3, 1)
    return CameraCalibration(
        K=K, D=D, rvec=rvec, tvec=tvec, image_size=(w, h),
        field_season="2026-rebuilt-welded", mode="pinhole",
    )


def _draw_fuel_spot(img: np.ndarray, cal: CameraCalibration, x: float, y: float,
                    radius_m: float = 0.4, bgr=(20, 230, 240)) -> None:
    u, v = cal.field_to_image((x, y, 0.075))
    u2, _ = cal.field_to_image((x + radius_m, y, 0.075))
    r_px = max(2, int(round(abs(u2 - u))))
    cv2.circle(img, (int(round(u)), int(round(v))), r_px, bgr, -1)


def test_score_yellow_fuel_separates_yellow_from_carpet_red_blue():
    img = np.zeros((40, 40, 3), np.uint8)
    img[0:20, 0:20] = (120, 120, 120)   # grey carpet
    img[0:20, 20:40] = (20, 220, 240)   # neon yellow fuel (BGR)
    img[20:40, 0:20] = (20, 20, 210)    # red bumper
    img[20:40, 20:40] = (210, 80, 20)   # blue bumper
    p = score_yellow_fuel(img, FloorFuelConfig())
    assert p[5, 5] < 0.05
    assert p[5, 30] > 0.9
    assert p[30, 5] < 0.05
    assert p[30, 30] < 0.05


def test_ray_hits_prism_3d_blocks_behind_not_in_front():
    poly = np.array([[4.0, 3.0], [5.0, 3.0], [5.0, 5.0], [4.0, 5.0]])
    cam = np.array([4.5, -4.0, 3.5])
    targets = np.array([
        [4.5, 1.5, 0.075],   # in front of hub -> clear
        [4.5, 6.0, 0.075],   # directly behind hub -> blocked
        [8.0, 6.0, 0.075],   # off to the side -> clear
    ])
    hit = _ray_hits_prism_3d(cam, targets, poly, z_bottom=0.0, z_top=2.0)
    assert hit.tolist() == [False, True, False]


def test_burst_rejection_kills_single_frame_airborne_ball():
    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig(burst_frames=3, burst_quantile=0.0, ema_tau_s=0.0,
                          grazing_exp=0.0)
    tracker = FloorFuelTracker((L, W), [ViewSpec("main", cal)], config=cfg)

    carpet = np.full((h, w, 3), 120, np.uint8)
    # Stationary pile at (8.0, 4.0) present in all 3 frames
    f1 = carpet.copy(); _draw_fuel_spot(f1, cal, 8.0, 4.0, 0.45)
    # Airborne flash at (3.0, 4.0) present ONLY in frame 2
    f2 = f1.copy(); _draw_fuel_spot(f2, cal, 3.0, 4.0, 0.45)
    f3 = f1.copy()

    tracker.push_frame({"main": f1})
    tracker.push_frame({"main": f2})
    snap = tracker.update(3, 0.5, {"main": f3}, force_emit=True)

    d, _ = decode_grid(snap, tracker.nx, tracker.ny)
    ix_pile, iy_pile = int(8.0 / cfg.cell_m), int(4.0 / cfg.cell_m)
    ix_air, iy_air = int(3.0 / cfg.cell_m), int(4.0 / cfg.cell_m)
    assert d[iy_pile, ix_pile] > 0.7
    assert d[iy_air, ix_air] < 0.05
    assert len(snap["clusters"]) == 1
    assert abs(snap["clusters"][0]["cx"] - 8.0) < 0.3


def test_occlusion_holds_density_and_decays_confidence():
    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig(burst_frames=1, ema_tau_s=0.0, grazing_exp=0.0,
                          occluded_conf_tau_s=4.0)
    tracker = FloorFuelTracker((L, W), [ViewSpec("main", cal)], config=cfg)

    # Frame 0: visible pile at (8.0, 4.0)
    f0 = np.full((h, w, 3), 120, np.uint8)
    _draw_fuel_spot(f0, cal, 8.0, 4.0, 0.45)
    snap0 = tracker.update(0, 0.0, {"main": f0}, force_emit=True)
    ix, iy = int(8.0 / cfg.cell_m), int(4.0 / cfg.cell_m)
    d0, c0 = decode_grid(snap0, tracker.nx, tracker.ny)
    assert d0[iy, ix] > 0.7
    assert c0[iy, ix] > 0.95

    # Frame 1 (4 s later): robot box covers the pile completely (empty pixels underneath)
    u, v = cal.field_to_image((8.0, 4.0, 0.075))
    robot_box = [u - 50, v - 50, u + 50, v + 50]
    blank = np.full((h, w, 3), 120, np.uint8)
    snap1 = tracker.update(40, 4.0, {"main": blank},
                           robot_boxes={"main": [robot_box]}, force_emit=True)
    d1, c1 = decode_grid(snap1, tracker.nx, tracker.ny)
    # Density held, confidence decayed to ~exp(-1) ~= 0.37
    assert abs(d1[iy, ix] - d0[iy, ix]) < 0.02
    assert 0.25 < c1[iy, ix] < 0.50


def test_save_load_roundtrip_and_cluster_id_tracking(tmp_path: Path):
    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig(burst_frames=1, ema_tau_s=0.0, grazing_exp=0.0)
    tracker = FloorFuelTracker((L, W), [ViewSpec("main", cal)], config=cfg)

    frames = []
    for i, x in enumerate([8.0, 8.2]):
        img = np.full((h, w, 3), 120, np.uint8)
        _draw_fuel_spot(img, cal, x, 4.0, 0.45)
        frames.append(tracker.update(i * 30, i * 0.5, {"main": img}, force_emit=True))

    assert frames[0]["clusters"][0]["id"] == frames[1]["clusters"][0]["id"]

    doc = tracker.build_document(frames)
    out = save_floor_fuel(tmp_path / "floor_fuel.json.gz", doc)
    loaded = load_floor_fuel(out)
    assert loaded["version"] == 1
    assert len(loaded["frames"]) == 2
    assert loaded["frames"][0]["zones"]["neutral"]["mass"] > 0.2


def test_radar_floor_fuel_overlay_and_hud_lookup(tmp_path: Path):
    from web.field.field_model import FieldModel
    from web.field.radar import Radar, RadarTrack
    from web.hud_render import _load_floor_fuel_lookup

    fm = FieldModel.load("2026-rebuilt-welded")
    radar = Radar(fm.length_m, fm.width_m, px_per_m=30, field_model=fm)
    tracks = [RadarTrack(pos=(4.0, 4.0), alliance="blue", team="2102")]

    # Without floor_fuel, base behavior is untouched
    plain = radar.render(tracks)
    assert plain.shape == (radar.h, radar.w, 3)

    # With floor_fuel, heatmap + cluster renders cleanly on neutralized base
    d = np.zeros((33, 67), np.float32)
    d[14:19, 30:36] = 0.85
    with_fuel = radar.render(tracks, floor_fuel={
        "density": d,
        "clusters": [{"contour_m": [[7.5, 3.5], [9.0, 3.5], [9.0, 4.5], [7.5, 4.5]]}],
    })
    assert with_fuel.shape == plain.shape
    assert not np.array_equal(plain, with_fuel)

    # hud_render sidecar lookup
    assert _load_floor_fuel_lookup(tmp_path) is None
    save_floor_fuel(tmp_path / "floor_fuel.json.gz", {
        "version": 1,
        "grid": {"nx": 67, "ny": 33, "density_scale": 255},
        "frames": [
            {"frame_num": 100, "cells": [[32, 16, 200, 255]], "clusters": []},
            {"frame_num": 130, "cells": [[33, 16, 240, 255]], "clusters": []},
        ],
    })
    lookup = _load_floor_fuel_lookup(tmp_path)
    assert lookup is not None
    hit0 = lookup(105)
    assert hit0["density"][16, 32] > 0.7
    hit1 = lookup(140)
    assert hit1["density"][16, 33] > 0.9


def test_sparse_scattered_region_distinct_from_clear_carpet():
    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig(burst_frames=1, ema_tau_s=0.0, grazing_exp=0.0)
    tracker = FloorFuelTracker((L, W), [ViewSpec("main", cal)], config=cfg)

    # Scatter 16 single balls (r=0.085 m) spaced 0.55 m apart (~3 balls/m^2)
    # in the neutral zone while leaving blue and red alliance zones empty.
    img = np.full((h, w, 3), 120, np.uint8)
    for x in (6.5, 7.05, 7.6, 8.15):
        for y in (2.8, 3.35, 3.9, 4.45):
            _draw_fuel_spot(img, cal, x, y, radius_m=0.085)

    snap = tracker.update(0, 0.0, {"main": img}, force_emit=True)
    nz = snap["zones"]["neutral"]
    bz = snap["zones"]["blue_alliance"]

    # Alliance zone is 100% clear; neutral zone clearly registers sparse fuel
    assert bz["clear_frac"] == 1.0
    assert bz["sparse_frac"] == 0.0
    assert nz["sparse_frac"] > 0.08
    assert nz["occupied_frac"] > 0.01
    sparse_regions = [c for c in snap["clusters"] if c["tier"] == "sparse"]
    assert len(sparse_regions) >= 1
    assert sparse_regions[0]["zone"] == "neutral"


def test_individual_piece_detector_tracker_and_radar():
    from web.field.piece_tracker import BEVPieceDetector, FieldPieceTracker, PieceTrackerConfig
    from web.field.radar import Radar, RadarTrack

    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    det = BEVPieceDetector((L, W), [ViewSpec("main", cal)])
    tracker = FieldPieceTracker((L, W), PieceTrackerConfig(min_hits=2, max_missed_visible=1))

    # Frame 0: two real balls + one 1-frame airborne flash
    f0 = np.full((h, w, 3), 120, np.uint8)
    _draw_fuel_spot(f0, cal, 6.0, 4.0, radius_m=0.085)
    _draw_fuel_spot(f0, cal, 8.0, 4.0, radius_m=0.085)
    _draw_fuel_spot(f0, cal, 10.0, 4.0, radius_m=0.085)  # airborne flash (only in f0)
    d0, obs0 = det.detect({"main": f0})
    assert len(d0) == 3
    p0 = tracker.update(0.0, d0, obs_grid=obs0)
    assert len(p0) == 0  # not yet confirmed (min_hits=2)

    # Frame 1 (0.1 s later): ball 1 stationary, ball 2 rolls +0.15 m, airborne flash gone
    f1 = np.full((h, w, 3), 120, np.uint8)
    _draw_fuel_spot(f1, cal, 6.0, 4.0, radius_m=0.085)
    _draw_fuel_spot(f1, cal, 8.15, 4.0, radius_m=0.085)
    d1, obs1 = det.detect({"main": f1})
    p1 = tracker.update(0.1, d1, obs_grid=obs1)
    assert len(p1) == 2
    xs = sorted(p.x for p in p1)
    assert abs(xs[0] - 6.0) < 0.08
    assert abs(xs[1] - 8.15) < 0.12

    # Radar renders pieces cleanly
    radar = Radar(L, W, px_per_m=30)
    img_plain = radar.render([RadarTrack(pos=(3.0, 4.0), alliance="blue")])
    img_pieces = radar.render([RadarTrack(pos=(3.0, 4.0), alliance="blue")], pieces=p1)
    assert img_pieces.shape == img_plain.shape
    assert not np.array_equal(img_plain, img_pieces)


def test_hybrid_tracker_emits_density_clusters_and_pieces():
    L, W = 16.54, 8.07
    cal = _make_topdown_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig(burst_frames=2, ema_tau_s=0.0, grazing_exp=0.0, track_pieces=True)
    tracker = FloorFuelTracker((L, W), [ViewSpec("main", cal)], config=cfg)

    img = np.full((h, w, 3), 120, np.uint8)
    _draw_fuel_spot(img, cal, 7.0, 4.0, radius_m=0.085)
    _draw_fuel_spot(img, cal, 9.0, 4.0, radius_m=0.45)

    tracker.update(0, 0.0, {"main": img}, force_emit=False)
    snap = tracker.update(6, 0.5, {"main": img}, force_emit=True)
    assert len(snap["pieces"]) >= 2
    assert snap["zones"]["neutral"]["piece_count"] >= 2
    assert snap["zones"]["neutral"]["mass"] > 0.3
    payload = tracker.radar_payload()
    assert len(payload["pieces"]) == len(snap["pieces"])


def test_scouting_floor_fuel_metric_and_export(tmp_path: Path):
    from web.scouting.export import match_row
    from web.scouting.metrics.floor_fuel import FloorFuelMetric
    from web.scouting.model import MatchData, Sample, TeamMatch

    # Synthetic 2026 match: blue wins auto (so blue is INACTIVE in shift1, remaining 130..105)
    # Team 2102 spends shift1 in the neutral zone (ax=8.0) while blue_alliance fuel rises 1.0 -> 2.8 m2.
    frames = []
    # Auto frames: neutral drops 6.0 -> 3.0 m2
    for i, (t, rem, nm) in enumerate([(1.0, 19.0, 6.0), (5.0, 15.0, 5.2), (12.0, 8.0, 4.0), (18.0, 2.0, 3.0)]):
        frames.append({
            "frame_num": i * 30, "t_match": t, "period": "auto", "remaining": rem,
            "zones": {
                "blue_alliance": {"mass": 1.0, "clear_frac": 0.8, "sparse_frac": 0.15, "dense_frac": 0.05, "piece_count": 10},
                "neutral": {"mass": nm, "clear_frac": 0.4, "sparse_frac": 0.4, "dense_frac": 0.2, "piece_count": 40},
                "red_alliance": {"mass": 1.0, "clear_frac": 0.8, "sparse_frac": 0.15, "dense_frac": 0.05, "piece_count": 10},
            },
            "clusters": [], "pieces": [{"id": 1, "x": 8.0, "y": 4.0, "state": "visible"}],
            "cells": [[32, 16, 200, 255]],
        })
    # Shift 1 (teleop remaining 128..107 -> t_match 32..53): blue inactive, blue_alliance rises 1.0 -> 2.8
    for i, (t, rem, bm) in enumerate([(32.0, 128.0, 1.0), (38.0, 122.0, 1.4), (46.0, 114.0, 2.2), (53.0, 107.0, 2.8)]):
        frames.append({
            "frame_num": 600 + i * 30, "t_match": t, "period": "teleop", "remaining": rem,
            "zones": {
                "blue_alliance": {"mass": bm, "clear_frac": 0.6, "sparse_frac": 0.3, "dense_frac": 0.1, "piece_count": 20},
                "neutral": {"mass": 2.5, "clear_frac": 0.5, "sparse_frac": 0.45, "dense_frac": 0.05, "piece_count": 25},
                "red_alliance": {"mass": 1.2, "clear_frac": 0.7, "sparse_frac": 0.25, "dense_frac": 0.05, "piece_count": 12},
            },
            "clusters": [], "pieces": [], "cells": [[8, 16, 180, 255]],
        })

    tm_2102 = TeamMatch(
        team=2102, alliance="blue", station=1,
        samples=[
            Sample(100, 10.0, "auto", 10.0, 8.0, 4.0, 8.0, 4.0, 5.0),
            Sample(700, 40.0, "teleop", 120.0, 8.0, 4.0, 8.0, 4.0, 10.0),
        ],
    )
    tm_3128 = TeamMatch(
        team=3128, alliance="blue", station=2,
        samples=[Sample(700, 40.0, "teleop", 120.0, 2.0, 4.0, 2.0, 4.0, 10.0)],
    )
    md = MatchData(
        event_key="2026test", match_key="2026test_qm1", comp_level="qm",
        match_number=1, set_number=1, year=2026, replay_id="r1",
        replay_created_at=None, legacy_labels=False,
        alliances={"blue": [2102, 3128, None], "red": [6497, None, None]},
        hub_auto={"blue": 50, "red": 20}, frame_period_s=0.2,
        teams={2102: tm_2102, 3128: tm_3128},
        floor_fuel={"version": 1, "sample_hz": 2.0, "grid": {"nx": 67, "ny": 33, "cell_m": 0.25, "density_scale": 255}, "frames": frames},
    )

    res = FloorFuelMetric().compute([md], {"min_matches": 1})
    assert res["floor_fuel_missing"] == []
    assert res["match_summaries"][0]["auto_neutral_cleared_m2"] == pytest.approx(3.0, abs=0.05)
    assert res["match_summaries"][0]["inactive_inflow_m2"]["blue"] == pytest.approx(1.8, abs=0.05)
    # 2102 was the only blue robot in the neutral zone during inactive shift1 -> gets the inflow
    assert res["teams"]["2102"]["feeding_inflow_m2_per_match"] == pytest.approx(1.8, abs=0.05)
    assert res["teams"]["3128"]["feeding_inflow_m2_per_match"] == 0.0
    assert res["shift_maps"]["auto"]["n_frames"] == 4
    assert res["shift_maps"]["shift1"]["n_frames"] == 4

    # Export includes floor_fuel cleanly (full when paths=True, compact without cells when paths=False)
    row_full = match_row(md, timeline=None, paths=True)
    assert "floor_fuel" in row_full
    assert "cells" in row_full["floor_fuel"]["frames"][0]
    row_compact = match_row(md, timeline=None, paths=False)
    assert "floor_fuel" in row_compact
    assert "cells" not in row_compact["floor_fuel"]["frames"][0]
    assert len(row_compact["floor_fuel"]["frames"][0]["pieces"]) == 1




