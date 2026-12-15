"""Unit tests for canonical 2026 REBUILT 3D field keypoints and zero-tag PnP solver."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from web.field.calibration import CameraCalibration
from web.field.keypoint_calib import (
    evaluate_calibration_ground_error,
    solve_calibration_from_keypoints,
)
from web.field.keypoints_2026 import (
    NUM_KEYPOINTS_2026,
    keypoints_2026,
    keypoints_3d_array,
    project_keypoints,
)
from web.students.field_keypoints import FieldKeypointNet, letterbox_image


def _synthetic_main_camera(w: int = 1920, h: int = 720, k1: float = -0.18) -> CameraCalibration:
    fx = (w / 2.0) / np.tan(np.radians(60.0) / 2.0)
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([k1, 0.02, 0.0, 0.0, 0.0], dtype=np.float64)
    cam_pos = np.array([8.27, -6.5, 4.5], dtype=np.float64)
    target = np.array([8.27, 4.03, 0.4], dtype=np.float64)
    z_ax = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R = np.stack([x_ax, y_ax, z_ax], axis=0)
    t = (-R @ cam_pos).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    return CameraCalibration(
        K=K, D=D, rvec=rvec, tvec=t, image_size=(w, h),
        rms_error=0.0, field_season="2026-rebuilt-welded", mode="pinhole",
    )


def test_keypoints_2026_schema_counts_and_bounds():
    kps = keypoints_2026()
    assert len(kps) == NUM_KEYPOINTS_2026 == 55
    pts = keypoints_3d_array()
    assert pts.shape == (55, 3)
    # All points lie on/within 2026 REBUILT field bounds
    assert np.all(pts[:, 0] >= -0.05) and np.all(pts[:, 0] <= 16.60)
    assert np.all(pts[:, 1] >= -0.05) and np.all(pts[:, 1] <= 8.15)
    assert np.all(pts[:, 2] >= 0.0) and np.all(pts[:, 2] <= 2.0)
    # First 32 are tags 1..32 with unit normals
    for i in range(32):
        assert kps[i].tag_id == i + 1
        assert kps[i].normal is not None
        assert np.linalg.norm(kps[i].normal) == pytest.approx(1.0, abs=1e-6)


def test_solve_calibration_from_keypoints_recovers_camera_with_noise():
    gt = _synthetic_main_camera()
    uv, vis = project_keypoints(gt.K, gt.D, gt.rvec, gt.tvec, gt.image_size)
    assert int(vis.sum()) >= 20

    rng = np.random.default_rng(7)
    uv_noisy = uv + rng.normal(0.0, 2.5, size=uv.shape)
    # Inject 2 gross outliers to test RANSAC robustness
    vis_idx = np.nonzero(vis)[0]
    uv_noisy[vis_idx[0]] += np.array([250.0, -180.0])
    uv_noisy[vis_idx[1]] += np.array([-300.0, 140.0])

    vis_prob = np.where(vis, 0.92, 0.05)
    res = solve_calibration_from_keypoints(uv_noisy, vis_prob, gt.image_size)
    assert res.calibration is not None
    assert res.n_inliers >= int(vis.sum()) - 4

    ge = evaluate_calibration_ground_error(res.calibration, gt)
    assert ge["median_m"] < 0.15
    assert ge["p90_m"] < 0.30
    assert ge["cam_err_m"] < 0.40


def test_field_keypoint_net_shapes_and_letterbox():
    img = np.zeros((705, 1920, 3), dtype=np.uint8)
    canvas, scale, (px, py) = letterbox_image(img, (512, 1024))
    assert canvas.shape == (512, 1024, 3)
    assert scale == pytest.approx(1024 / 1920, abs=1e-4)
    assert px == 0 and py > 0

    net = FieldKeypointNet(num_keypoints=55, pretrained=False, fpn_dim=64)
    net.eval()
    with torch.inference_mode():
        out = net(torch.randn(1, 3, 512, 1024))
    assert out["coords_norm"].shape == (1, 55, 2)
    assert out["vis_logits"].shape == (1, 55)
    assert out["hm_logits"].shape == (1, 55, 128, 256)
    assert torch.all(out["coords_norm"] >= 0.0) and torch.all(out["coords_norm"] <= 1.0)


def test_keypoints_for_other_season_generalizes():
    from web.field.keypoints_2026 import keypoints_for_season
    kps_2025 = keypoints_for_season("2025-reefscape-welded")
    # 22 AprilTags + 7 carpet landmarks = 29 keypoints derived automatically from WPILib JSON
    assert len(kps_2025) == 29
    assert kps_2025[0].tag_id == 1
    assert kps_2025[-1].name == "field_center"
