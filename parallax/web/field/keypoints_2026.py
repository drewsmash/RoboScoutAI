"""Canonical 3D field keypoints for 2026 REBUILT auto-calibration.

Defines 55 geometrically exact 3D landmarks in the WPILib 2026 REBUILT frame
(origin at Blue-Right corner, +x toward Red, +y across field, +z up, metres):

  - 0..31  (32): AprilTag centers (IDs 1..32) from data/field/2026-rebuilt-welded.json,
                 each paired with its outward surface normal so visibility checks
                 know when a tag faces away from a camera.
  - 32..38 ( 7): Carpet-level (z=0) perimeter & midline intersections
                 (4 field corners, 2 midline-wall intersections, field center).
  - 39..46 ( 8): Blue Hub exact rectangular prism corners (4 at z=0, 4 at tag belt z=1.12395m),
                 derived directly from the 8 Blue Hub AprilTag planes (tags 18-21, 24-27).
  - 47..54 ( 8): Red Hub exact rectangular prism corners (4 at z=0, 4 at tag belt z=1.12395m),
                 derived directly from the 8 Red Hub AprilTag planes (tags 2-5, 8-11).

All coordinates are derived programmatically from ``2026-rebuilt-welded.json`` so
they match both the real 2026 FRC field and Blender's ``scene_fixes.place_apriltags``
to sub-millimeter precision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from web.field.field_model import FieldModel, _quat_to_matrix

SEASON_2026 = "2026-rebuilt-welded"
NUM_KEYPOINTS_2026 = 55

# Minimum cos(angle) between outward tag normal and ray-to-camera for a flat tag
# to count as front-facing (~78 deg off-normal).
TAG_FRONT_COS_MIN = 0.20


@dataclass(frozen=True)
class FieldKeypoint:
    index: int
    name: str
    kind: str                          # "tag" | "carpet" | "hub_base" | "hub_belt"
    xyz: Tuple[float, float, float]    # WPILib field metres
    normal: Optional[Tuple[float, float, float]] = None  # outward unit normal for planar tags
    tag_id: Optional[int] = None


_CACHE_BY_SEASON: dict = {}


def _hub_bounds(fm: FieldModel, tag_ids: Tuple[int, ...]) -> Tuple[float, float, float, float, float]:
    """Derive exact (x_min, x_max, y_min, y_max, z_belt) of a Hub from its 8 tag centers."""
    xs = [float(fm.tags[t]["t"][0]) for t in tag_ids]
    ys = [float(fm.tags[t]["t"][1]) for t in tag_ids]
    zs = [float(fm.tags[t]["t"][2]) for t in tag_ids]
    return min(xs), max(xs), min(ys), max(ys), float(np.mean(zs))


def keypoints_for_season(season: str = SEASON_2026) -> List[FieldKeypoint]:
    """Return canonical ordered 3D field keypoints for ANY WPILib FRC season layout.

    For 2026-rebuilt-welded: returns the exact 55-point schema (32 tags + 7 carpet + 16 hub).
    For any future season (e.g. 2027-*-welded): automatically derives all N AprilTag centers
    with outward normals from data/field/<season>.json + 7 carpet landmarks (4 corners,
    2 midline-wall intersections, field center) + any extra structural landmarks listed in
    optional data/field/<season>_extra_keypoints.json.
    """
    if season in _CACHE_BY_SEASON:
        return _CACHE_BY_SEASON[season]

    fm = FieldModel.load(season)
    L, W = fm.length_m, fm.width_m
    kps: List[FieldKeypoint] = []

    # 1. All AprilTag centers in sorted ID order with exact outward normals
    for tid in sorted(fm.tags):
        t = fm.tags[tid]["t"]
        R = _quat_to_matrix(fm.tags[tid]["q"])
        n = R @ np.array([1.0, 0.0, 0.0], dtype=float)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        kps.append(FieldKeypoint(
            index=len(kps),
            name=f"tag_{tid:02d}",
            kind="tag",
            xyz=(float(t[0]), float(t[1]), float(t[2])),
            normal=(float(n[0]), float(n[1]), float(n[2])),
            tag_id=tid,
        ))

    # 2. Universal carpet-level perimeter & midline landmarks (z = 0)
    carpet = [
        ("corner_blue_right", (0.0, 0.0, 0.0)),
        ("corner_blue_left", (0.0, W, 0.0)),
        ("corner_red_right", (L, 0.0, 0.0)),
        ("corner_red_left", (L, W, 0.0)),
        ("midline_near", (L / 2.0, 0.0, 0.0)),
        ("midline_far", (L / 2.0, W, 0.0)),
        ("field_center", (L / 2.0, W / 2.0, 0.0)),
    ]
    for name, xyz in carpet:
        kps.append(FieldKeypoint(index=len(kps), name=name, kind="carpet", xyz=xyz))

    # 3. Season-specific structural corners
    if season == SEASON_2026:
        hub_specs = [
            ("blue_hub", (18, 19, 20, 21, 24, 25, 26, 27)),
            ("red_hub", (2, 3, 4, 5, 8, 9, 10, 11)),
        ]
        for prefix, tids in hub_specs:
            x0, x1, y0, y1, zb = _hub_bounds(fm, tids)
            corners_xy = [("bl", x0, y0), ("tl", x0, y1), ("br", x1, y0), ("tr", x1, y1)]
            for suffix, x, y in corners_xy:
                kps.append(FieldKeypoint(index=len(kps), name=f"{prefix}_base_{suffix}", kind="hub_base", xyz=(x, y, 0.0)))
            for suffix, x, y in corners_xy:
                kps.append(FieldKeypoint(index=len(kps), name=f"{prefix}_belt_{suffix}", kind="hub_belt", xyz=(x, y, zb)))
    else:
        import json
        from web.field.field_model import DATA_DIR
        extra_p = DATA_DIR / f"{season}_extra_keypoints.json"
        if extra_p.is_file():
            for item in json.loads(extra_p.read_text()).get("keypoints", []):
                kps.append(FieldKeypoint(
                    index=len(kps),
                    name=str(item["name"]),
                    kind=str(item.get("kind", "structure")),
                    xyz=(float(item["x"]), float(item["y"]), float(item.get("z", 0.0))),
                ))

    _CACHE_BY_SEASON[season] = kps
    return kps


def keypoints_2026() -> List[FieldKeypoint]:
    """Return the canonical ordered list of 55 2026 REBUILT 3D field keypoints."""
    return keypoints_for_season(SEASON_2026)


def keypoints_3d_array(season: str = SEASON_2026) -> np.ndarray:
    """Return (K, 3) float64 array of canonical 3D coordinates in WPILib metres."""
    return np.array([kp.xyz for kp in keypoints_for_season(season)], dtype=np.float64)


def keypoint_normals_array(season: str = SEASON_2026) -> Tuple[np.ndarray, np.ndarray]:
    """Return (normals (K, 3), has_normal (K,) bool) arrays."""
    kps = keypoints_for_season(season)
    normals = np.zeros((len(kps), 3), dtype=np.float64)
    has_n = np.zeros((len(kps),), dtype=bool)
    for i, kp in enumerate(kps):
        if kp.normal is not None:
            normals[i] = kp.normal
            has_n[i] = True
    return normals, has_n


def project_keypoints(
    K: np.ndarray,
    D: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    image_size: Tuple[int, int],
    *,
    season: str = SEASON_2026,
    margin_px: float = 2.0,
    min_depth_m: float = 0.4,
    front_cos_min: float = TAG_FRONT_COS_MIN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project all canonical 3D keypoints for ``season`` through an OpenCV camera.

    Returns:
      uv:      (K, 2) float64 pixel coordinates (in [0, w) x [0, h) when valid)
      visible: (K,) bool geometric visibility mask (in front of camera, facing camera
               for planar tags, inside image bounds, and inside radial distortion fold).
    """
    from web.field.calibration import distortion_fold_radius

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    w, h = int(image_size[0]), int(image_size[1])

    pts3d = keypoints_3d_array(season)
    normals, has_n = keypoint_normals_array(season)

    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec).reshape(3)
    cam_pts = (R @ pts3d.T + tvec).T          # (55, 3) in OpenCV camera frame (+z forward)
    depth = cam_pts[:, 2]

    # Check radial distortion fold radius so points outside monotonic lens region are excluded
    r_fold = distortion_fold_radius(D, mode="pinhole")
    with np.errstate(divide="ignore", invalid="ignore"):
        xn = cam_pts[:, 0] / np.where(depth > 1e-6, depth, 1.0)
        yn = cam_pts[:, 1] / np.where(depth > 1e-6, depth, 1.0)
        r_norm = np.hypot(xn, yn)

    uv, _ = cv2.projectPoints(pts3d, rvec, tvec, K, D)
    uv = uv.reshape(-1, 2)

    # Front-facing check for planar AprilTags
    to_cam = cam_pos[None, :] - pts3d
    dist = np.linalg.norm(to_cam, axis=1, keepdims=True)
    to_cam_unit = to_cam / np.maximum(dist, 1e-9)
    facing_cos = np.sum(normals * to_cam_unit, axis=1)
    facing_ok = (~has_n) | (facing_cos >= front_cos_min)

    in_bounds = (
        np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= margin_px) & (uv[:, 0] <= w - 1 - margin_px)
        & (uv[:, 1] >= margin_px) & (uv[:, 1] <= h - 1 - margin_px)
    )
    visible = (depth >= min_depth_m) & (r_norm < 0.92 * r_fold) & facing_ok & in_bounds
    return uv, visible
