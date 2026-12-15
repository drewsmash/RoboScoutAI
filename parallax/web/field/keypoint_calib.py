"""Zero-click camera calibration from predicted 3D field keypoints + optional AprilTags.

Feeds predicted 2D↔3D correspondences from ``FieldKeypointDetector`` (plus any
decoded AprilTag corners, which carry exact sub-pixel accuracy) through a guarded
RANSAC-PnP + radial-distortion model ladder (``pp_k0 -> pp_k1 -> k1 -> full``)
using the repo's existing ``CameraCalibration`` and ``check_solve_plausible`` /
``fold_conditioning`` checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from web.field.calibration import (
    CameraCalibration,
    CalibrationError,
    check_solve_plausible,
    distortion_fold_radius,
)
from web.field.keypoints_2026 import SEASON_2026, keypoints_3d_array, keypoints_for_season
from web.field.tag_locator import MODEL_FLAGS


@dataclass
class KeypointCalibResult:
    calibration: Optional[CameraCalibration]
    model: str = ""
    n_candidates: int = 0
    n_inliers: int = 0
    rms_px: float = float("inf")
    inlier_names: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _initial_K(w: int, h: int, hfov_deg: float) -> np.ndarray:
    fx = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _solve_ransac_init(
    pts3d: np.ndarray,
    pts2d: np.ndarray,
    w: int,
    h: int,
    reproj_err_px: float = 12.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Sweep candidate HFOVs with PnP-RANSAC to get a robust initial (K, rvec, tvec, inlier_mask)."""
    best = None  # (n_inliers, -median_err, K, rvec, tvec, mask)
    for hfov in (52.0, 64.0, 76.0, 44.0, 86.0):
        K0 = _initial_K(w, h, hfov)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d.astype(np.float64),
                pts2d.astype(np.float64),
                K0,
                np.zeros(5, dtype=np.float64),
                iterationsCount=400,
                reprojectionError=float(reproj_err_px),
                confidence=0.995,
                flags=cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            continue
        if not ok or inliers is None or len(inliers) < 6:
            continue
        mask = np.zeros(len(pts3d), dtype=bool)
        mask[inliers.reshape(-1)] = True
        # Reject mirrored / underground / upside-down camera poses in RANSAC selection
        R_cand, _ = cv2.Rodrigues(rvec)
        cam_c = (-R_cand.T @ tvec).ravel()
        if not (0.15 <= cam_c[2] <= 20.0) or R_cand[1, 2] > 0.35:
            continue
        proj, _ = cv2.projectPoints(pts3d[mask], rvec, tvec, K0, np.zeros(5))
        errs = np.linalg.norm(proj.reshape(-1, 2) - pts2d[mask], axis=1)
        med = float(np.median(errs))
        key = (int(mask.sum()), -med)
        if best is None or key > (best[0], best[1]):
            best = (int(mask.sum()), -med, K0, rvec, tvec, mask)
    if best is None:
        return None
    return best[2], best[3], best[4], best[5]


def _check_monotonic_in_frame(cal: CameraCalibration, pts3d: np.ndarray) -> bool:
    """Verify distortion does not fold inside the used points."""
    r_fold = distortion_fold_radius(cal.D, mode="pinhole")
    if not np.isfinite(r_fold):
        return True
    R, _ = cv2.Rodrigues(np.asarray(cal.rvec, float))
    t = np.asarray(cal.tvec, float).reshape(3, 1)
    cam_pts = (R @ pts3d.T + t).T
    if np.any(cam_pts[:, 2] <= 0.2):
        return False
    r_max = float(np.hypot(cam_pts[:, 0] / cam_pts[:, 2], cam_pts[:, 1] / cam_pts[:, 2]).max())
    return r_max < 0.85 * r_fold


def solve_calibration_from_keypoints(
    uv: np.ndarray,
    vis_prob: np.ndarray,
    image_size: Tuple[int, int],
    *,
    decoded_tags: Optional[Dict[int, np.ndarray]] = None,
    vis_thresh: float = 0.50,
    ransac_px: float = 14.0,
    refine_outlier_px: float = 8.0,
    field_season: str = SEASON_2026,
    max_model: str = "k1",
) -> KeypointCalibResult:
    """Solve full pinhole+radial CameraCalibration from predicted keypoints (+ optional tags).

    Args:
      uv: (55, 2) predicted pixel coordinates.
      vis_prob: (55,) predicted visibility probabilities in [0, 1].
      image_size: (width, height) of the camera crop.
      decoded_tags: optional {tag_id: (4, 2) corners} from AprilTag detector (high-precision anchors).
    """
    w, h = int(image_size[0]), int(image_size[1])
    kps = keypoints_for_season(field_season)
    all_3d = keypoints_3d_array(field_season)
    notes: List[str] = []

    pts3d_list: List[np.ndarray] = []
    pts2d_list: List[np.ndarray] = []
    names_list: List[str] = []
    weights_list: List[int] = []  # repeat exact decoded corners to upweight them

    # Add exact decoded AprilTag corners first (if available)
    decoded_ids = set()
    if decoded_tags:
        from web.field.field_model import FieldModel
        fm = FieldModel.load(field_season)
        for tid, corners_2d in decoded_tags.items():
            tid = int(tid)
            if tid not in fm.tags:
                continue
            decoded_ids.add(tid)
            c3 = fm.tag_corners_3d(tid)
            c2 = np.asarray(corners_2d, dtype=np.float64).reshape(4, 2)
            for ci in range(4):
                pts3d_list.append(c3[ci])
                pts2d_list.append(c2[ci])
                names_list.append(f"dec_tag_{tid:02d}_c{ci}")
                weights_list.append(3)

    # Add predicted neural keypoints above threshold (skip tag centers already decoded)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    vis_prob = np.asarray(vis_prob, dtype=np.float64).reshape(-1)
    for i, kp in enumerate(kps):
        if kp.tag_id is not None and kp.tag_id in decoded_ids:
            continue
        if vis_prob[i] < vis_thresh:
            continue
        u, v = uv[i]
        if not (np.isfinite(u) and np.isfinite(v) and -20 <= u <= w + 20 and -20 <= v <= h + 20):
            continue
        pts3d_list.append(all_3d[i])
        pts2d_list.append(uv[i])
        names_list.append(kp.name)
        weights_list.append(1)

    n_cand = len(pts3d_list)
    if n_cand < 6:
        # Relax threshold once if we have too few candidates
        if vis_thresh > 0.25:
            return solve_calibration_from_keypoints(
                uv, vis_prob, image_size, decoded_tags=decoded_tags,
                vis_thresh=0.25, ransac_px=ransac_px, refine_outlier_px=refine_outlier_px,
                field_season=field_season, max_model=max_model,
            )
        return KeypointCalibResult(None, n_candidates=n_cand, notes=[f"too few keypoints ({n_cand} < 6)"])

    pts3d = np.array(pts3d_list, dtype=np.float64)
    pts2d = np.array(pts2d_list, dtype=np.float64)

    init = _solve_ransac_init(pts3d, pts2d, w, h, reproj_err_px=ransac_px)
    if init is None:
        return KeypointCalibResult(None, n_candidates=n_cand, notes=["RANSAC-PnP failed"])

    K_cur, _, _, inlier_mask = init
    D_cur = np.zeros((5, 1), dtype=np.float64)

    # Model ladder: escalate only while inlier count, plausibility, and fold checks pass
    ladder_all = ("pp_k0", "pp_k1", "k1", "full")
    ladder = ladder_all[:ladder_all.index(max_model) + 1] if max_model in ladder_all else ("pp_k0", "pp_k1", "k1")
    min_pts = {"pp_k0": 6, "pp_k1": 7, "k1": 10, "full": 14}

    best_cal: Optional[CameraCalibration] = None
    best_model = ""
    best_inliers = inlier_mask.copy()

    for mname in ladder:
        mask = best_inliers.copy()
        if int(mask.sum()) < min_pts[mname]:
            break
        # Expand weighted points for calibrateCamera
        idx = np.nonzero(mask)[0]
        obj_w, img_w = [], []
        for j in idx:
            rep = weights_list[j]
            for _ in range(rep):
                obj_w.append(pts3d[j])
                img_w.append(pts2d[j])
        obj_arr = np.array(obj_w, dtype=np.float32)
        img_arr = np.array(img_w, dtype=np.float32)

        flags = MODEL_FLAGS[mname]
        try:
            rms, K_fit, D_fit, rvecs, tvecs = cv2.calibrateCamera(
                [obj_arr], [img_arr], (w, h),
                K_cur.copy(), D_cur.copy(), flags=flags,
            )
        except cv2.error as e:
            notes.append(f"{mname}: cv2 error {e}")
            continue

        rvec_fit = np.asarray(rvecs[0], dtype=np.float64).reshape(3, 1)
        tvec_fit = np.asarray(tvecs[0], dtype=np.float64).reshape(3, 1)

        # Recompute residuals on all candidates and trim outliers iteratively once
        proj_all, _ = cv2.projectPoints(pts3d, rvec_fit, tvec_fit, K_fit, D_fit)
        errs_all = np.linalg.norm(proj_all.reshape(-1, 2) - pts2d, axis=1)
        new_mask = errs_all <= refine_outlier_px
        if int(new_mask.sum()) >= min_pts[mname] and not np.array_equal(new_mask, mask):
            idx2 = np.nonzero(new_mask)[0]
            obj_w2, img_w2 = [], []
            for j in idx2:
                for _ in range(weights_list[j]):
                    obj_w2.append(pts3d[j])
                    img_w2.append(pts2d[j])
            try:
                rms, K_fit, D_fit, rvecs, tvecs = cv2.calibrateCamera(
                    [np.array(obj_w2, dtype=np.float32)],
                    [np.array(img_w2, dtype=np.float32)],
                    (w, h), K_fit.copy(), D_fit.copy(), flags=flags,
                )
                rvec_fit = np.asarray(rvecs[0], dtype=np.float64).reshape(3, 1)
                tvec_fit = np.asarray(tvecs[0], dtype=np.float64).reshape(3, 1)
                mask = new_mask
            except cv2.error:
                pass

        cal = CameraCalibration(
            K=np.asarray(K_fit, dtype=np.float64),
            D=np.asarray(D_fit, dtype=np.float64).reshape(-1),
            rvec=rvec_fit,
            tvec=tvec_fit,
            image_size=(w, h),
            rms_error=float(rms),
            field_season=field_season,
            mode="pinhole",
        )
        # Plausibility + distortion fold guard
        corr_in = {
            f"k{j}": (pts2d[j].reshape(1, 2), pts3d[j].reshape(1, 3))
            for j in np.nonzero(mask)[0]
        }
        plaus_err = check_solve_plausible(cal, corr_in, season=field_season)
        if plaus_err is not None:
            notes.append(f"{mname}: implausible ({plaus_err})")
            continue
        if not _check_monotonic_in_frame(cal, pts3d[mask]):
            notes.append(f"{mname}: distortion folds inside used points")
            continue

        K_cur, D_cur = cal.K.copy(), cal.D.reshape(-1, 1).copy()
        if len(D_cur) < 5:
            D_cur = np.pad(D_cur, ((0, 5 - len(D_cur)), (0, 0)))
        best_cal = cal
        best_model = mname
        best_inliers = mask

    if best_cal is None:
        return KeypointCalibResult(None, n_candidates=n_cand, notes=notes or ["no plausible model"])

    inlier_names = [names_list[i] for i in np.nonzero(best_inliers)[0]]
    return KeypointCalibResult(
        calibration=best_cal,
        model=best_model,
        n_candidates=n_cand,
        n_inliers=int(best_inliers.sum()),
        rms_px=float(best_cal.rms_error),
        inlier_names=inlier_names,
        notes=notes,
    )


def evaluate_calibration_ground_error(
    pred_cal: CameraCalibration,
    gt_cal: CameraCalibration,
    *,
    grid_nx: int = 16,
    grid_ny: int = 8,
) -> dict:
    """Measure 3D ground-plane localization error (metres) between pred_cal and gt_cal.

    Samples a grid across the 2026 REBUILT carpet (z=0), keeps points visible in gt_cal,
    projects them through gt_cal to pixel (u, v), then unprojects (u, v) back to z=0
    through pred_cal and measures Euclidean error in metres. Mirrors how robot tracking
    accuracy depends on camera calibration.
    """
    xs = np.linspace(0.5, 16.0, grid_nx)
    ys = np.linspace(0.5, 7.5, grid_ny)
    gx, gy = np.meshgrid(xs, ys)
    pts3d = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)

    w, h = gt_cal.image_size
    gt_uv, gt_ok = gt_cal.project_checked(pts3d)
    errs_m = []
    for p3, uv, ok in zip(pts3d, gt_uv, gt_ok):
        if not ok:
            continue
        u, v = float(uv[0]), float(uv[1])
        if not (10 <= u <= w - 10 and 10 <= v <= h - 10):
            continue
        try:
            pred_xy = pred_cal.image_to_field((u, v), z=0.0)
        except Exception:
            continue
        if pred_xy is None or not (np.isfinite(pred_xy[0]) and np.isfinite(pred_xy[1])):
            continue
        errs_m.append(float(np.hypot(pred_xy[0] - p3[0], pred_xy[1] - p3[1])))

    # Camera center error
    R_p, _ = cv2.Rodrigues(np.asarray(pred_cal.rvec, float))
    C_p = (-R_p.T @ np.asarray(pred_cal.tvec, float).reshape(3, 1)).ravel()
    R_g, _ = cv2.Rodrigues(np.asarray(gt_cal.rvec, float))
    C_g = (-R_g.T @ np.asarray(gt_cal.tvec, float).reshape(3, 1)).ravel()
    cam_err = float(np.linalg.norm(C_p - C_g))

    if not errs_m:
        return {"n_pts": 0, "median_m": float("inf"), "p90_m": float("inf"), "mean_m": float("inf"), "cam_err_m": cam_err}
    arr = np.array(errs_m, dtype=np.float64)
    return {
        "n_pts": int(len(arr)),
        "median_m": float(np.median(arr)),
        "p90_m": float(np.percentile(arr, 90)),
        "mean_m": float(np.mean(arr)),
        "cam_err_m": cam_err,
    }
