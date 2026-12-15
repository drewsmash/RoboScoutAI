"""Registration transfer: carry a trusted camera calibration onto a moved view.

A broadcast camera that is bumped or re-zoomed on its tripod ROTATES and/or ZOOMS
about a fixed centre. Its image then moves by a homography (``K' R K^-1`` in
undistorted coordinates), which ORB/RANSAC measures across the whole view
(web/field/view_registration.py). Re-solving the moved view from scratch must rely
on the few AprilTags / landmarks it shows: on a corner camera with two tags, a fresh
9-point solve fits its points (rms < 1 px) but extrapolates up to ~1 m off at the far
end of the field (Manta sim corner_right, Nov 2026).

``transfer_calibration`` instead keeps everything the old calibration knows. It
projects a dense 3-D field grid through the old calibration, maps those pixels
through the measured homography, and re-fits only the parameters a tripod bump
changes: focal scale, principal point and camera rotation. The lens distortion and
the camera centre stay fixed. The fit residual says whether the model holds: a camera
that was carried somewhere else (translated) leaves a large residual, and the caller
falls back to a re-solve.

Pure: numbers in, numbers out.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np

from web.field.cv_compat import undistort_points_iter


@dataclass
class TransferConfig:
    grid_x: int = 41                 # field grid samples along the length
    grid_y: int = 21                 # ... and the width
    z_levels: tuple = (0.0, 0.25, 0.6)   # carpet, bumper, robot top (m)
    min_points: int = 40             # visible grid points needed for a fit
    max_p90_px: float = 2.0          # fit residual gate (90th percentile, px)
    max_rotation_deg: float = 25.0   # a "bump" larger than this is not a bump
    zoom_range: tuple = (0.5, 2.0)   # focal scale relative to the old calibration
    # Match refinement (``matches``): the rotation/zoom is re-fitted to the ORB
    # keypoint matches themselves, each reference keypoint taken as a ray through the
    # OLD lens (exact for a rotation/zoom about the centre, distortion included — a
    # single image homography is not). Inliers: residual <= match_inlier_px.
    match_inlier_px: float = 3.0
    min_match_inliers: int = 40
    match_iterations: int = 3
    # Gate in match mode. Raw ORB keypoints carry ~1-2 px of localisation noise, so
    # the inliers' p90 sits at 2-3 px even for an exact model (real 2026cur bumps:
    # median 0.96-1.79 px, p90 2.1-2.8 px, out-of-sample tags 0.014-0.051 m). Gate on
    # the median, and on explaining at least min_match_inlier_ratio as many matches
    # as the RANSAC homography did (a translated camera explains few).
    max_match_median_px: float = 2.0
    min_match_inlier_ratio: float = 0.5


def _project(K, D, rvec, tvec, mode, pts):
    obj = np.asarray(pts, np.float64).reshape(-1, 1, 3)
    if mode == "pinhole":
        img, _ = cv2.projectPoints(obj, rvec, tvec, K, np.asarray(D, float).reshape(-1, 1))
    else:                            # "camera" = fisheye
        img, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, np.asarray(D, float))
    return img.reshape(-1, 2)


def _grid(length_m: float, width_m: float, cfg: TransferConfig) -> np.ndarray:
    xs = np.linspace(0.0, length_m, cfg.grid_x)
    ys = np.linspace(0.0, width_m, cfg.grid_y)
    return np.array([(x, y, z) for z in cfg.z_levels for x in xs for y in ys], float)


def _undistort(cal, pts) -> np.ndarray:
    """Pixels -> normalised camera coordinates through ``cal``'s lens."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    K = np.asarray(cal.K, float)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
    if cal.mode == "pinhole":
        # the default 5 iterations leave ~0.2 px at the edges of a k1 -0.25 lens
        n = undistort_points_iter(p, K, np.asarray(cal.D, float).reshape(-1, 1),
                                  None, None, crit)
    else:
        n = cv2.fisheye.undistortPoints(p, K, np.asarray(cal.D, float), criteria=crit)
    return n.reshape(-1, 2)


def transfer_calibration(cal, H, *, length_m: float, width_m: float,
                         cfg: Optional[TransferConfig] = None, matches=None):
    """Calibration of the moved view. ``cal`` is the trusted calibration of the
    reference view (pinhole or fisheye pose mode). ``H`` (3x3) maps reference-view
    pixels to moved-view pixels (same crop size). ``matches`` (src_pts, dst_pts):
    the keypoint matches behind ``H`` (optionally a third item: the RANSAC inlier
    mask); when given, the fit is refined on them with the lens-aware ray model and
    gated on THAT residual (median + inlier count, ``match_*`` metrics).
    Returns ``(new_cal or None, metrics)``; ``metrics["reason"]`` says why a
    transfer was refused."""
    from scipy.optimize import least_squares
    cfg = cfg or TransferConfig()
    m = {"method": "registration_transfer"}
    if cal is None or cal.mode not in ("pinhole", "camera") or cal.K is None:
        m["reason"] = f"calibration mode {getattr(cal, 'mode', None)!r} cannot be transferred"
        return None, m
    H = np.asarray(H, float)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        m["reason"] = "no usable homography"
        return None, m
    w, h = (int(v) for v in cal.image_size)
    pts = _grid(length_m, width_m, cfg)
    uv_ref, ok = cal.project_checked(pts, margin_px=0.0)
    uv_new = cv2.perspectiveTransform(uv_ref.reshape(-1, 1, 2).astype(np.float64),
                                      H).reshape(-1, 2)
    ok &= np.all(np.isfinite(uv_new), axis=1)
    ok &= (uv_new[:, 0] >= 0) & (uv_new[:, 0] < w) & (uv_new[:, 1] >= 0) & (uv_new[:, 1] < h)
    m["n_points"] = int(ok.sum())
    if ok.sum() < cfg.min_points:
        m["reason"] = (f"only {int(ok.sum())} field grid points stay in view after the "
                       f"move (< {cfg.min_points})")
        return None, m
    P, target = pts[ok], uv_new[ok]

    K0 = np.asarray(cal.K, float)
    R0, _ = cv2.Rodrigues(np.asarray(cal.rvec, float).reshape(3, 1))
    C = (-R0.T @ np.asarray(cal.tvec, float).reshape(3, 1))   # fixed camera centre

    def unpack(p):
        s = float(np.exp(p[0]))
        K = K0.copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 1] *= s
        K[0, 2], K[1, 2] = p[1], p[2]
        dR, _ = cv2.Rodrigues(np.asarray(p[3:6], float).reshape(3, 1))
        R = dR @ R0
        rvec, _ = cv2.Rodrigues(R)
        tvec = -R @ C
        return K, rvec, tvec

    def resid(p):
        K, rvec, tvec = unpack(p)
        return (_project(K, cal.D, rvec, tvec, cal.mode, P) - target).ravel()

    # Initial guess: the homography's own scale and the principal point it moves.
    pp = cv2.perspectiveTransform(np.array([[[K0[0, 2], K0[1, 2]]]], float), H).reshape(2)
    s0 = float(np.sqrt(abs(np.linalg.det(H[:2, :2]) / (H[2, 2] ** 2 or 1.0))))
    s0 = s0 if np.isfinite(s0) and s0 > 0 else 1.0
    p0 = np.array([np.log(s0), pp[0], pp[1], 0.0, 0.0, 0.0])
    try:
        sol = least_squares(resid, p0, loss="soft_l1", f_scale=2.0, x_scale="jac",
                            max_nfev=400)
    except Exception as e:                       # pragma: no cover - numerical failure
        m["reason"] = f"fit failed: {type(e).__name__}: {e}"
        return None, m
    err = np.linalg.norm(resid(sol.x).reshape(-1, 2), axis=1)
    m.update(grid_fit_median_px=round(float(np.median(err)), 2),
             grid_fit_p90_px=round(float(np.percentile(err, 90)), 2))
    x = sol.x
    if matches is not None:
        # Lens-aware refinement on the keypoint matches: each reference keypoint is a
        # ray from the (fixed) camera centre; the moved camera must image that ray at
        # the matched keypoint. Depth-free, so exact for a rotation/zoom.
        src = np.asarray(matches[0], float).reshape(-1, 2)
        dst = np.asarray(matches[1], float).reshape(-1, 2)
        nrm = _undistort(cal, src)
        dirs = R0.T @ np.c_[nrm, np.ones(len(nrm))].T                   # world dirs
        dirs = (dirs / np.linalg.norm(dirs, axis=0)).T
        far = C.reshape(1, 3) + 25.0 * dirs           # any depth > 0 images the same
        good = np.all(np.isfinite(far), axis=1) & np.all(np.isfinite(dst), axis=1)
        far, dst = far[good], dst[good]

        def mres(p, idx):
            K, rvec, tvec = unpack(p)
            return (_project(K, cal.D, rvec, tvec, cal.mode, far[idx]) - dst[idx]).ravel()
        allidx = np.arange(len(far))
        inl = allidx
        for _ in range(max(1, cfg.match_iterations)):
            e = np.linalg.norm(mres(x, allidx).reshape(-1, 2), axis=1)
            inl = allidx[e <= cfg.match_inlier_px]
            if len(inl) < cfg.min_match_inliers:
                break
            x = least_squares(lambda p: mres(p, inl), x, loss="soft_l1", f_scale=1.0,
                              x_scale="jac", max_nfev=200).x
        e = np.linalg.norm(mres(x, allidx).reshape(-1, 2), axis=1)
        inl = e <= cfg.match_inlier_px
        h_inl = (int(np.asarray(matches[2]).astype(bool)[good].sum())
                 if len(matches) > 2 and matches[2] is not None else None)
        m.update(match_n=int(len(e)), match_inliers=int(inl.sum()), h_inliers=h_inl)
        need = cfg.min_match_inliers
        if h_inl:
            need = max(need, int(np.ceil(cfg.min_match_inlier_ratio * h_inl)))
        if inl.sum() < need:
            m["reason"] = (f"a rotation/zoom about the old camera centre explains only "
                           f"{int(inl.sum())} of {len(e)} keypoint matches within "
                           f"{cfg.match_inlier_px:.0f} px (< {need})")
            return None, m
        fit = e[inl]
    else:
        fit = np.linalg.norm(resid(x).reshape(-1, 2), axis=1)
    K, rvec, tvec = unpack(x)
    zoom = float(np.exp(x[0]))
    rot = float(np.degrees(np.linalg.norm(x[3:6])))
    m.update(fit_median_px=round(float(np.median(fit)), 2),
             fit_p90_px=round(float(np.percentile(fit, 90)), 2),
             fit_max_px=round(float(fit.max()), 2), zoom=round(zoom, 4),
             rotation_deg=round(rot, 2),
             principal_point_shift_px=round(float(np.hypot(K[0, 2] - K0[0, 2],
                                                          K[1, 2] - K0[1, 2])), 1))
    err = fit
    if matches is not None and m["fit_median_px"] > cfg.max_match_median_px:
        m["reason"] = (f"a rotation/zoom about the old camera centre does not explain the "
                       f"move (match residual median {m['fit_median_px']:.1f} px > "
                       f"{cfg.max_match_median_px:.1f} px)")
        return None, m
    if matches is None and m["fit_p90_px"] > cfg.max_p90_px:
        m["reason"] = (f"a rotation/zoom about the old camera centre does not explain the "
                       f"move (fit p90 {m['fit_p90_px']:.1f} px > {cfg.max_p90_px:.1f} px)")
        return None, m
    if rot > cfg.max_rotation_deg:
        m["reason"] = f"rotation {rot:.1f} deg > {cfg.max_rotation_deg:.0f} deg"
        return None, m
    if not (cfg.zoom_range[0] <= zoom <= cfg.zoom_range[1]):
        m["reason"] = f"zoom x{zoom:.2f} outside {cfg.zoom_range}"
        return None, m
    new = replace(cal, K=K, rvec=rvec.reshape(3, 1), tvec=tvec.reshape(3, 1),
                  rms_error=float(np.sqrt(np.mean(err ** 2))),
                  masks=list(cal.masks or []))
    m["reason"] = None
    return new, m
