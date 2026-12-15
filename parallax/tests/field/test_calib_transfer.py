"""Registration transfer (web/field/calib_transfer.py): a trusted calibration carried
onto a moved view through the image homography, as a rotation/zoom about the same
camera centre. Synthetic cameras; exact answers where the model is exact."""
import cv2
import numpy as np
import pytest

from web.field.calib_transfer import TransferConfig, transfer_calibration
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from tests._field_synth import look_at, truth_camera, truth_pinhole_camera

FM = FieldModel.load("2026-rebuilt-welded")
L, W = FM.length_m, FM.width_m
PTS = np.array([(x, y, z) for x in np.linspace(0.5, L - 0.5, 15)
                for y in np.linspace(0.5, W - 0.5, 8) for z in (0.0, 0.5)])


def _zoom_shift(w, h, zoom, dx, dy):
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    return np.array([[zoom, 0, cx - zoom * cx + dx], [0, zoom, cy - zoom * cy + dy],
                     [0, 0, 1]], float)


def _err_vs(cal, fn):
    """Pixel error of ``cal`` vs the true projection ``fn`` over the points both see."""
    uv, ok = cal.project_checked(PTS, margin_px=0.0)
    tru = np.array([fn(p) for p in PTS])
    ok &= np.all(np.isfinite(tru), axis=1)
    return np.linalg.norm(uv[ok] - tru[ok], axis=1)


@pytest.mark.parametrize("make", [truth_pinhole_camera, truth_camera])
def test_zoom_and_pan_of_the_image_is_recovered_exactly(make):
    old = make()
    w, h = old.image_size
    H = _zoom_shift(w, h, 1.25, -50.0, 15.0)
    new, m = transfer_calibration(old, H, length_m=L, width_m=W)
    assert new is not None, m["reason"]
    assert m["fit_p90_px"] < 0.05 and abs(m["zoom"] - 1.25) < 1e-3
    assert m["rotation_deg"] < 0.05
    truth = lambda p: cv2.perspectiveTransform(
        np.array([[old.field_to_image(p)]], float), H).reshape(2)
    assert np.percentile(_err_vs(new, truth), 99) < 0.1
    assert np.allclose(new.camera_center, old.camera_center, atol=1e-6)
    assert np.allclose(np.asarray(new.D).ravel(), np.asarray(old.D).ravel())
    assert new.mode == old.mode and new.image_size == old.image_size


def test_bumped_camera_rotation_is_recovered():
    eye = (8.27, -3.0, 6.0)
    K = np.array([[1200., 0., 960.], [0., 1200., 540.], [0., 0., 1.]])
    old = truth_pinhole_camera(eye=eye, K=K, D=np.zeros(5))
    bumped = truth_pinhole_camera(eye=eye, target=(9.0, 4.3, 0.0), K=K, D=np.zeros(5))
    R0, _ = cv2.Rodrigues(old.rvec)
    R1, _ = cv2.Rodrigues(bumped.rvec)
    H = K @ R1 @ R0.T @ np.linalg.inv(K)            # rotation about the centre
    new, m = transfer_calibration(old, H, length_m=L, width_m=W)
    assert new is not None, m["reason"]
    assert 1.0 < m["rotation_deg"] < 10.0 and abs(m["zoom"] - 1.0) < 1e-3
    assert np.percentile(_err_vs(new, bumped.field_to_image), 99) < 0.1


def test_translated_camera_is_refused():
    """A camera carried 2 m sideways is not a tripod bump: the ground homography
    cannot explain points at bumper / robot height (parallax)."""
    old = truth_pinhole_camera()
    moved = truth_pinhole_camera(eye=(10.27, -3.0, 6.0), target=(10.27, 4.03, 0.0))
    ground = np.array([p for p in PTS if p[2] == 0.0])
    a = np.array([old.field_to_image(p) for p in ground])
    b = np.array([moved.field_to_image(p) for p in ground])
    H, _ = cv2.findHomography(a, b)
    new, m = transfer_calibration(old, H, length_m=L, width_m=W)
    assert new is None and "does not explain" in m["reason"]
    assert m["fit_p90_px"] > 2.0


def test_homography_mode_and_bad_input_are_refused():
    hom = CameraCalibration(mode="homography", H=np.eye(3), image_size=(100, 100))
    new, m = transfer_calibration(hom, np.eye(3), length_m=L, width_m=W)
    assert new is None and "cannot be transferred" in m["reason"]
    new, m = transfer_calibration(truth_pinhole_camera(), np.full((3, 3), np.nan),
                                  length_m=L, width_m=W)
    assert new is None and m["reason"] == "no usable homography"


def test_view_moved_off_the_field_is_refused():
    old = truth_pinhole_camera()
    w, h = old.image_size
    H = _zoom_shift(w, h, 1.0, 0.0, 5000.0)          # everything leaves the frame
    new, m = transfer_calibration(old, H, length_m=L, width_m=W)
    assert new is None and "stay in view" in m["reason"]


def test_large_rotation_and_zoom_gates():
    old = truth_pinhole_camera()
    w, h = old.image_size
    new, m = transfer_calibration(old, _zoom_shift(w, h, 1.25, 0, 0), length_m=L,
                                  width_m=W, cfg=TransferConfig(zoom_range=(0.9, 1.1)))
    assert new is None and "zoom" in m["reason"]


def _matches(old, new, pts=PTS):
    """Keypoint matches of 3-D scene points seen by both cameras."""
    a, oka = old.project_checked(pts, margin_px=0.0)
    b, okb = new.project_checked(pts, margin_px=0.0)
    ok = oka & okb
    return a[ok], b[ok]


def test_lens_aware_match_fit_recovers_rotation_under_distortion():
    """With real lens distortion a rotation is NOT an image homography; the match
    refinement (rays through the old lens) still recovers it exactly."""
    old = truth_pinhole_camera()                             # k1 -0.25, k2 -0.08
    bumped = truth_pinhole_camera(target=(9.3, 4.6, 0.0))    # same centre, re-aimed
    src, dst = _matches(old, bumped)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    plain, mp = transfer_calibration(old, H, length_m=L, width_m=W)
    new, m = transfer_calibration(old, H, length_m=L, width_m=W, matches=(src, dst))
    assert new is not None, m["reason"]
    assert m["fit_p90_px"] < 0.05 and m["match_inliers"] == len(src)
    assert m["grid_fit_p90_px"] > m["fit_p90_px"]        # the homography was the error
    assert np.percentile(_err_vs(new, bumped.field_to_image), 99) < 0.1


def test_match_fit_refuses_a_translated_camera():
    old = truth_pinhole_camera()
    moved = truth_pinhole_camera(eye=(10.27, -3.0, 6.0), target=(10.27, 4.03, 0.0))
    src, dst = _matches(old, moved)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    new, m = transfer_calibration(old, H, length_m=L, width_m=W, matches=(src, dst))
    assert new is None and "rotation/zoom" in m["reason"]
