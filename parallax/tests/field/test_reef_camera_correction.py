"""reef_reader.corrected_calibration: a small pose / zoom refinement of a
saved calibration, used by scripts/reef_events.py CAMERA_CORRECTIONS."""
import numpy as np
import pytest

from web.field import reef_reader as rr
from web.field.calibration import CameraCalibration


@pytest.fixture
def calib():
    # 1280x720 pinhole camera 3 m up behind the field, looking down +x.
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    R = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])          # x fwd, z up
    tilt = np.radians(15)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    R = Rx @ R
    import cv2
    rvec, _ = cv2.Rodrigues(R)
    C = np.array([[-2.0], [0.5], [3.0]])
    return CameraCalibration(K=K, D=np.zeros(5), rvec=rvec, tvec=-R @ C,
                             image_size=(1280, 720), mode="pinhole")


PTS = np.array([[4.0, 0.0, 1.0], [6.0, 1.5, 0.2], [3.0, -1.0, 1.8]])


def test_identity_correction_changes_nothing(calib):
    c = rr.corrected_calibration(calib)
    a, _ = calib.project_checked(PTS, margin_px=None)
    b, _ = c.project_checked(PTS, margin_px=None)
    assert np.allclose(a, b, atol=1e-6)


def test_rotation_turns_about_the_camera_centre(calib):
    c = rr.corrected_calibration(calib, rot_deg=(1.0, 0.0, 0.0))
    assert np.allclose(c.camera_center, calib.camera_center, atol=1e-9)
    a, _ = calib.project_checked(PTS, margin_px=None)
    b, _ = c.project_checked(PTS, margin_px=None)
    # +x in the camera frame tilts the view down: the scene moves up the image
    # by ~fx * tan(1 deg) = 15.7 px.
    assert np.all(b[:, 1] < a[:, 1])
    assert np.median(a[:, 1] - b[:, 1]) == pytest.approx(900 * np.tan(np.radians(1)), rel=0.1)


def test_centre_shift_and_focal_scale(calib):
    c = rr.corrected_calibration(calib, centre_shift_m=(0.0, 0.0, 0.3), focal_scale=1.02)
    assert np.allclose(c.camera_center, calib.camera_center + np.array([0, 0, 0.3]), atol=1e-9)
    assert c.K[0, 0] == pytest.approx(918.0) and c.K[1, 1] == pytest.approx(918.0)
    assert c.K[0, 2] == calib.K[0, 2]
    assert calib.K[0, 0] == 900.0                      # the input is not modified
    a, _ = calib.project_checked(PTS, margin_px=None)
    b, _ = c.project_checked(PTS, margin_px=None)
    assert np.all(b[:, 1] > a[:, 1])                    # a higher camera sees the field lower
