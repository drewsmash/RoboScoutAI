"""Robot height from image boxes (web/scouting/robot_height.py) on a synthetic pinhole camera."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from web.field.calibration import CameraCalibration
from web.scouting import robot_height as rh
from web.scouting.field_rules import auto_rules

BUMPER = 0.083
BUMPER_TOP = 0.14


def _look_at_cal(cam=(8.27, -5.0, 3.3), target=(8.27, 4.5, 0.0), size=(1920, 1080), f=1100.0):
    cam, target = np.array(cam, float), np.array(target, float)
    z = target - cam
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    tvec = (-R @ cam).reshape(3, 1)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    return CameraCalibration(K=K, D=np.zeros(5), rvec=rvec, tvec=tvec, image_size=size,
                             field_season="test", mode="pinhole")


def _robot_box(cal, cx, cy, yaw, frame_m, height_m):
    """Image box of a square robot: frame ``frame_m`` up to ``height_m`` plus a
    bumper ring (one bumper thickness outside the frame, carpet to BUMPER_TOP)."""
    pts = []
    for half, z0, z1 in ((frame_m / 2, 0.0, height_m), (frame_m / 2 + BUMPER, 0.0, BUMPER_TOP)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx, ly = sx * half, sy * half
                wx = cx + lx * math.cos(yaw) - ly * math.sin(yaw)
                wy = cy + lx * math.sin(yaw) + ly * math.cos(yaw)
                for z in (z0, z1):
                    pts.append(cal.field_to_image((wx, wy, z)))
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    return [min(us), min(vs), max(us), max(vs)]


def _recovered(cal, rules, frame_m, height_m, n=150, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        cx = rng.choice([rng.uniform(1.2, 3.0), rng.uniform(6.4, 10.1), rng.uniform(13.6, 15.4)])
        cy = rng.uniform(1.0, 6.6)
        box = _robot_box(cal, cx, cy, rng.uniform(0, math.pi), frame_m, height_m)
        obs = rh.box_observation(cal, box)
        if obs is None or not rh.usable(obs, rules, rules.field_m):
            continue
        out.append(rh.observation_height(obs))
    return np.array(out)


@pytest.mark.parametrize("height_m", [0.55, 0.75])
@pytest.mark.parametrize("frame_m", [0.60, 0.68, 0.76])
def test_median_height_recovered_within_3cm(height_m, frame_m):
    cal, rules = _look_at_cal(), auto_rules(2026)
    hs = _recovered(cal, rules, frame_m, height_m)
    assert abs(float(np.median(hs)) - height_m) < 0.03


def test_box_observation_geometry():
    cal = _look_at_cal()
    box = _robot_box(cal, 8.0, 3.0, 0.0, 0.7, 0.6)
    obs = rh.box_observation(cal, box)
    assert obs is not None
    assert obs["slope"] > 0 and obs["z_near"] > 0.6          # the top ray is above the robot at its near edge
    assert 0.7 < obs["width_m"] < 1.0
    nx, ny = obs["near_xy"]
    assert abs(nx - 8.0) < 0.2 and 2.3 < ny < 2.75             # near bumper edge, camera side (y < 3)
    assert abs(obs["dist_m"] - math.hypot(nx - 8.27, ny + 5.0)) < 1e-6
    # no pose -> None
    assert rh.box_observation(CameraCalibration(mode="homography", H=np.eye(3),
                                                image_size=(10, 10), field_season="t"), box) is None


def test_observation_height_clips_depth():
    obs = {"z_near": 1.0, "slope": 0.5, "width_m": 3.0}
    assert rh.observation_height(obs) == pytest.approx(1.0 - 1.2 * 0.5)
    obs["width_m"] = 0.3
    assert rh.observation_height(obs) == pytest.approx(1.0 - 0.5 * 0.5)
    obs["width_m"] = 0.883
    assert rh.observation_height(obs) == pytest.approx(1.0 - 0.8 * 0.5)


def test_usable_filters_position_and_width():
    rules = auto_rules(2026)
    L, W = rules.field_m
    ok = {"near_xy": (8.0, 3.0), "width_m": 0.9}
    assert rh.usable(ok, rules, rules.field_m)
    for xy in ((4.5, 3.0), (3.3, 3.0), (5.9, 3.0), (11.9, 2.0),       # in / near a barrier band
               (0.3, 3.0), (L - 0.3, 3.0), (8.0, 0.3), (8.0, W - 0.8)):  # near a wall
        assert not rh.usable({**ok, "near_xy": xy}, rules, rules.field_m), xy
    assert not rh.usable({**ok, "width_m": 0.55}, rules, rules.field_m)
    assert not rh.usable({**ok, "width_m": 1.6}, rules, rules.field_m)


def test_box_clear_edges_and_neighbours():
    size = (1920, 1080)
    box = [100, 100, 200, 200]
    assert rh.box_clear(box, [], size)
    assert not rh.box_clear([5, 100, 200, 200], [], size)
    assert not rh.box_clear([100, 100, 1915, 200], [], size)
    assert not rh.box_clear([100, 100, 200, 1075], [], size)
    assert not rh.box_clear(box, [[205, 100, 300, 200]], size)       # 5 px gap: too close
    assert rh.box_clear(box, [[207, 100, 300, 200]], size)           # 7 px gap: clear
    assert rh.box_clear(box, [[150, 210, 300, 300]], size)           # 10 px below
    assert not rh.box_clear(box, [[150, 150, 300, 300]], size)       # overlap


def test_summarise_low_quartile():
    hs = [0.5] * 30 + [0.6] * 45 + [0.9] * 25
    s = rh.summarise(hs, 25)
    assert s["height_m"] == pytest.approx(0.5, abs=0.03) and s["p50_m"] == 0.6 and s["n"] == 100
    assert rh.summarise([], 25) == {"height_m": None, "p10_m": None, "p50_m": None, "n": 0}


def test_sidecar_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(rh, "DATA_DIR", tmp_path)
    cal, rules = _look_at_cal(), auto_rules(2026)
    rows = {}
    for i, (team, x, h) in enumerate(((3128, 8.0, 0.55), (254, 9.5, 0.75), (254, 4.6, 0.75))):
        box = _robot_box(cal, x, 3.0, 0.3, 0.7, h)
        obs = rh.box_observation(cal, box)
        rows.setdefault(str(team), []).append(rh.sidecar_row(30 * i, box, 0.87654, obs))
    doc = {"schema_version": rh.SCHEMA_VERSION, "event_key": "2026tst", "match_key": "2026tst_qm1",
           "replay_id": "r1", "calibration_version": "v1", "source": "detector", "model": "m.pt",
           "step_frames": 30, "image_size": [1920, 1080], "teams": rows}
    p = rh.write_sidecar("2026tst", "2026tst_qm1", doc)
    assert p == tmp_path / "2026tst" / "2026tst_qm1.json" == rh.sidecar_path("2026tst", "2026tst_qm1")
    back = rh.load_sidecar("2026tst", "2026tst_qm1")
    assert back == doc
    assert back["teams"]["3128"][0][5] == 0.877 and len(back["teams"]["3128"][0]) == 11
    hs = rh.team_heights(back, rules, rules.field_m)
    assert set(hs) == {3128, 254}
    assert len(hs[254]) == 1                                  # the robot at x=4.6 sits on the barrier: filtered
    assert abs(hs[3128][0] - 0.55) < 0.06 and abs(hs[254][0] - 0.75) < 0.06
    assert rh.load_sidecar("2026tst", "2026tst_qm2") is None
    (tmp_path / "2026tst" / "bad.json").write_text('{"schema_version": 99}')
    assert rh.load_sidecar("2026tst", "bad") is None
    assert rh.team_heights(None, rules, rules.field_m) == {}


@pytest.mark.parametrize("event,match", [
    ("../x", "2026tst_qm1"), ("2026tst", "../../etc/passwd"), ("2026tst", "a/b"),
    ("2026tst", "..\\x"), ("", "2026tst_qm1"), ("2026tst", ""), ("2026tst", "."), ("2026tst", None)])
def test_sidecar_path_refuses_keys_that_could_leave_the_data_dir(tmp_path, monkeypatch, event, match):
    monkeypatch.setattr(rh, "DATA_DIR", tmp_path / "rh")
    with pytest.raises(ValueError):
        rh.sidecar_path(event, match)
    with pytest.raises(ValueError):
        rh.write_sidecar(event, match, {"schema_version": rh.SCHEMA_VERSION})
    assert rh.load_sidecar(event, match) is None
    assert not (tmp_path / "rh").exists() and list(tmp_path.iterdir()) == []
