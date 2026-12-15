"""scripts/sim2025_film_post.py: lens remap of the sim's pinhole margin renders + the cams.json builder.

Synthetic cameras only (no calibration uploads or sim data needed)."""
import json

import cv2
import numpy as np
import pytest

import scripts.sim2025_film_post as post
from web.field.calibration import CameraCalibration

W, H = 960, 340
K = np.array([[700.0, 0.0, 480.0], [0.0, 700.0, 170.0], [0.0, 0.0, 1.0]])
D = np.array([-0.135, 0.0, 0.0, 0.0, 0.0])


def _pose(centre=(8.8, 4.0, 2.2), target=(4.5, 4.0, 0.6)):
    """OpenCV rvec / tvec (field -> camera) for a camera at `centre` looking at `target` (z up)."""
    c, t = np.asarray(centre, float), np.asarray(target, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3), -R @ c


def _cal() -> CameraCalibration:
    rvec, tvec = _pose()
    return CameraCalibration.from_json({"K": K.tolist(), "D": D.tolist(), "rvec": rvec.tolist(), "tvec": tvec.tolist(),
                                        "image_size": [W, H], "field_season": "2025-reefscape-welded", "mode": "pinhole"})


def _blob(size, centre, sigma=1.5):
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.exp(-((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def _centroid(img, around, r=9):
    x0, y0 = int(round(around[0])) - r, int(round(around[1])) - r
    win = img[max(0, y0):y0 + 2 * r + 1, max(0, x0):x0 + 2 * r + 1].astype(np.float64)
    ys, xs = np.mgrid[max(0, y0):max(0, y0) + win.shape[0], max(0, x0):max(0, x0) + win.shape[1]]
    return np.array([(win * xs).sum() / win.sum(), (win * ys).sum() / win.sum()])


def test_undistort_map_is_exact_inverse_of_project_points():
    m = 120
    Kr = K.copy()
    Kr[0, 2] += m
    Kr[1, 2] += m
    mx, my = post.undistort_map(K, D, (W, H), Kr)
    # map pixel -> normalised ideal ray -> cv2.projectPoints with the lens -> back to the same pixel
    obj = np.stack([(mx - Kr[0, 2]) / Kr[0, 0], (my - Kr[1, 2]) / Kr[1, 1], np.ones_like(mx)], -1).reshape(-1, 3)
    uv, _ = cv2.projectPoints(obj.astype(np.float64), np.zeros(3), np.zeros(3), K, D)
    gu, gv = np.meshgrid(np.arange(W), np.arange(H))
    err = np.abs(uv.reshape(H, W, 2) - np.stack([gu, gv], -1))
    assert err.max() < 1e-3
    # barrel lens: the corners sample from outside the view, and the margin covers it
    assert mx[0, 0] < m and my[0, 0] < m and mx[-1, -1] > W - 1 + m and my[-1, -1] > H - 1 + m
    assert post.required_margin(K, D, (W, H)) < m
    assert mx.min() >= 0 and my.min() >= 0 and mx.max() <= W + 2 * m - 1 and my.max() <= H + 2 * m - 1


def test_point_rendered_at_pinhole_location_lands_on_calibration_projection():
    """A blob drawn where the PINHOLE render puts a field point (K_render, no lens) ends up, after the remap, at
    CameraCalibration.field_to_image's distorted pixel: RGB (linear) and ID (nearest) paths."""
    cal = _cal()
    m = post.required_margin(K, D, (W, H))
    m = int(np.ceil(m)) + 8
    Kr = K.copy()
    Kr[0, 2] += m
    Kr[1, 2] += m
    mx, my = post.undistort_map(K, D, (W, H), Kr)
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(60):
        # field points spread over the view, incl. the corners where the barrel distortion is strongest
        u, v = rng.uniform(16, W - 16), rng.uniform(16, H - 16)
        z = float(rng.uniform(0.0, 1.2))
        ground = cal.image_to_field((u, v), z=z)
        if ground is None:
            continue
        P = (ground[0], ground[1], z)
        want = np.array(cal.field_to_image(P))
        if not (16 <= want[0] < W - 16 and 16 <= want[1] < H - 16):
            continue
        pin, _ = cv2.projectPoints(np.array([P], float), cal.rvec, cal.tvec, Kr, np.zeros(5))
        pin = pin.reshape(2)
        src = _blob((W + 2 * m, H + 2 * m), pin)
        out = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        assert np.linalg.norm(_centroid(out, want) - want) < 0.5
        # ID pass: a disc of one uid, nearest-neighbour remap
        ids = np.zeros((H + 2 * m, W + 2 * m), np.uint16)
        cv2.circle(ids, (int(round(pin[0] * 16)), int(round(pin[1] * 16))), 10 * 16, 1234, -1, cv2.LINE_8, 4)
        idout = cv2.remap(ids, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        assert set(np.unique(idout)) <= {0, 1234}
        ys, xs = np.nonzero(idout == 1234)
        assert np.hypot(xs.mean() - want[0], ys.mean() - want[1]) < 0.5
        checked += 1
    assert checked >= 20


def _write_cal(path, rvec, tvec, size, wrapped):
    c = {"K": [[size[0] * 0.7, 0, size[0] / 2], [0, size[0] * 0.7, size[1] / 2], [0, 0, 1]], "D": [-0.12, 0, 0, 0, 0],
         "rvec": list(map(float, rvec)), "tvec": list(map(float, tvec)), "image_size": list(size), "crop_region": [0, 0, *size],
         "field_season": "2025-reefscape-welded", "rms_error": 2.0, "mode": "pinhole", "H": None, "masks": []}
    path.write_text(json.dumps({"calibration": c, "label": "x"} if wrapped else c))


def test_build_cams(tmp_path):
    sizes = {"main": (1920, 723), "corner_left": (965, 347), "corner_right": (916, 347)}
    crops = {"main": [0, 0, 1920, 723], "corner_left": [0, 733, 965, 347], "corner_right": [1004, 733, 916, 347]}
    paths = {}
    for k, (name, size) in enumerate(sizes.items()):
        rvec, tvec = _pose(centre=(8.7, -6.7 + 10 * k, 4.0 - k), target=(8.7, 4.0, 0.0) if name == "main" else (4.5 + 9 * (k - 1), 4.0, 0.5))
        paths[name] = tmp_path / f"{name}.json"
        _write_cal(paths[name], rvec, tvec, size, wrapped=(k != 1))   # wrapped under "calibration" and bare
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps({"frame_size": [1920, 1080], "cameras": {n: {"crop": c} for n, c in crops.items()}}))
    cams = post.build_cams({n: str(p) for n, p in paths.items()}, str(layout), root=tmp_path)
    assert cams["frame_size"] == [1920, 1080]
    assert [v["name"] for v in cams["views"]] == ["main", "corner_left", "corner_right"]
    for v in cams["views"]:
        cal = post.load_calibration(paths[v["name"]])
        Wv, Hv = sizes[v["name"]]
        assert v["image_size"] == [Wv, Hv] and v["crop"] == crops[v["name"]]
        m = v["margin"]
        assert m == max(round(post.MARGIN_FRAC * max(Wv, Hv)), int(np.ceil(v["margin_needed"])) + 4)
        assert m > v["margin_needed"] > 0
        assert v["render_size"] == [Wv + 2 * m, Hv + 2 * m]
        Kr = np.array(v["K_render"])
        assert np.allclose(Kr[:, :2], cal.K[:, :2]) and np.allclose(Kr[:2, 2], cal.K[:2, 2] + m)
        R, _ = cv2.Rodrigues(cal.rvec)
        assert np.allclose(np.array(v["R"]), R)
        assert np.allclose(v["tvec"], cal.tvec.reshape(-1)) and np.allclose(v["D"], cal.D)
    # a layout crop that doesn't match the calibration's image size is refused
    layout.write_text(json.dumps({"cameras": {**{n: {"crop": c} for n, c in crops.items()}, "main": {"crop": [0, 0, 1920, 720]}}}))
    with pytest.raises(ValueError):
        post.build_cams({n: str(p) for n, p in paths.items()}, str(layout), root=tmp_path)


def test_uid_stats_bbox_and_centroid():
    cid = np.zeros((40, 60), np.uint16)
    cid[10:14, 20:30] = 7          # inside the crop
    cid[30:32, 5:6] = 9
    cid[0:3, 0:3] = 5              # outside the crop: ignored
    st = post.uid_stats(cid, (4, 5, 50, 30))
    assert set(st) == {7, 9}
    n, bbox, c = st[7]
    assert n == 40 and bbox == [20, 10, 30, 14] and np.allclose(c, (24.5, 11.5))
    assert st[9][0] == 2 and st[9][1] == [5, 30, 6, 32]
