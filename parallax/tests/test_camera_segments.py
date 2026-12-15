"""Mid-match camera segmentation (web.field.camera_segments) on short synthetic
videos: a textured static "field" seen through a camera viewport that pans /
zooms / gets bumped at known times, with moving blobs as robots in front of it.
Composite = two cameras side by side: ``cam`` (the one that moves) and ``still``
(never moves). No real footage, no network."""
import cv2
import numpy as np
import pytest

from web.field import camera_segments as cs

FPS = 30.0
VW, VH = 480, 272            # one camera tile
WORLD_W, WORLD_H = 900, 600
CAMS = {"cam": ((0, 0, VW, VH), ()), "still": ((VW, 0, VW, VH), ())}
TOL = 0.3                     # localisation tolerance, seconds


def _world(seed=3, tags=False):
    rng = np.random.default_rng(seed)
    w = cv2.GaussianBlur(rng.integers(0, 255, (WORLD_H, WORLD_W, 3), dtype=np.uint8), (0, 0), 3)
    w = cv2.normalize(w, None, 30, 220, cv2.NORM_MINMAX)
    for _ in range(260):                      # structure: rectangles, lines, discs
        x, y = int(rng.integers(0, WORLD_W)), int(rng.integers(0, WORLD_H))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        k = rng.integers(0, 3)
        if k == 0:
            cv2.rectangle(w, (x, y), (x + int(rng.integers(6, 40)), y + int(rng.integers(6, 40))), c, -1)
        elif k == 1:
            cv2.line(w, (x, y), (x + int(rng.integers(-60, 60)), y + int(rng.integers(-60, 60))), c, 2)
        else:
            cv2.circle(w, (x, y), int(rng.integers(3, 15)), c, -1)
    if tags:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        for i, (x, y) in enumerate([(260, 200), (420, 190), (580, 230), (330, 340), (520, 350)]):
            m = cv2.aruco.generateImageMarker(d, 20 + i, 48)
            m = cv2.copyMakeBorder(m, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
            w[y:y + m.shape[0], x:x + m.shape[1]] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return w


def _view(world, dx, dy, zoom=1.0, blur=0):
    """Camera tile looking at the world centre offset by (dx, dy), zoomed about the
    tile centre; ``blur`` = horizontal motion-blur kernel length (px)."""
    cx, cy = WORLD_W / 2 + dx, WORLD_H / 2 + dy
    M = np.float32([[zoom, 0, VW / 2 - zoom * cx], [0, zoom, VH / 2 - zoom * cy]])
    img = cv2.warpAffine(world, M, (VW, VH), flags=cv2.INTER_LINEAR)
    if blur > 1:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur
        img = cv2.filter2D(img, -1, k)
    return img


def _robots(img, t, n=3, seed=0):
    """Moving blobs in front of the camera (they must never read as a move)."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        x0, y0 = rng.uniform(40, VW - 40), rng.uniform(40, VH - 40)
        vx, vy = rng.uniform(-60, 60), rng.uniform(-40, 40)
        x = int((x0 + vx * t) % (VW - 60)) + 30
        y = int((y0 + vy * t) % (VH - 60)) + 30
        col = (40, 40, 200) if i % 2 else (200, 60, 30)
        cv2.rectangle(img, (x - 28, y - 20), (x + 28, y + 20), col, -1)
        cv2.rectangle(img, (x - 28, y + 8), (x + 28, y + 20), (20, 20, 20), -1)
    return img


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _make_video(path, duration_s, pose_fn, tags=False):
    """pose_fn(t) -> (dx, dy, zoom, blur) of ``cam``; ``still`` stays at the origin."""
    world = _world(tags=tags)
    n = int(duration_s * FPS)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * VW, VH))
    assert vw.isOpened()
    for i in range(n):
        t = i / FPS
        dx, dy, z, b = pose_fn(t)
        a = _robots(_view(world, dx, dy, z, b), t, seed=1)
        s = _robots(_view(world, 0, 0), t, seed=2)
        vw.write(np.hstack([a, s]))
    vw.release()
    return n


def _pan(t0, dur, d=(40.0, 12.0), zoom=1.0):
    def pose(t):
        u = _smooth((t - t0) / dur)
        return (d[0] * u, d[1] * u, 1.0 + (zoom - 1.0) * u, 0)
    return pose


def _run(tmp_path, duration_s, pose_fn, tags=False, cfg=None, detect_fn=False):
    p = tmp_path / "v.mp4"
    n = _make_video(p, duration_s, pose_fn, tags=tags)
    res = cs.find_camera_segments(p, CAMS, (0, n - 1), FPS, detect_fn=detect_fn, cfg=cfg)
    return res, n


def _assert_steady(seg, n):
    assert seg.segments == [(0, n - 1)], cs.describe(seg)
    assert seg.gaps == [] and seg.moves == [] and not seg.moved


def _tile(seg):
    """Segments + gaps exactly tile the frame range, in order, disjoint."""
    spans = sorted([tuple(s) for s in seg.segments] + [tuple(g) for g in seg.gaps])
    lo, hi = seg.frame_range
    assert spans[0][0] == lo and spans[-1][1] == hi
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        assert b0 == a1 + 1


# --------------------------------------------------------------------------- video

def test_no_move_with_robots_is_one_segment(tmp_path):
    res, n = _run(tmp_path, 14, lambda t: (0, 0, 1.0, 0))
    for name in CAMS:
        _assert_steady(res[name], n)


def test_single_pan_is_localised(tmp_path):
    T, D = 7.0, 0.6
    res, n = _run(tmp_path, 16, _pan(T, D))
    _assert_steady(res["still"], n)
    seg = res["cam"]
    assert len(seg.moves) == 1, cs.describe(seg)
    m = seg.moves[0]
    assert abs(m["f_move_start"] / FPS - T) <= TOL
    assert abs(m["f_move_end"] / FPS - (T + D)) <= TOL
    assert m["shift_px"] == pytest.approx(np.hypot(40, 12), abs=3)
    assert not m["returned"] and m["method"] == "orb"
    assert len(seg.segments) == 2 and len(seg.gaps) == 1
    g0, g1 = seg.gaps[0]
    assert g0 <= m["f_move_start"] and g1 >= m["f_move_end"]          # padded gap
    assert g0 <= T * FPS and g1 >= (T + D) * FPS                       # covers the pan
    _tile(seg)


def test_two_moves_pan_then_zoom(tmp_path):
    def pose(t):
        dx, dy, _, _ = _pan(5.0, 0.8, d=(-50, 0))(t)
        _, _, z, _ = _pan(12.0, 0.8, d=(0, 0), zoom=1.15)(t)
        return dx, dy, z, 0
    res, n = _run(tmp_path, 18, pose)
    _assert_steady(res["still"], n)
    seg = res["cam"]
    assert len(seg.moves) == 2, cs.describe(seg)
    a, b = seg.moves
    assert abs(a["f_move_start"] / FPS - 5.0) <= TOL and abs(a["f_move_end"] / FPS - 5.8) <= TOL
    assert abs(b["f_move_start"] / FPS - 12.0) <= TOL and abs(b["f_move_end"] / FPS - 12.8) <= TOL
    assert len(seg.segments) == 3
    _tile(seg)


def test_blurred_bump_with_wobble(tmp_path):
    """A knocked camera: 0.3 s jump with heavy motion blur, then a decaying wobble
    for ~0.7 s. The gap must cover bump + wobble; the new segment starts soon after."""
    T = 6.0

    def pose(t):
        u = (t - T) / 0.3
        if t < T:
            return 0, 0, 1.0, 0
        if u < 1:
            return 30 * _smooth(u), 6 * _smooth(u), 1.0, 25
        w = t - T - 0.3
        osc = 4.0 * np.exp(-w / 0.25) * np.sin(2 * np.pi * 4 * w) if w < 0.8 else 0.0
        return 30 + osc, 6, 1.0, 0

    res, n = _run(tmp_path, 14, pose)
    _assert_steady(res["still"], n)
    seg = res["cam"]
    assert len(seg.moves) == 1, cs.describe(seg)
    m = seg.moves[0]
    assert abs(m["f_move_start"] / FPS - T) <= TOL
    # settled after the wobble (~T+1.1) but promptly: not more than ~0.5 s late
    assert T + 0.3 <= m["f_move_end"] / FPS <= T + 1.6
    g0, g1 = seg.gaps[0]
    assert g0 <= T * FPS and g1 >= (T + 0.3) * FPS
    assert m["shift_px"] == pytest.approx(np.hypot(30, 6), abs=3)


def test_slow_creep_accumulates(tmp_path):
    """0.8 px/s creep: no frame-to-frame step ever counts, but the shift vs the
    segment reference reaches move_px and splits the camera."""
    res, n = _run(tmp_path, 20, lambda t: (0.8 * t, 0, 1.0, 0))
    _assert_steady(res["still"], n)
    seg = res["cam"]
    assert seg.moved and len(seg.segments) >= 2, cs.describe(seg)
    # every steady segment stays within ~move_px of its own start
    for a, b in seg.segments:
        assert 0.8 * (b - a) / FPS <= 8.0 + 2.5
    assert sum(g1 - g0 for g0, g1 in seg.gaps) / FPS < 3.0


def test_moving_at_end_leaves_gap_to_hi(tmp_path):
    res, n = _run(tmp_path, 12, lambda t: (0, 0, 1.0, 0) if t < 8 else (25 * (t - 8), 0, 1.0, 0))
    seg = res["cam"]
    assert seg.gaps and seg.gaps[-1][1] == n - 1, cs.describe(seg)
    assert abs(seg.moves[0]["f_move_start"] / FPS - 8.0) <= TOL
    assert seg.segments[-1][1] < 8.0 * FPS


def _out_and_back(t0, dur):
    def pose(t):
        if t0 <= t < t0 + dur:
            return 40 * np.sin(np.pi * (t - t0) / dur), 0, 1.0, 0
        return 0, 0, 1.0, 0
    return pose


def test_out_and_back_excursion_is_a_gap_without_new_reference(tmp_path):
    # spans the 6 s and 8 s coarse samples
    res, n = _run(tmp_path, 16, _out_and_back(5.5, 3.0))
    seg = res["cam"]
    assert len(seg.moves) == 1 and seg.moves[0]["returned"], cs.describe(seg)
    assert abs(seg.moves[0]["f_move_start"] / FPS - 5.5) <= TOL
    assert abs(seg.moves[0]["f_move_end"] / FPS - 8.5) <= TOL + 0.2
    assert len(seg.segments) == 2


def test_out_and_back_between_coarse_samples_is_missed(tmp_path):
    """Known limit: an excursion that leaves and returns between two coarse samples
    (here 6.1-7.3 s, samples at 6 s / 8 s) is invisible to the coarse pass."""
    res, n = _run(tmp_path, 14, _out_and_back(6.1, 1.2))
    assert res["cam"].moves == []


def test_tag_path_on_apriltags(tmp_path):
    """With >= 2 common AprilTags the shift comes from tag centres."""
    res, n = _run(tmp_path, 12, _pan(6.0, 0.5, d=(20, 0)), tags=True, detect_fn=None)
    _assert_steady(res["still"], n)
    seg = res["cam"]
    assert len(seg.moves) == 1, cs.describe(seg)
    m = seg.moves[0]
    assert m["method"] == "tags"
    assert m["shift_px"] == pytest.approx(20, abs=1.5)
    assert abs(m["f_move_start"] / FPS - 6.0) <= TOL


def test_masked_region_is_ignored(tmp_path):
    """A mask over part of the moving tile still registers the rest; a mask
    covering a static overlay keeps it out of the shift."""
    p = tmp_path / "v.mp4"
    n = _make_video(p, 14, _pan(6.0, 0.5))
    cams = {"cam": ((0, 0, VW, VH), ((0, 0, 120, VH),))}
    res = cs.find_camera_segments(p, cams, (0, n - 1), FPS, detect_fn=False)
    assert len(res["cam"].moves) == 1


def test_frame_subrange_and_opencv_decoder(tmp_path):
    p = tmp_path / "v.mp4"
    n = _make_video(p, 16, _pan(9.0, 0.5))
    cfg = cs.SegmentConfig(use_pyav=False)
    lo, hi = int(2 * FPS), int(14 * FPS)
    res = cs.find_camera_segments(p, CAMS, (lo, hi), FPS, detect_fn=False, cfg=cfg)
    seg = res["cam"]
    assert seg.frame_range == (lo, hi) and seg.diag["decoder"] == "opencv"
    assert len(seg.moves) == 1 and abs(seg.moves[0]["f_move_start"] / FPS - 9.0) <= TOL
    assert res["still"].segments == [(lo, hi)]


# --------------------------------------------------------------------------- pure

def _mv(a, b):
    return {"f_move_start": a, "f_move_end": b}


def test_build_segments_tiles_and_pads():
    segs, gaps = cs._build_segments([_mv(100, 130)], 0, 999, min_len=60, pad=10)
    assert gaps == [(90, 140)] and segs == [(0, 89), (141, 999)]


def test_build_segments_folds_short_runs():
    # a 30-frame steady run between two moves folds into one gap
    segs, gaps = cs._build_segments([_mv(100, 130), _mv(161, 200)], 0, 999, min_len=60)
    assert gaps == [(100, 200)] and segs == [(0, 99), (201, 999)]
    # short first / last runs fold too
    segs, gaps = cs._build_segments([_mv(20, 50), _mv(960, 990)], 0, 999, min_len=60)
    assert gaps == [(0, 50), (960, 999)] and segs == [(51, 959)]


def test_build_segments_no_moves():
    assert cs._build_segments([], 5, 50, min_len=10) == ([(5, 50)], [])


def test_describe_and_moved():
    s = cs.CameraSegments("cam", [(0, 99), (141, 299)], [(100, 140)],
                          [{"t_s": 3.3, "f_move_start": 100, "f_move_end": 140, "shift_px": 42.0,
                            "method": "orb", "returned": False, "settled": True}],
                          samples=10, seconds=1.0, fps=30.0)
    assert s.moved and "42 px" in cs.describe(s)
    st = cs.CameraSegments("still", [(0, 299)], [], [], samples=5, seconds=1.0, fps=30.0)
    assert not st.moved and "steady" in cs.describe(st)


def test_mark_coincident():
    moves = {"main": [_mv(100, 110)], "a": [_mv(105, 120), _mv(500, 520)], "b": [_mv(112, 130)]}
    cs._mark_coincident(moves, tol=5)
    assert moves["main"][0]["all_cams"] and sorted(moves["main"][0]["coincident"]) == ["a", "b"]
    assert moves["a"][1]["coincident"] == [] and not moves["a"][1]["all_cams"]


def test_cut_after_small_offset_is_not_skipped(tmp_path):
    """Reference a few px off the rest position, then the tile is replaced by a
    different picture (broadcast re-tile / cut) that never registers: the fine
    scan must not "settle" before the cut and drop the evidence."""
    w1, w2 = _world(seed=3), _world(seed=11)
    p = tmp_path / "v.mp4"
    n = int(14 * FPS)
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * VW, VH))
    for i in range(n):
        t = i / FPS
        dx = 5.0 * _smooth((t - 4.5) / 0.5)          # 5 px nudge: below move_px
        a = _view(w1, dx, 0) if t < 10.1 else _view(w2, 0, 0)
        vw.write(np.hstack([_robots(a, t, seed=1), _robots(_view(w1, 0, 0), t, seed=2)]))
    vw.release()
    res = cs.find_camera_segments(p, CAMS, (0, n - 1), FPS, detect_fn=False)
    seg = res["cam"]
    assert seg.moves, cs.describe(seg)
    assert abs(seg.moves[-1]["f_move_start"] / FPS - 10.1) <= TOL
    assert seg.segments[0][1] < 10.1 * FPS
    assert all(b < 10.1 * FPS or a > 10.1 * FPS + 1 for a, b in seg.segments)
