"""The fuel step's faster paths give the values of the code they replaced.

``loop.floor_fuel`` and ``loop.airborne_60hz`` were sped up without changing any
output; each test here holds one of those rewrites against the original
expression (or against OpenCV) on inputs wide enough to cover every case.
"""
from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

import web.field.fuel_launch as fl
from web.field.airborne_ball_tracker import AirborneTrackerConfig
from web.field.floor_fuel import (
    FloorFuelConfig,
    ViewBEVMap,
    ViewSpec,
    score_yellow_fuel,
    score_yellow_fuel_reference,
)
from web.field.fuel_launch import (
    FuelLaunchConfig,
    FuelLaunchDetector,
    ProjectionMemo,
    _air_fuel_cfg,
    _exceeds_by_more_than_14,
    _yellow_candidates,
    ge_u8,
    project_robot_fallback_box,
    sparse_components,
)
from web.field.yolo_piece_detector import _greedy_merge

from tests.test_floor_fuel import _make_topdown_cal
from tests.test_fuel_launch import _make_side_cal


def _all_colours() -> np.ndarray:
    """Every 8-bit BGR colour once, as a 4096x4096 image."""
    v = np.arange(1 << 24, dtype=np.uint32)
    img = np.empty((1 << 24, 3), np.uint8)
    img[:, 0] = v & 255
    img[:, 1] = (v >> 8) & 255
    img[:, 2] = (v >> 16) & 255
    return img.reshape(4096, 4096, 3)


# --------------------------------------------------------------- yellow score

@pytest.mark.parametrize("cfg", [
    FloorFuelConfig(),
    _air_fuel_cfg(FuelLaunchConfig()),
    FloorFuelConfig(hue_lo_0=10.0, hue_lo_1=17.5, sat_lo=33.3, val_hi=201.7, lab_b_lo=140.2),
], ids=["floor", "launch", "odd-limits"])
def test_table_yellow_score_equals_the_ramp_code_on_every_colour(cfg):
    img = _all_colours()
    assert np.array_equal(score_yellow_fuel(img, cfg), score_yellow_fuel_reference(img, cfg))


def test_yellow_score_does_not_depend_on_where_a_pixel_sits():
    # ViewBEVMap scores a rectangle of the frame in place of the frame: a pixel's
    # score must be the same in a 4096-wide image, a single row and a 5-wide one.
    img = _all_colours()
    cfg = FloorFuelConfig()
    full = score_yellow_fuel(img, cfg).reshape(-1)
    rng = np.random.default_rng(3)
    idx = np.sort(rng.choice(1 << 24, 1_000_003, replace=False))
    px = img.reshape(-1, 3)[idx]
    assert np.array_equal(score_yellow_fuel(px.reshape(1, -1, 3), cfg).reshape(-1), full[idx])
    n5 = (len(idx) // 5) * 5
    assert np.array_equal(score_yellow_fuel(px[:n5].reshape(-1, 5, 3), cfg).reshape(-1), full[idx[:n5]])
    # a rectangle and a strided (non-contiguous) view score like their copies
    full = full.reshape(4096, 4096)
    assert np.array_equal(score_yellow_fuel(img[301:3070, 17:4001], cfg), full[301:3070, 17:4001])
    assert np.array_equal(score_yellow_fuel(img[::7, ::3], cfg), full[::7, ::3])


def _dense_project(vm: ViewBEVMap, bgr: np.ndarray) -> np.ndarray:
    """The field lookup as it was: score the whole frame, then remap."""
    return cv2.remap(score_yellow_fuel(bgr, vm.cfg), vm.map_u, vm.map_v,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


@pytest.mark.parametrize("make_cal", [_make_topdown_cal, _make_side_cal], ids=["topdown", "side"])
def test_field_lookup_scores_only_the_rectangle_it_reads_and_matches_the_dense_pass(make_cal):
    L, W = 16.54, 8.07
    cal = make_cal(L, W)
    w, h = cal.image_size
    cfg = FloorFuelConfig()
    vm = ViewBEVMap(ViewSpec("main", cal), (L, W), cfg)
    r0, r1, c0, c1 = vm._need_box
    assert 0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w
    rng = np.random.default_rng(11)
    for i in range(4):
        # noise in fuel colours so most pixels score above zero, then a second
        # frame through the same (persistent) buffer
        bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        bgr[..., 0] //= 4
        bgr[..., 1] = 180 + bgr[..., 1] // 4
        bgr[..., 2] = 190 + bgr[..., 2] // 4
        if i == 3:
            bgr[:] = 0
        _dens, _vis, bev_y, _clear = vm.project_frame(bgr, return_sub=True)
        want = _dense_project(vm, bgr)
        assert np.array_equal(bev_y, want)
        if i < 3:
            assert float(want.max()) > 0.2


# ------------------------------------------------------------ uint8 thresholds

@pytest.mark.parametrize("thr", [-3.0, 0, 0.0, 0.4, 1, 18.999, 19.0, 19.0001, 24, 24.0,
                                 24.5, 254.5, 255, 255.0, 255.2, 256, 1e9, float("nan"),
                                 float("inf"), float("-inf")])
def test_uint8_threshold_equals_the_float_comparison(thr):
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
    with np.errstate(invalid="ignore"):
        want = arr.astype(np.float64) >= float(thr)
    got = ge_u8(arr, thr)
    assert got.dtype == bool and got.shape == arr.shape
    assert np.array_equal(got, want)


def test_trackers_default_motion_thresholds_are_covered():
    assert FuelLaunchConfig().motion_diff_min == fl.INTERLACE_COMB_DIFF_MIN == 24
    assert AirborneTrackerConfig().motion_diff_min == 19.0


def test_comb_margin_test_equals_the_int16_form_for_every_pair():
    a, b = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8))
    want = a.astype(np.int16) > b.astype(np.int16) + 14
    assert np.array_equal(_exceeds_by_more_than_14(a, b), want)


def test_yellow_candidates_equal_the_per_channel_expression():
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (97, 131, 3), dtype=np.uint8)
    b0, g0, r0 = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    want = (r0 >= 55) & (g0 >= 50) & (cv2.subtract(r0, b0) >= 10) & (cv2.subtract(g0, b0) >= 8)
    assert np.array_equal(_yellow_candidates(img), want)
    roi = img[10:60, 7:99]                      # a view, as the 60 Hz tracker passes
    assert np.array_equal(_yellow_candidates(roi), want[10:60, 7:99])


# -------------------------------------------------------- connected components

def _cc_reference(mask: np.ndarray):
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return (stats[1:n, cv2.CC_STAT_AREA], stats[1:n, cv2.CC_STAT_WIDTH],
            stats[1:n, cv2.CC_STAT_HEIGHT], cent[1:n])


def _assert_cc_equal(mask: np.ndarray) -> int:
    ys, xs = np.nonzero(mask)
    got = sparse_components(ys, xs)
    want = _cc_reference(mask)
    for g, w_ in zip(got, want):
        assert np.array_equal(g, w_)            # exact, centroids included
    return len(want[0])


def test_sparse_components_equal_opencv_on_small_masks_at_any_offset():
    rng = np.random.default_rng(1)
    total = 0
    for i in range(400):
        h, w = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        mask = np.zeros((h + 9, w + 9), np.uint8)
        oy, ox = int(rng.integers(0, 9)), int(rng.integers(0, 9))    # odd and even origins
        mask[oy:oy + h, ox:ox + w] = (rng.random((h, w)) < rng.uniform(0.05, 0.6)) * 255
        total += _assert_cc_equal(mask)
    assert total > 2000
    assert _assert_cc_equal(np.zeros((12, 12), np.uint8)) == 0


def test_sparse_components_equal_opencv_on_frame_sized_masks():
    rng = np.random.default_rng(2)
    for (h, w) in ((723, 1920), (377, 960), (1080, 1920)):
        mask = np.zeros((h, w), np.uint8)
        for _ in range(60):                     # scattered ball-sized blobs, some touching
            cy, cx = int(rng.integers(3, h - 3)), int(rng.integers(3, w - 3))
            cv2.circle(mask, (cx, cy), int(rng.integers(1, 7)), 255, -1)
        mask[rng.integers(0, h, 300), rng.integers(0, w, 300)] = 255   # single pixels
        assert _assert_cc_equal(mask) > 100


def test_sparse_blob_filter_equals_the_full_mask_one():
    rng = np.random.default_rng(6)
    cfg = FuelLaunchConfig()
    n_blobs = 0
    for y_scale, y_offset in ((1.0, 0.0), (2.0, 0.5), (2.0, 1.5)):
        for _ in range(12):
            mask = np.zeros((360, 640), np.uint8)
            for _b in range(25):
                cy, cx = int(rng.integers(5, 355)), int(rng.integers(5, 635))
                axes = (int(rng.integers(1, 12)), int(rng.integers(1, 6)))
                cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)
            ys, xs = np.nonzero(mask)
            want = fl._extract_blobs(mask, cfg, y_scale=y_scale, y_offset=y_offset)
            assert fl._extract_blobs_sparse(ys, xs, cfg, y_scale=y_scale, y_offset=y_offset) == want
            n_blobs += len(want)
    assert n_blobs > 100
    assert fl._extract_blobs_sparse(np.zeros(0, np.int64), np.zeros(0, np.int64), cfg) == []


# ------------------------------------------------------------- piece detector

def _all_pairs_merge(raw_dets, merge_dist_m):
    kept = []
    r2 = merge_dist_m ** 2
    for score, x, y, *_rest in raw_dets:
        if any((x - kx) ** 2 + (y - ky) ** 2 <= r2 for kx, ky, _ks in kept):
            continue
        kept.append((x, y, min(1.0, score)))
    return kept


@pytest.mark.parametrize("merge_dist_m", [0.10, 0.075, 0.5, 0.0, 1e-9])
def test_grid_merge_keeps_the_rows_the_all_pairs_merge_keeps(merge_dist_m):
    rnd = random.Random(7)
    for n in (0, 1, 2, 50, 700):
        dets = []
        for _ in range(n):
            # clustered points, on a lattice of the merge distance so many pairs
            # sit exactly on the radius and on cell borders; negatives included
            x = rnd.choice([rnd.uniform(-1.0, 16.5), round(rnd.uniform(-1, 4) / 0.05) * 0.05])
            y = rnd.choice([rnd.uniform(-1.0, 8.0), round(rnd.uniform(-1, 2) / 0.05) * 0.05])
            dets.append((rnd.uniform(0.1, 1.3), x, y, "view"))
        dets.sort(key=lambda d: -d[0])
        assert _greedy_merge(dets, merge_dist_m) == _all_pairs_merge(dets, merge_dist_m)


# ---------------------------------------------------------- projection memo

def test_projection_memo_returns_what_a_fresh_call_returns():
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    size = tuple(cal.image_size)
    memo = ProjectionMemo(max_entries=8)        # small: the clear-when-full path runs too
    rnd = random.Random(4)
    pts = [(rnd.uniform(-2, L + 2), rnd.uniform(-2, W + 2)) for _ in range(12)]
    for _round in range(3):
        for x, y in pts:
            want = project_robot_fallback_box(cal, x, y, size)
            got = memo.fallback_box(cal, x, y, size)
            assert got == want and (got is None or isinstance(got, list))
            if got is not None:
                got[0] = -1e9                   # a caller editing its list must not reach the memo
                assert memo.fallback_box(cal, x, y, size) == want
            p3 = (x, y, 1.83)
            assert memo.visible(cal, p3, 600.0, size) == cal.field_to_image_visible(
                p3, margin_px=600.0, image_size=size)


# ------------------------------------------------------- launch detector paths

class _StubNet:
    """Stands in for LaunchNet: a fixed function of the clip and scalars."""

    def __call__(self, xb, sb):
        return xb.mean(dim=(1, 2, 3)) * 40.0 - 2.0 + sb.sum(dim=1) * 0.3


class _NoCache(dict):
    def __contains__(self, key) -> bool:        # every lookup misses
        return False


def _net_detector(L, W, cal, **cfg_kw) -> FuelLaunchDetector:
    cfg = FuelLaunchConfig(use_net=False, **cfg_kw)
    det = FuelLaunchDetector((L, W), [ViewSpec("main", cal)], cfg=cfg, alliance_zone_x=4.03)
    det._net_model = _StubNet()
    det._net_device = "cpu"
    return det


def _launch_frames(cal, n: int, t_step: float):
    """(t, frame, prev frame, robots) for ``n`` steps: a blue robot firing, a red
    one beside it that sits out some frames, and one robot with no box."""
    w, h = cal.image_size
    uA, vA = cal.field_to_image((2.5, 4.0, 0.35))
    uB, vB = cal.field_to_image((6.0, 3.0, 0.35))
    boxA = [uA - 35, vA - 35, uA + 35, vA + 35]
    boxB = [uB - 30, vB - 30, uB + 30, vB + 30]
    out = []
    for i in range(n):
        f0 = np.full((h, w, 3), 45, np.uint8)
        f1 = np.full((h, w, 3), 45, np.uint8)
        k = i % 4
        cv2.circle(f0, (int(uA + 8 + 3 * k), int(vA - 60 - 5 * k)), 7, (20, 225, 240), -1)
        cv2.circle(f1, (int(uA + 22 + 3 * k), int(vA - 86 - 5 * k)), 7, (20, 225, 240), -1)
        robots = [{"key": "3128", "alliance": "blue", "x": 2.5, "y": 4.0, "box": boxA}]
        if i % 5 != 3:
            robots.append({"key": "7539", "alliance": "red", "x": 6.0, "y": 3.0, "box": boxB})
        robots.append({"key": "254", "alliance": "red", "x": 12.0, "y": 5.0, "box": None})
        out.append((i * t_step, f1, f0, robots))
    return out


@pytest.mark.parametrize("t_step", [0.1, 1.0 / 60.0], ids=["10fps", "60fps"])
def test_clip_cache_gives_the_states_of_rebuilding_every_clip(t_step):
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    cached, plain = _net_detector(L, W, cal), _net_detector(L, W, cal)
    plain._net_clip_cache = _NoCache()
    builds = {"cached": 0, "plain": 0}
    for name, det in (("cached", cached), ("plain", plain)):
        orig = det._build_net_clip

        def counting(*a, _orig=orig, _name=name, **k):
            builds[_name] += 1
            return _orig(*a, **k)
        det._build_net_clip = counting
    net_seen = False
    for t, f1, f0, robots in _launch_frames(cal, 24, t_step):
        kw = dict(prev_view_frames={"main": f0}, prev_dt_s=1.0 / 60.0)
        st_c = cached.update(t, {"main": f1}, {"main": robots}, **kw)
        st_p = plain.update(t, {"main": f1}, {"main": robots}, **kw)
        assert st_c == st_p
        net_seen = net_seen or any(v.get("net_prob") for v in st_c.values()) or bool(st_c)
    assert net_seen and builds["plain"] > 0
    if t_step < 0.16:        # buffer appended less often than the step: clips are reused
        assert builds["cached"] < builds["plain"]
    else:
        assert builds["cached"] == builds["plain"]


def test_interlace_decision_is_reused_only_when_it_is_the_same_test(monkeypatch):
    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)
    frames = _launch_frames(cal, 6, 0.1)
    calls = []
    real = fl.is_interlaced_frame

    def spy(bgr, *a, **k):
        calls.append(k.get("prev_bgr") is not None)
        return real(bgr, *a, **k)
    monkeypatch.setattr(fl, "is_interlaced_frame", spy)

    def run(det, with_prev=True):
        calls.clear()
        states = []
        for t, f1, f0, robots in frames:
            kw = dict(prev_view_frames={"main": f0}, prev_dt_s=1.0 / 60.0) if with_prev else {}
            states.append(det.update(t, {"main": f1}, {"main": robots}, **kw))
        return states, list(calls)

    # default threshold: the tracklet pass made this decision already
    st_reuse, calls_reuse = run(_net_detector(L, W, cal))
    assert not any(calls_reuse)
    # another motion threshold: the tracklet pass's comb mask is a different one,
    # so the net path runs the test itself, once a frame
    _st, calls_other = run(_net_detector(L, W, cal, motion_diff_min=30.0))
    assert sum(calls_other) == len(frames)

    # and the reused value is the one the call returns
    monkeypatch.setattr(fl, "INTERLACE_COMB_DIFF_MIN", -1)      # forces the fallback call
    st_call, calls_call = run(_net_detector(L, W, cal))
    assert sum(calls_call) == len(frames)
    assert st_reuse == st_call


def test_tracklet_pass_reports_the_interlace_decision_of_the_direct_call():
    rng = np.random.default_rng(9)
    cfg = FuelLaunchConfig()
    base = np.full((360, 640, 3), 50, np.uint8)
    for case in range(6):
        prev, cur = base.copy(), base.copy()
        cx, cy = int(rng.integers(100, 500)), int(rng.integers(120, 300))
        cv2.circle(prev, (cx, cy), 10, (20, 220, 240), -1)
        cv2.circle(cur, (cx + 18, cy - 26), 10, (20, 220, 240), -1)
        frame = cur
        if case % 2:                            # woven fields: a real interlaced frame
            frame = cur.copy()
            frame[1::2] = prev[1::2]
        info: dict = {}
        fl.extract_field_tracklets(frame, cfg, prev_bgr=prev, dt_prev_s=1.0 / 60.0, info=info)
        assert info["interlaced_vs_prev"] == fl.is_interlaced_frame(frame, prev_bgr=prev)


# -------------------------------------------- knob: piece model on a rectangle

def test_rect_imgsz_is_the_smallest_stride_rectangle_at_the_square_scale():
    from web.field.yolo_piece_detector import rect_imgsz
    # 2026 composite: main 1920x723, corners 960x377 -> one 1280x512 batch
    assert rect_imgsz([(723, 1920), (377, 960), (377, 960)], 1280) == (512, 1280)
    assert rect_imgsz([(723, 1920)], 1280) == (512, 1280)
    assert rect_imgsz([(1080, 1080)], 1280) == (1280, 1280)
    assert rect_imgsz([(1920, 1080), (723, 1920)], 1280) == (1280, 1280)      # portrait + landscape
    assert rect_imgsz([(360, 640)], 640) == (384, 640)


def test_piece_detector_asks_for_a_rectangle_only_with_the_knob(monkeypatch):
    from types import SimpleNamespace
    from web.field.yolo_piece_detector import YOLOPieceConfig, YOLOPieceDetector
    from web.job_config import JobConfig

    monkeypatch.delenv("FLOOR_FUEL_YOLO_RECT", raising=False)
    assert JobConfig().floor_fuel_yolo_rect is False
    assert JobConfig({"floor_fuel_yolo_rect": "1"}).floor_fuel_yolo_rect is True
    assert FloorFuelConfig().yolo_piece_rect is False and YOLOPieceConfig().rect is False

    L, W = 16.54, 8.07
    cal = _make_side_cal(L, W)                  # 1280x720 view
    seen = []

    class _Model:
        def predict(self, imgs, **kw):
            seen.append(kw["imgsz"])
            return [SimpleNamespace(boxes=None) for _ in imgs]

    img = np.zeros((cal.image_size[1], cal.image_size[0], 3), np.uint8)
    for rect in (False, True):
        det = YOLOPieceDetector((L, W), [ViewSpec("main", cal)],
                                cfg=YOLOPieceConfig(rect=rect), model=_Model())
        assert det.detect({"main": img}) == ([], None)
    assert seen == [1280, (736, 1280)]
