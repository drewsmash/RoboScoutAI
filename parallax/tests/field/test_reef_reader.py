"""2025 REEF per-frame CORAL reads (web/field/reef_reader.py).

A synthetic pinhole camera stands where the 2025hop left REEF cam is (on the
barge, looking at the blue REEF), so the tests don't need calibration files."""
import cv2
import numpy as np
import pytest

from web.field import reef_geometry as rgeo
from web.field import reef_reader as rr
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel

W, H = 960, 360


def look_at_calib(cam, target, f=660.0, size=(W, H)):
    cam, target = np.asarray(cam, float), np.asarray(target, float)
    z = target - cam
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])                       # world -> camera rows
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    return CameraCalibration(K=K, D=np.zeros(5), rvec=rvec.reshape(3, 1), tvec=tvec.reshape(3, 1),
                             image_size=size, crop_region=(0, 0, *size),
                             field_season="2025-reefscape-welded", mode="pinhole")


@pytest.fixture(scope="module")
def field():
    return FieldModel.load("2025-reefscape-welded")


@pytest.fixture(scope="module")
def slots(field):
    return rgeo.coral_slots(field)


@pytest.fixture(scope="module")
def view():
    calib = look_at_calib([8.8, 4.0, 2.2], [4.5, 4.03, 1.1])
    return rr.View("corner_left", calib, (0, 733), (W, H), (), None, "blue")


@pytest.fixture(scope="module")
def geoms(view, slots):
    return rr.build_geometry(view, slots)


def test_reads_blue_reef_faces_toward_camera(geoms, view):
    keys = {g.key for g in geoms}
    # Head-on face (G/H) and its L4 over-the-top neighbours are read...
    assert {"blue_GL2", "blue_GL3", "blue_GL4", "blue_HL4"} <= keys
    # ...the far face's low levels are not (only L4 is read over the top).
    assert "blue_AL2" not in keys and "blue_BL3" not in keys
    assert all(k.startswith("blue_") for k in keys)          # red REEF is behind the camera


def test_silhouette_mask_inside_projected_box(geoms, slots, view):
    by = {s.key: s for s in slots}
    for g in geoms:
        box = rgeo.image_box(view.calib, by[g.key].coral_points(), pad_px=1.0)
        assert box is not None
        ys, xs = np.nonzero(g.core)
        xs = xs + g.x0 + 0.5
        ys = ys + g.y0 + 0.5
        assert xs.min() >= box[0] and xs.max() <= box[2], g.key
        assert ys.min() >= box[1] and ys.max() <= box[3], g.key
        # The eroded silhouette is a strict part of the box (not the box).
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        assert g.core.sum() < box_area


def test_ring_does_not_touch_any_silhouette(geoms):
    for g in geoms:
        assert not (g.ring & g.core).any()


def test_neighbour_overlap_is_down_weighted(view, slots):
    base = {g.key: g for g in rr.build_geometry(view, slots)}
    key = next(k for k, g in base.items() if g.eff == 1.0 and g.core.sum() > 60)
    g0 = base[key]
    # Pretend another slot covers the left half of G-L3's silhouette.
    p = g0.poly
    xm = float(np.median(p[:, 0]))
    cover = np.array([[p[:, 0].min() - 5, p[:, 1].min() - 5], [xm, p[:, 1].min() - 5],
                      [xm, p[:, 1].max() + 5], [p[:, 0].min() - 5, p[:, 1].max() + 5]])
    g1 = {g.key: g for g in rr.build_geometry(view, slots, extra_overlap_polys=[cover])}[key]
    vals = np.unique(g1.weight[g1.core]).astype(float)
    assert all(np.isclose(v, rr.OVERLAP_WEIGHT) or np.isclose(v, 1.0) for v in vals)
    assert np.isclose(vals, rr.OVERLAP_WEIGHT).any() and np.isclose(vals, 1.0).any()
    assert g1.eff < g0.eff
    # White only in the shared half barely moves the read; white in the clear half does.
    white = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(g1.core)
    shared = g1.weight[ys, xs] < 1
    white[ys[shared] + g1.y0, xs[shared] + g1.x0] = 1.0
    f_shared, _ = rr.read_white(white, [g1])
    white[:] = 0
    white[ys[~shared] + g1.y0, xs[~shared] + g1.x0] = 1.0
    f_clear, _ = rr.read_white(white, [g1])
    assert f_shared[0] < 0.3 < 0.7 < f_clear[0]


def test_read_white_full_and_empty(geoms):
    g = next(g for g in geoms if g.key == "blue_HL4")
    white = np.zeros((H, W), np.float32)
    f_in, f_ring = rr.read_white(white, [g])
    assert f_in[0] == 0 and f_ring[0] == 0
    white[g.y0:g.y1, g.x0:g.x1][g.core] = 1.0
    f_in, f_ring = rr.read_white(white, [g])
    assert f_in[0] == pytest.approx(1.0)
    assert f_ring[0] == 0
    # A white background everywhere (a robot's frame, a white shirt) is
    # cancelled by the ring term.
    white[:] = 1.0
    f_in, f_ring = rr.read_white(white, [g])
    assert rr.slot_score(f_in, f_ring, ring_gain=1.0)[0] == pytest.approx(0.0)


def test_offsets_shift_silhouettes(view, slots):
    g0 = {g.key: g for g in rr.build_geometry(view, slots)}["blue_GL4"]
    off = {"corner_left/blue/L4": (6, -3)}
    g1 = {g.key: g for g in rr.build_geometry(view, slots, offsets=off)}["blue_GL4"]
    assert np.allclose(g1.poly.mean(0) - g0.poly.mean(0), [6, -3], atol=1e-6)


def test_fit_offsets_recovers_shift(view, slots):
    geoms = rr.build_geometry(view, slots)
    truth = {g.key: (g.key.endswith("L4")) for g in geoms}
    white = np.zeros((H, W), np.float32)
    for g in geoms:
        if truth[g.key]:
            ys, xs = np.nonzero(g.core)
            white[np.clip(ys + g.y0 + 4, 0, H - 1), np.clip(xs + g.x0 - 7, 0, W - 1)] = 1.0
    off = rr.fit_offsets([(view, white, geoms, truth)], radius=12)
    assert off["corner_left/blue/L4"] == (-7, 4)


def test_occlusion_robot_between_camera_and_slot(view, geoms):
    key = next(g.key for g in geoms if g.key.endswith("L2") and g.facing > 0.9)
    g = next(g for g in geoms if g.key == key)
    s = next(s for s in rgeo.coral_slots(FieldModel.load("2025-reefscape-welded")) if s.key == key)
    cam = view.cam_pos
    c = s.coral_center()
    toward = (cam[:2] - c[:2]) / np.linalg.norm(cam[:2] - c[:2])
    mid = c[:2] + 0.6 * toward                    # right in front of the face, scoring
    behind = c[:2] - 1.5 * toward
    j = geoms.index(g)
    assert rr.occlusion_flags(view, geoms, [mid])[j]
    assert not rr.occlusion_flags(view, geoms, [behind])[j]
    assert not rr.occlusion_flags(view, geoms, [])[j]


def test_face_change_flags_whole_face_not_single_slot():
    T, N = 40, 8
    face_of = [0] * 6 + [1] * 2
    s = np.zeros((T, N))
    s[20:, 0] = 0.8                     # one CORAL goes on: not a face change
    s[30:33, 1:5] = 0.9                 # four slots of the face jump together: robot
    flags = rr.face_change_flags(s, np.ones((T, N), bool), face_of)
    assert not flags[20, 0]
    assert flags[30, 1:6].all()
    assert not flags[30, 6:].any()


def test_fuse_prefers_weighted_camera():
    a = np.array([[0.9, np.nan]])
    b = np.array([[0.1, 0.4]])
    fused, w = rr.fuse({"a": a, "b": b}, {"a": np.array([[2.0, 0.0]]), "b": np.array([[1.0, 1.0]])})
    assert fused[0, 0] == pytest.approx((0.9 * 2 + 0.1) / 3)
    assert fused[0, 1] == pytest.approx(0.4)
    assert w[0, 0] == pytest.approx(3.0)


def _frame_with_stripes(xs, colour=(200, 40, 200)):
    rng = np.random.default_rng(1)
    im = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    for x0, x1 in xs:
        im[740:1080, x0:x1] = colour
    return im


def test_detect_layout_standard_and_endgame():
    std = _frame_with_stripes([(952, 966)])
    assert rr.detect_layout(std, 960)["layout"] == "standard"
    eg = _frame_with_stripes([(565, 576), (1348, 1360)])
    lay = rr.detect_layout(eg, 960)
    assert lay["layout"] == "endgame"
    assert lay["left_panel"] == (0, 565)
    assert lay["right_panel"] == (1360, 1920)
    assert rr.detect_layout(_frame_with_stripes([]), 960)["layout"] == "other"
    # A full-screen title card on a flat saturated colour is not a layout.
    card = np.zeros((1080, 1920, 3), np.uint8)
    card[:] = (160, 60, 10)
    assert rr.detect_layout(card, 960)["layout"] == "other"


def test_register_panel_recovers_scaled_recrop():
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(0, 255, (347, 965, 3), dtype=np.uint8), (0, 0), 1.2)
    for _ in range(300):        # corners for ORB
        x, y = rng.integers(0, 940), rng.integers(0, 330)
        cv2.rectangle(base, (int(x), int(y)), (int(x) + 12, int(y) + 9),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    s, tx, ty = 1.13, 150.0, -14.0
    M_true = np.array([[s, 0, tx], [0, s, ty]])            # panel -> old crop
    inv = cv2.invertAffineTransform(M_true)
    panel = cv2.warpAffine(base, inv, (565, 347))
    reg = rr.register_panel(base, panel)
    assert reg is not None
    assert reg["scale"] == pytest.approx(s, abs=0.01)
    assert reg["M"][0, 2] == pytest.approx(tx, abs=2.0)
    assert reg["M"][1, 2] == pytest.approx(ty, abs=2.0)


def test_endgame_view_projects_through_panel_transform(view):
    M = np.array([[1.13, 0, 150.0], [0, 1.13, -14.0]])     # panel -> calib pixels
    eg = view.with_panel("@endgame", (0, 733), (565, 347), M)
    assert eg.camera == "corner_left"
    p = np.array([[4.5, 4.03, 1.5]])
    uv_calib, _ = view.project(p)
    uv_panel, _ = eg.project(p)
    assert np.allclose(M[:, :2] @ uv_panel[0] + M[:, 2], uv_calib[0], atol=1e-6)


# ---------------------------------------------------------------- layered (back-face) reads

def _tiny_layers(cover_rows, group_of, n_slots, slot_idx=(0,)):
    """Hand-made Layers: one pixel per group, so per-pixel bools = per-group counts."""
    G, S = len(group_of), len(slot_idx)
    return rr.Layers(view="t", slot_idx=np.asarray(slot_idx, np.int32), keys=[f"s{i}" for i in slot_idx],
                     back=np.zeros(S, bool), facing=np.ones(S), depth=np.ones(S), area=np.ones(S),
                     pix=np.arange(G, dtype=np.int32), gid=np.arange(G, dtype=np.int32),
                     group_of=np.asarray(group_of, np.int32), cover=np.asarray(cover_rows, bool),
                     nearer=np.zeros((S, n_slots), bool), geoms=[])


def test_build_layers_reads_back_faces(view, slots):
    L = rr.build_layers(view, slots)
    keys = list(L.keys)
    # The far face (A/B), missing from the head-on geometry, is read through the REEF...
    assert "blue_AL2" in keys and "blue_BL3" in keys
    assert L.back[keys.index("blue_AL2")] and not L.back[keys.index("blue_GL2")]
    # ...partly behind nearer slots, which the layers know about.
    assert L.nearer[L.back].any()
    # No group is ever "covered" by its own slot, and every pixel has a group.
    own = L.slot_idx[L.group_of]
    assert not L.cover[np.arange(L.n_groups), own].any()
    assert len(L.pix) == len(L.gid) and L.gid.max() < L.n_groups


def test_layer_scores_drop_pixels_shared_with_a_full_slot():
    # Slot 0 has two pixel groups: g0 its own, g1 also inside slot 2's silhouette.
    L = _tiny_layers([[0, 0, 0], [0, 0, 1]], [0, 0], 3)
    usable = np.array([[100, 50], [100, 50]])
    white = np.array([[10, 50], [10, 50]])
    full = np.array([[0, 0, 0], [0, 0, 1]], bool)       # slot 2 empty, then full
    score, ue = rr.layer_scores(L, usable, white, full)
    assert score[0, 0] == pytest.approx(60 / 150)     # slot 2 empty: shared pixels count
    assert score[1, 0] == pytest.approx(10 / 100)     # slot 2 full: its white is not slot 0's
    assert ue[1, 0] == 100
    few, _ = rr.layer_scores(L, np.array([[5, 3]]), np.array([[5, 3]]), np.zeros((1, 3), bool))
    assert np.isnan(few[0, 0])                        # below the usable-pixel floor


def test_persist_buffer_counts_only_white_that_stays():
    L = _tiny_layers([[0], [0]], [0, 0], 1)
    buf = rr.PersistBuffer(L, k=3)
    usable = np.ones(2, bool)
    got = {}
    for n in range(15):
        white = np.array([n == 2, n >= 5])            # px 0: a one-sample glint; px 1: CORAL from n=5
        for n0, w in buf.push(n, white, usable):
            got[n0] = w
    for n0, w in buf.flush():
        got[n0] = w
    assert sorted(got) == list(range(15))
    assert all(int(got[n][0]) == 0 for n in got)
    assert [int(got[n][1]) for n in range(15)] == [0] * 5 + [1] * 10


def test_colour_maps_pipe_white_algae():
    def bgr(h, s, v):
        return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    panel = np.zeros((1, 5, 3), np.uint8)
    panel[0, 0] = bgr(150, 200, 200)                  # REEF pipe purple
    panel[0, 1] = (252, 252, 252)                     # CORAL white
    panel[0, 2] = bgr(90, 150, 200)                   # ALGAE turquoise
    panel[0, 3] = (128, 128, 128)                     # carpet grey
    panel[0, 4] = bgr(20, 35, 235)                    # pale warm highlight: old white, not strict
    white, algae, pipe, strict = rr.colour_maps(panel, purple=True)
    assert pipe[0].tolist() == [True, False, False, False, False]
    assert (algae[0] > 0).tolist() == [False, False, True, False, False]
    assert strict[0].tolist() == [False, True, False, False, False]
    w, usable = rr.layer_maps(strict, algae, pipe)
    assert usable[0].tolist() == [False, True, False, True, True]


def test_empirical_masks_fit_roundtrip_and_endgame_warp(view, slots, tmp_path):
    """Noisy-OR fit recovers shifted real pixels, separates an overlapping front
    blocker's true footprint, round-trips through .npz, and warps into endgame."""
    W0, H0 = view.size
    by_key = {s.key: i for i, s in enumerate(slots)}
    i_front = by_key["blue_GL3"]
    i_back = by_key["blue_BL2"]
    pf = rr.silhouette(view, slots[i_front])
    pb = rr.silhouette(view, slots[i_back])
    assert pf is not None and pb is not None

    # Synthetic real pixels: front is shifted +4 px right; back has an unblocked
    # strip shifted +6 px up-right (so the real back coral peeks out cleanly).
    def shifted_mask(poly, dx, dy):
        m = np.zeros((H0, W0), bool)
        pts = np.round(poly + [dx, dy]).astype(np.int32)
        cv2.fillPoly(m.view(np.uint8), [pts], 1)
        return m

    m_front = shifted_mask(pf, 4, 0)
    m_back = shifted_mask(pb, 6, -4)
    rng = np.random.default_rng(7)
    samples = []
    algae = np.zeros((H0, W0), bool)
    nonblack = np.ones((H0, W0), bool)
    for f_on in (False, True):
        for b_on in (False, True):
            for _ in range(4):
                tr = np.zeros(len(slots), bool)
                tr[i_front] = f_on
                tr[i_back] = b_on
                ws = np.zeros((H0, W0), bool)
                if f_on:
                    ws |= m_front
                if b_on:
                    ws |= m_back
                # Static white background patch far from either slot must be ignored.
                ws[5:15, 5:15] = True
                # Small random pixel noise
                ws ^= (rng.random((H0, W0)) < 0.005)
                samples.append((ws, algae, nonblack, tr))

    emp = rr.fit_empirical_masks(view, slots, samples, search_dilate_px=12, em_iters=14)
    assert emp.fitted[i_front] and emp.fitted[i_back]

    # Round-trip save/load
    p = tmp_path / "emp.npz"
    rr.save_empirical_masks(p, {view.camera: emp})
    emp2 = rr.load_empirical_masks(p)[view.camera]
    assert np.array_equal(emp.sensor, emp2.sensor) and np.array_equal(emp.cover, emp2.cover)

    # Build Layers in standard view: back slot must still read cleanly when front is full!
    L = rr.build_layers_empirical(view, slots, emp2)
    jb = list(L.slot_idx).index(i_back)
    full_only_front = np.zeros((1, len(slots)), bool)
    full_only_front[0, i_front] = True

    # Frame with front=1, back=0 -> low score
    u0, w0 = rr.layer_counts(L, *rr.layer_pixels(L, m_front, nonblack))
    sc0, ue0 = rr.layer_scores(L, u0[None, :], w0[None, :], full_only_front, min_px=4)
    # Frame with front=1, back=1 -> high score
    u1, w1 = rr.layer_counts(L, *rr.layer_pixels(L, m_front | m_back, nonblack))
    sc1, ue1 = rr.layer_scores(L, u1[None, :], w1[None, :], full_only_front, min_px=4)
    assert ue0[0, jb] >= 10 and sc0[0, jb] < 0.15
    assert ue1[0, jb] >= 10 and sc1[0, jb] > 0.85

    # Endgame panel transform: scaled re-crop still maps empirical pixels accurately
    panel_to_calib = np.array([[1.12, 0.0, 40.0], [0.0, 1.12, 10.0]], float)
    eg_view = view.with_panel("@endgame", (0, 733), (760, 310), panel_to_calib)
    L_eg = rr.build_layers_empirical(eg_view, slots, emp2)
    assert i_back in set(L_eg.slot_idx) and i_front in set(L_eg.slot_idx)
    assert len(L_eg.pix) == len(L_eg.gid) and L_eg.gid.max() < L_eg.n_groups
