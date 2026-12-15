"""2025 REEF slot geometry (web/field/reef_geometry.py)."""
import numpy as np
import pytest

from web.field import reef_geometry as rgeo
from web.field.field_model import FieldModel


@pytest.fixture(scope="module")
def field():
    return FieldModel.load("2025-reefscape-welded")


@pytest.fixture(scope="module")
def slots(field):
    return {s.key: s for s in rgeo.coral_slots(field)}


def test_72_slots_with_unique_keys(slots):
    assert len(slots) == 72
    for al in ("blue", "red"):
        for b in rgeo.BRANCH_LETTERS:
            for lv in rgeo.LEVELS:
                assert f"{al}_{b}{lv}" in slots


def test_blue_ab_face_points_at_blue_wall_with_a_on_drivers_left(slots):
    a, b = slots["blue_AL4"], slots["blue_BL4"]
    assert a.normal[0] == pytest.approx(-1.0, abs=1e-6)
    # Blue drivers look +x; their left is +y.
    assert a.tip[1] > b.tip[1]
    assert a.tip[1] - b.tip[1] == pytest.approx(rgeo.PIPE_HALF_SPACING_M * 2, abs=1e-6)
    # Tag 18 sits at x 3.658: the L4 tip is inset 29 mm toward the REEF centre.
    assert a.tip[0] == pytest.approx(3.658 + 0.029, abs=0.002)


def test_red_ab_face_points_at_red_wall_with_a_on_drivers_left(slots):
    a, b = slots["red_AL4"], slots["red_BL4"]
    assert a.normal[0] == pytest.approx(1.0, abs=1e-6)
    assert a.tip[1] < b.tip[1]           # red drivers look -x; their left is -y


def test_letters_run_counter_clockwise_from_above(field):
    for al in ("blue", "red"):
        faces = [f for f in rgeo.reef_faces(field) if f.alliance == al]
        yaws = [np.degrees(np.arctan2(f.normal[1], f.normal[0])) for f in faces]
        steps = [((y2 - y1) % 360) for y1, y2 in zip(yaws, yaws[1:])]
        assert all(s == pytest.approx(60.0, abs=0.5) for s in steps)


def test_blue_c_d_face_is_the_scoring_table_side_toward_blue_wall(slots):
    # Figure 5-8: blue C/D is the lower-left (south-west) face.
    n = slots["blue_CL2"].normal
    assert n[0] < 0 and n[1] < 0


def test_red_is_blue_rotated_180_degrees_about_field_centre(field, slots):
    cx, cy = field.length_m / 2, field.width_m / 2
    for b in rgeo.BRANCH_LETTERS:
        for lv in rgeo.LEVELS:
            bt, rt = slots[f"blue_{b}{lv}"].tip, slots[f"red_{b}{lv}"].tip
            assert rt[0] == pytest.approx(2 * cx - bt[0], abs=0.01)
            assert rt[1] == pytest.approx(2 * cy - bt[1], abs=0.01)
            assert rt[2] == pytest.approx(bt[2])


def test_levels_heights_and_branch_angles(slots):
    s2, s3, s4 = slots["blue_GL2"], slots["blue_GL3"], slots["blue_GL4"]
    assert (s2.tip[2], s3.tip[2], s4.tip[2]) == (0.81, 1.21, 1.83)
    assert np.degrees(np.arcsin(s2.axis[2])) == pytest.approx(35.0)
    assert s4.axis == pytest.approx(np.array([0.0, 0.0, 1.0]))
    # L2/L3 branches point outward (along the face normal) as they rise.
    assert s2.axis[:2] @ s2.normal[:2] > 0


@pytest.mark.parametrize("key", ["red_KL3", "blue_CL4"])
def test_coral_points_lie_on_the_coral_cylinder(slots, key):
    s = slots[key]
    pts = s.coral_points(8)
    assert pts.shape == (16, 3)
    c, a = s.coral_center(), s.coral_axis()
    along = (pts - c) @ a
    radial = np.linalg.norm((pts - c) - np.outer(along, a), axis=1)
    assert np.allclose(np.abs(along), rgeo.CORAL_LEN_M / 2)
    assert np.allclose(radial, rgeo.CORAL_OD_M / 2)


def test_l4_coral_rests_leaning_outward_on_its_vertical_pipe(slots):
    s = slots["red_EL4"]
    a = s.coral_axis()
    tilt = rgeo.CORAL_REST_TILT_DEG["L4"]
    assert 5.0 <= tilt <= 20.0
    # The pipe stays vertical; the CORAL on it leans tilt degrees from it...
    assert s.axis == pytest.approx(np.array([0.0, 0.0, 1.0]))
    assert np.degrees(np.arccos(a[2])) == pytest.approx(tilt)
    # ...straight out from the REEF: its top end moves along the face normal only.
    horiz = a[:2] / np.linalg.norm(a[:2])
    assert horiz @ s.normal[:2] == pytest.approx(1.0)
    # Centre back from the tip along the CORAL and out from the pipe; the top
    # end leans out past the tip.
    back = rgeo.CORAL_CENTER_BACK_M["L4"]
    out = rgeo.CORAL_REST_OUT_M["L4"]
    assert np.allclose(s.coral_center(), s.tip - a * back + s.normal * out)
    top = s.coral_center() + a * rgeo.CORAL_LEN_M / 2
    assert (top - s.tip)[:2] @ s.normal[:2] > 0


def test_l4_coral_hangs_from_the_tip_down_to_the_bend(slots):
    """Slid down the vertical pipe top: the top rim stays at the tip height and
    the lower end reaches the bend (1.42-1.58 m), not floating above it."""
    for key in ("red_EL4", "blue_AL4", "blue_HL4"):
        s = slots[key]
        a, c = s.coral_axis(), s.coral_center()
        top, bot = c + a * rgeo.CORAL_LEN_M / 2, c - a * rgeo.CORAL_LEN_M / 2
        assert abs(top[2] - s.tip[2]) < 0.03
        assert 1.42 <= bot[2] <= 1.60


def test_l2_l3_coral_rests_on_the_branch_axis(slots):
    for key in ("blue_GL2", "red_KL3"):
        s = slots[key]
        assert s.coral_axis() == pytest.approx(s.axis)
        assert np.allclose(s.coral_center(), s.tip - s.axis * rgeo.CORAL_CENTER_BACK_M[s.level])
        assert rgeo.CORAL_REST_OUT_M.get(s.level, 0.0) == 0.0


def test_rest_lean_direction_is_in_the_face_frame(slots, monkeypatch):
    s = slots["blue_AL4"]
    monkeypatch.setitem(rgeo.CORAL_REST_LEAN_DEG, "L4", 90.0)
    a = s.coral_axis()
    left = np.array([s.normal[1], -s.normal[0]])
    assert (a[:2] / np.linalg.norm(a[:2])) @ left == pytest.approx(1.0)
    monkeypatch.setitem(rgeo.CORAL_REST_TILT_DEG, "L4", 0.0)
    assert s.coral_axis() == pytest.approx(s.axis)


def test_trough_zone_per_face(field):
    zones = rgeo.trough_zones(field)
    assert len(zones) == 12
    z = next(z for z in zones if z.alliance == "blue" and z.letters == "AB")
    assert z.corners.shape == (8, 3)
    assert z.corners[:, 2].max() > rgeo.TROUGH_RIM_Z_M


def test_facing_sign(slots):
    s = slots["blue_AL2"]                       # faces -x
    assert rgeo.facing(s, np.array([0.0, s.tip[1], 3.0])) > 0.99
    assert rgeo.facing(s, np.array([9.0, s.tip[1], 3.0])) < -0.99
