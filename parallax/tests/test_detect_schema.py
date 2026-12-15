import numpy as np

from web.field.detect_schema import (
    DetectionSchema,
    box_coverage,
    expand_bumper_to_robot,
    plausible_bumper_box,
    reject_person_candidates,
)


def test_schema_bumper_model_two_class():
    schema = DetectionSchema.from_names({0: "blue_bumper", 1: "red_bumper"})
    assert schema.robot_class_color == {0: "blue", 1: "red"}
    assert schema.fuel_class is None
    assert schema.hub_class is None


def test_schema_legacy_model():
    schema = DetectionSchema.from_names(
        {0: "fuel_ball", 1: "robot", 2: "hub_opening"}
    )
    assert schema.robot_class_color == {1: None}
    assert schema.fuel_class == 0
    assert schema.hub_class == 2


class _FakeDets:
    def __init__(self, boxes, ids, confs):
        self.xyxy = np.array(boxes, float)
        self.class_id = np.array(ids, int)
        self.confidence = np.array(confs, float)

    def __len__(self):
        return len(self.class_id)


def test_split_bumper_only():
    schema = DetectionSchema.from_names({0: "blue_bumper", 1: "red_bumper"})
    detections = _FakeDets(
        [(0, 0, 10, 10), (5, 5, 15, 15)], [1, 0], [0.9, 0.8]
    )
    robots, balls, hubs = schema.split(detections)
    assert robots == [
        ((0.0, 0.0, 10.0, 10.0), "red", 0.9),
        ((5.0, 5.0, 15.0, 15.0), "blue", 0.8),
    ]
    assert balls == []
    assert hubs == []


def test_expand_grows_upward_only():
    assert expand_bumper_to_robot(
        (100, 400, 160, 420), (480, 640, 3), factor=3.0
    ) == (100.0, 360.0, 160.0, 420.0)


def test_expand_clamps_to_frame_top():
    assert expand_bumper_to_robot(
        (0, 30, 50, 60), (480, 640, 3), factor=5.0
    )[1] == 0.0


def test_plausible_bumper_box_rejects_vertical_field_line():
    assert not plausible_bumper_box((100, 100, 130, 280))


def test_plausible_bumper_box_keeps_square_and_wide_bumpers():
    assert plausible_bumper_box((100, 100, 160, 180))
    assert plausible_bumper_box((100, 100, 260, 160))


def test_box_ios_full_containment_is_one():
    from web.field.detect_schema import box_ios
    # smaller box fully inside larger -> IoS == 1.0
    assert box_ios((0, 0, 10, 10), (0, 0, 20, 20)) == 1.0


def test_box_ios_disjoint_is_zero():
    from web.field.detect_schema import box_ios
    assert box_ios((0, 0, 10, 10), (100, 100, 110, 110)) == 0.0


def test_box_ios_partial_overlap():
    from web.field.detect_schema import box_ios
    # overlap 5x10=50; smaller area = 10x10=100 -> 0.5
    assert box_ios((0, 0, 10, 10), (5, 0, 25, 10)) == 0.5


def test_box_coverage_uses_candidate_area_not_smaller_area():
    assert box_coverage((0, 0, 20, 20), (0, 0, 10, 20)) == 0.5


def test_reject_person_candidates_drops_person_shaped_box():
    candidates = [
        ((10, 20, 50, 100), "red"),
        ((100, 100, 180, 180), "blue"),
    ]
    people = [(5, 10, 55, 110)]
    assert reject_person_candidates(candidates, people) == [
        ((100, 100, 180, 180), "blue")
    ]


def test_reject_person_candidates_keeps_partially_occluded_robot():
    candidates = [((0, 0, 100, 100), "red")]
    people = [(0, 0, 30, 100)]
    assert reject_person_candidates(candidates, people) == candidates


def test_merge_no_bumpers_keeps_all_as_unknown():
    from web.field.detect_schema import merge_robot_detections
    fills = [(0, 0, 10, 10), (50, 50, 60, 60)]
    merged = merge_robot_detections([], fills, ios_thresh=0.5)
    assert merged == [
        ((0, 0, 10, 10), "unknown"),
        ((50, 50, 60, 60), "unknown"),
    ]


def test_merge_passes_bumper_entries_through_unchanged():
    from web.field.detect_schema import merge_robot_detections
    bumpers = [((0, 0, 10, 30), "red"), ((40, 0, 50, 30), "blue")]
    merged = merge_robot_detections(bumpers, [], ios_thresh=0.5)
    assert merged == bumpers


def test_merge_suppresses_fill_overlapping_a_bumper():
    from web.field.detect_schema import merge_robot_detections
    bumpers = [((0, 0, 20, 20), "red")]
    fills = [(0, 0, 10, 10),        # IoS 1.0 with the bumper -> dropped
             (100, 100, 120, 120)]  # disjoint -> kept as unknown
    merged = merge_robot_detections(bumpers, fills, ios_thresh=0.5)
    assert merged == [
        ((0, 0, 20, 20), "red"),
        ((100, 100, 120, 120), "unknown"),
    ]


def test_select_gap_fills_caps_per_half():
    from web.field.detect_schema import select_gap_fills
    # blue half already full (3 bumpers) -> no blue fill; red has room for one
    bumper_halves = ["blue", "blue", "blue", "red"]
    unknown_halves = ["blue", "red", "red"]
    # index 0 (blue) rejected; index 1 (red) accepted -> red now 2; index 2 (red) accepted -> red 3
    assert select_gap_fills(bumper_halves, unknown_halves, max_per_half=3) == [1, 2]


def test_select_gap_fills_skips_none_territory():
    from web.field.detect_schema import select_gap_fills
    # an off-field (None) unknown is never selected
    assert select_gap_fills([], [None, "blue"], max_per_half=3) == [1]


def test_select_gap_fills_stops_at_cap_within_unknowns():
    from web.field.detect_schema import select_gap_fills
    # no bumpers; 4 blue unknowns, cap 3 -> first three kept
    assert select_gap_fills([], ["blue"] * 4, max_per_half=3) == [0, 1, 2]


def test_bumper_model_path_prefers_hard_negative_checkpoint(tmp_path):
    from web.app import _resolve_bumper_model_path

    base = tmp_path / "base.pt"
    hardneg = tmp_path / "hardneg.pt"
    base.touch()
    hardneg.touch()

    assert _resolve_bumper_model_path(
        hardneg_path=hardneg, base_path=base
    ) == hardneg


def test_bumper_model_path_falls_back_and_honors_override(tmp_path):
    from web.app import _resolve_bumper_model_path

    base = tmp_path / "base.pt"
    base.touch()
    missing_hardneg = tmp_path / "missing.pt"
    override = tmp_path / "custom.pt"

    assert _resolve_bumper_model_path(
        hardneg_path=missing_hardneg, base_path=base
    ) == base
    assert _resolve_bumper_model_path(
        override=str(override),
        hardneg_path=missing_hardneg,
        base_path=base,
    ) == override


def test_bumper_admissible_accepts_plausible_shape():
    from web.field.detect_schema import bumper_admissible
    # Wide bumper (w/h >= 0.5): admissible regardless of whole-robot boxes.
    assert bumper_admissible((10, 10, 50, 20), []) is True


def test_bumper_admissible_rejects_sliver_without_corroboration():
    from web.field.detect_schema import bumper_admissible
    # Tall sliver (w/h < 0.5), no whole-robot box anywhere near it.
    assert bumper_admissible((10, 10, 14, 30), []) is False
    assert bumper_admissible((10, 10, 14, 30), [(100, 100, 160, 160)]) is False


def test_bumper_admissible_accepts_corroborated_sliver():
    """A ball-occluded bumper fragment fails the shape check but is admitted
    when a whole-robot detection overlaps it — two-detector agreement IS the
    plausibility evidence."""
    from web.field.detect_schema import bumper_admissible
    sliver = (10, 10, 14, 30)            # w/h = 0.2
    whole = (0, 0, 60, 60)               # whole-robot box covering it
    assert bumper_admissible(sliver, [whole]) is True


def test_admit_low_conf_movers_keeps_high_conf_without_probe():
    from web.field.detect_schema import admit_low_conf_movers
    robots = [((0, 0, 10, 10), "red", 0.9), ((20, 0, 30, 10), "blue", 0.25)]
    out = admit_low_conf_movers(robots, conf=0.4, motion_probe=None)
    assert out == [((0, 0, 10, 10), "red", 0.9)]


def test_admit_low_conf_movers_admits_moving_sub_threshold_detection():
    """A blurred fast robot reads low confidence BECAUSE it is moving; the
    motion probe is what proves the sub-threshold band is a robot (qm11 6800:
    red bumper at 0.26-0.34 vs the 0.4 seed conf, whole sweep untracked)."""
    from web.field.detect_schema import admit_low_conf_movers
    robots = [((0, 0, 10, 10), "red", 0.9),
              ((20, 0, 30, 10), "red", 0.26),   # moving -> admit
              ((40, 0, 50, 10), "blue", 0.30)]  # static -> reject
    moving = {(20, 0, 30, 10)}
    out = admit_low_conf_movers(robots, conf=0.4,
                                motion_probe=lambda box: tuple(box) in moving)
    assert ((20, 0, 30, 10), "red", 0.26) in out
    assert all(b != (40, 0, 50, 10) for b, _c, _cf in out)
    assert ((0, 0, 10, 10), "red", 0.9) in out


def test_admit_low_conf_movers_probe_exception_rejects_only_that_box():
    from web.field.detect_schema import admit_low_conf_movers
    def probe(box):
        raise RuntimeError("boom")
    robots = [((0, 0, 10, 10), "red", 0.9), ((20, 0, 30, 10), "red", 0.26)]
    out = admit_low_conf_movers(robots, conf=0.4, motion_probe=probe)
    assert out == [((0, 0, 10, 10), "red", 0.9)]


def test_motion_blob_boxes_finds_moving_robot_ignores_static():
    from web.field.detect_schema import motion_blob_boxes
    rng = np.random.default_rng(42)
    texture = rng.integers(60, 255, size=(100, 140), dtype=np.uint8)
    prev = np.zeros((400, 800), np.uint8)
    cur = np.zeros((400, 800), np.uint8)
    prev[100:200, 300:440] = texture   # textured robot-sized blob...
    cur[100:200, 330:470] = texture    # ...moves 30 px intact
    boxes = motion_blob_boxes(prev, cur)
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    # Blob spans the union of the two positions (plus dilation slack).
    assert x1 <= 310 and x2 >= 460 and y1 <= 110 and y2 >= 190
    assert motion_blob_boxes(prev, prev) == []


def test_motion_blob_boxes_rejects_ball_sized_blobs():
    from web.field.detect_schema import motion_blob_boxes
    prev = np.zeros((400, 800), np.uint8)
    cur = np.zeros((400, 800), np.uint8)
    prev[100:128, 300:328] = 180   # ~28 px ball...
    cur[100:128, 340:368] = 180    # ...flies right
    assert motion_blob_boxes(prev, cur) == []


def test_motion_blob_boxes_rejects_full_frame_change():
    from web.field.detect_schema import motion_blob_boxes
    prev = np.zeros((400, 800), np.uint8)
    cur = np.full((400, 800), 120, np.uint8)  # global light change
    assert motion_blob_boxes(prev, cur) == []


def test_merge_colorless_candidates_dedups_blobs_against_whole_robots():
    from web.field.detect_schema import merge_colorless_candidates
    whole = [(100, 100, 220, 200)]
    blobs = [(110, 105, 215, 195),   # same robot seen by both -> dropped
             (500, 100, 620, 210)]   # blob-only mover -> kept
    out = merge_colorless_candidates(whole, blobs, ios_thresh=0.5)
    assert out == [(100, 100, 220, 200), (500, 100, 620, 210)]


def test_blob_window_open_scopes_to_early_match():
    """Blob seeding is scoped to the opening seconds of the active period —
    that's where the sprint-seeding problem lives; match-long blob admission
    tripled roster churn on qm11 (62->176 candidates, 19->61 objects)."""
    from web.field.detect_schema import blob_window_open
    assert blob_window_open(0.0, 6.0) is True
    assert blob_window_open(5.9, 6.0) is True
    assert blob_window_open(6.1, 6.0) is False
    assert blob_window_open(None, 6.0) is False     # unknown time: closed
    assert blob_window_open(999.0, 0.0) is True     # 0 disables the scope


def test_dedupe_seed_robots_drops_cross_class_double_read():
    """YOLO NMS is per-class: a blurred bumper read as BOTH red and blue
    survives as two near-identical boxes and seeds duplicate SAM objects
    (qm11 seed frame: [486,135,510,189] + [489,134,513,188]). Keep the first
    (highest-confidence) entry regardless of color."""
    from web.field.detect_schema import dedupe_seed_robots
    robots = [((486, 135, 510, 189), "red"),
              ((489, 134, 513, 188), "blue"),    # same robot, other class
              ((700, 200, 760, 260), "blue")]    # distinct robot
    out = dedupe_seed_robots(robots, ios_thresh=0.5)
    assert out == [((486, 135, 510, 189), "red"),
                   ((700, 200, 760, 260), "blue")]


def test_merge_union_extent_adopts_whole_robot_geometry():
    """A blurred bumper expands to a narrow sliver — a poor SAM prompt —
    while the whole-robot detector has the true extent. With union_extent,
    the merged candidate takes the union geometry and keeps the bumper's
    color; the consumed whole box no longer duplicates as an unknown fill."""
    from web.field.detect_schema import merge_robot_detections
    bumper = [((490, 130, 514, 190), "red")]          # 24 px sliver
    whole = [(486, 140, 560, 193)]                    # true robot extent
    merged = merge_robot_detections(bumper, whole, ios_thresh=0.5,
                                    union_extent=True)
    assert merged == [((486, 130, 560, 193), "red")]

    # Default behavior unchanged: bumper box passes through, covered fill dropped.
    legacy = merge_robot_detections(bumper, whole, ios_thresh=0.5)
    assert legacy == [((490, 130, 514, 190), "red")]


def test_motion_diff_zeroes_person_and_ball_motion():
    """Motion is only robot evidence when it's the ROBOT moving: a human
    walking in front of the bump (or balls rolling) lights up the raw diff
    and got static equipment admitted as a robot (qm11 union run). Person
    and ball detection regions are zeroed before scoring."""
    from web.field.detect_schema import motion_diff, diff_box_energy
    rng = np.random.default_rng(7)
    prev = np.zeros((200, 400), np.uint8)
    cur = np.zeros((200, 400), np.uint8)
    # A "human" strides across the bump region (50..110): bright texture
    # appears there in cur only.
    cur[40:120, 50:110] = rng.integers(80, 255, size=(80, 60), dtype=np.uint8)
    # A robot moves elsewhere.
    cur[40:120, 250:320] = rng.integers(80, 255, size=(80, 70), dtype=np.uint8)
    person_boxes = [(45, 30, 115, 130)]
    diff = motion_diff(prev, cur, exclude_boxes=person_boxes)
    bump_box = (40, 30, 120, 130)
    robot_box = (240, 30, 330, 130)
    assert diff_box_energy(diff, bump_box) < 0.01, \
        "person-attributed motion must not back the bump"
    assert diff_box_energy(diff, robot_box) > 0.05
    assert diff_box_energy(diff, (5, 5, 5, 5)) == 0.0


def test_motion_blob_boxes_excludes_person_regions():
    from web.field.detect_schema import motion_blob_boxes
    rng = np.random.default_rng(9)
    prev = np.zeros((400, 800), np.uint8)
    cur = np.zeros((400, 800), np.uint8)
    cur[100:220, 100:200] = rng.integers(80, 255, size=(120, 100), dtype=np.uint8)  # person
    cur[100:220, 500:620] = rng.integers(80, 255, size=(120, 120), dtype=np.uint8)  # robot
    boxes = motion_blob_boxes(prev, cur, exclude_boxes=[(95, 95, 205, 225)])
    assert len(boxes) == 1
    assert boxes[0][0] >= 480, "only the robot blob survives"


def test_partition_low_conf_movers_separates_tiers():
    """Motion-admitted detections are a subordinate evidence tier: strong
    YOLO hits must never compete with them for seats. partition keeps the
    two groups separate; admit_low_conf_movers stays the flat union."""
    from web.field.detect_schema import partition_low_conf_movers
    robots = [((0, 0, 10, 10), "red", 0.9),
              ((20, 0, 30, 10), "red", 0.26),
              ((40, 0, 50, 10), "blue", 0.30)]
    moving = {(20, 0, 30, 10), (40, 0, 50, 10)}
    strong, motion = partition_low_conf_movers(
        robots, conf=0.4, motion_probe=lambda b: tuple(b) in moving)
    assert strong == [((0, 0, 10, 10), "red", 0.9)]
    assert motion == [((20, 0, 30, 10), "red", 0.26),
                      ((40, 0, 50, 10), "blue", 0.30)]


def test_dedupe_against_drops_boxes_covered_by_kept():
    from web.field.detect_schema import dedupe_against
    kept = [(100, 100, 200, 200)]
    cands = [((110, 110, 190, 190), "red"),   # covered -> dropped
             ((400, 100, 480, 200), "blue")]  # clear -> kept
    assert dedupe_against(cands, kept, ios_thresh=0.5) == [
        ((400, 100, 480, 200), "blue")]


def test_dedupe_against_inflate_drops_adjacent_motion_hint():
    """A motion hint ADJACENT to a YOLO robot is usually that robot's own
    spillover (balls it is ejecting, its blur trail) — qm11: a second box
    seeded beside 3181 and two slots fought over one robot. Inflating the
    kept boxes before the IoS test absorbs adjacency; a genuinely separate
    candidate farther away still survives."""
    from web.field.detect_schema import dedupe_against
    kept = [(611, 153, 685, 285)]
    adjacent = ((683, 213, 766, 286), "unknown")   # 2 px overlap
    distant = ((830, 213, 900, 286), "unknown")
    out = dedupe_against([adjacent, distant], kept, ios_thresh=0.5)
    assert adjacent in out                          # plain IoS: survives
    out = dedupe_against([adjacent, distant], kept, ios_thresh=0.1,
                         inflate=0.25)
    assert adjacent not in out
    assert distant in out


def test_reject_ball_pile_candidates_drops_ball_covered_fill():
    """The whole-robot class fires on dense ball piles (qm11 fi-67: a strong
    colorless fill seeded beside 3181 over the balls it ejected, and two
    slots fought over one robot). A COLORLESS candidate mostly covered by
    ball detections is a ball pile; a bumper-colored candidate keeps its
    seat regardless (robots legitimately carry/eject balls)."""
    from web.field.detect_schema import reject_ball_pile_candidates
    balls = [(690, 220, 720, 250), (715, 240, 745, 270), (735, 215, 765, 245),
             (695, 255, 725, 285)]
    pile = ((683, 213, 766, 286), "unknown", True)
    robot_fill = ((500, 150, 590, 280), "unknown", True)   # one stray ball
    colored = ((683, 213, 766, 286), "red", True)          # bumper evidence
    out = reject_ball_pile_candidates(
        [pile, robot_fill, colored], balls, coverage_thresh=0.5)
    assert pile not in out
    assert robot_fill in out
    assert colored in out


def test_schema_unified_five_class_split_separates_bumpers_and_whole_robots():
    schema = DetectionSchema.from_names({
        0: "fuel_ball",
        1: "robot",
        2: "hub_opening",
        3: "blue_bumper",
        4: "red_bumper",
    })
    assert schema.is_unified is True
    assert DetectionSchema.from_names({0: "blue_bumper", 1: "red_bumper"}).is_unified is False
    assert DetectionSchema.from_names({0: "fuel_ball", 1: "robot", 2: "hub_opening"}).is_unified is False

    dets = _FakeDets(
        [
            (10, 10, 20, 20),    # fuel_ball
            (100, 100, 220, 240),  # whole robot
            (300, 20, 380, 90),  # hub_opening
            (110, 200, 210, 235),  # blue_bumper
            (410, 200, 510, 235),  # red_bumper
        ],
        [0, 1, 2, 3, 4],
        [0.9, 0.85, 0.7, 0.8, 0.75],
    )
    bumpers, wholes, balls, hubs = schema.split_unified(dets)
    assert bumpers == [
        ((110.0, 200.0, 210.0, 235.0), "blue", 0.8),
        ((410.0, 200.0, 510.0, 235.0), "red", 0.75),
    ]
    assert wholes == [((100.0, 100.0, 220.0, 240.0), 0.85)]
    assert balls == [(10.0, 10.0, 20.0, 20.0)]
    assert hubs == [(300.0, 20.0, 380.0, 90.0)]


def test_infer_det_imgsz_and_unified_option_c_routing(monkeypatch):
    from pathlib import Path
    from unittest.mock import MagicMock, patch
    import supervision as sv
    import web.app as app_mod

    monkeypatch.delenv("FRC_MAIN_DET_IMGSZ", raising=False)
    monkeypatch.delenv("FRC_CORNER_DET_IMGSZ", raising=False)
    assert app_mod._infer_det_imgsz(Path("runs/train/det_v5_yolo26l_1280/weights/best.pt")) == 960
    assert app_mod._infer_det_imgsz(Path("runs/train/det_v5_rtdetrl_1024/weights/best.pt")) == 1024
    assert app_mod._infer_det_imgsz(Path("runs/train/det_v4_yolo26l_synth/weights/best.pt")) == 960
    assert app_mod._infer_det_imgsz(Path("runs/train/det_v4_rtdetrl_1024/weights/best.pt")) == 1024
    assert app_mod._infer_det_imgsz(Path("runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt")) is None

    unified_names = {
        0: "fuel_ball", 1: "robot", 2: "hub_opening",
        3: "blue_bumper", 4: "red_bumper",
    }
    main_calls = []
    corner_calls = []

    def _main_model(frame, conf=0.0, verbose=False, imgsz=None):
        main_calls.append((conf, imgsz))
        return [sv.Detections(
            xyxy=np.array([
                [100, 260, 200, 300],   # blue_bumper -> expanded 3x upward to y1=180
                [400, 150, 500, 290],   # whole robot (no bumper) -> kept unexpanded!
            ], np.float32),
            class_id=np.array([3, 1], np.int32),
            confidence=np.array([0.85, 0.80], np.float32),
        )]

    def _corner_model(frame, conf=0.0, verbose=False, imgsz=None):
        corner_calls.append((conf, imgsz))
        return [sv.Detections(
            xyxy=np.array([[200, 250, 320, 290]], np.float32),
            class_id=np.array([4], np.int32),
            confidence=np.array([0.90], np.float32),
        )]

    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.config = app_mod.JobConfig({"motion_gated_conf": False, "motion_seed_blobs": False, "start_zone_seed": False})
    job.model = _main_model
    job.bumper_model = _main_model
    job.det_schema = DetectionSchema.from_names(unified_names)
    job.main_det_imgsz = 960
    job.corner_model = _corner_model
    job.corner_det_schema = DetectionSchema.from_names(unified_names)
    job.corner_det_imgsz = 1024
    job.person_model = lambda frame, **kw: [sv.Detections.empty()]

    frame = np.zeros((480, 960, 3), np.uint8)
    with patch.object(sv.Detections, "from_ultralytics", side_effect=lambda x: x):
        main_out = job._robot_seed_candidates(frame, conf=0.4, view_name="main")
        corner_out = job._robot_seed_candidates(frame, conf=0.4, view_name="corner_left")

    # Main ran ONCE at imgsz=960, expanded the blue bumper (y1=300-3*40=180),
    # and kept the whole-robot box UNEXPANDED as color="unknown".
    assert len(main_calls) == 1 and main_calls[0][1] == 960
    assert len(main_out) == 2
    assert main_out[0] == ((100.0, 180.0, 200.0, 300.0), "blue", True)
    assert main_out[1] == ((400.0, 150.0, 500.0, 290.0), "unknown", True)

    # Corner routed to corner_model ONCE at imgsz=1024.
    assert len(corner_calls) == 1 and corner_calls[0][1] == 1024
    assert len(corner_out) == 1
    assert corner_out[0][1] == "red"


def test_coalesce_spanning_bumpers_collapses_split_l_shape():
    """Real f=3357 corner_right / f=2800 main regression: two high-conf split
    bumper faces + one lower-conf spanning bumper must collapse into ONE full
    bumper keeping max confidence."""
    from web.field.detect_schema import coalesce_spanning_bumpers

    left_face = ((70.3, 95.3, 92.6, 111.0), "red", 0.89)
    right_face = ((108.4, 89.9, 128.0, 108.1), "red", 0.87)
    full_span = ((70.1, 88.5, 128.3, 110.7), "red", 0.34)
    other = ((355.4, 89.0, 411.9, 111.1), "red", 0.94)
    out = coalesce_spanning_bumpers([other, left_face, right_face, full_span])
    assert len(out) == 2
    assert out[0] == other
    assert out[1][0] == full_span[0]
    assert out[1][1] == "red"
    assert out[1][2] == 0.89


def test_anchor_bumpers_to_whole_robots_merges_two_faces_into_one_robot():
    """Two same-color bumper faces inside one covering whole-robot box must
    emit ONE single colored robot box with the true robot extent."""
    from web.field.detect_schema import anchor_bumpers_to_whole_robots

    bumpers = [
        ((17.2, 282.4, 75.9, 309.7), "blue", 0.87),
        ((79.7, 270.5, 115.6, 299.1), "blue", 0.85),
        ((500.0, 200.0, 560.0, 230.0), "red", 0.90),  # no whole box -> stays
    ]
    wholes = [
        ((16.9, 233.0, 116.0, 309.0), 0.77),          # covers both blue faces
        ((700.0, 150.0, 780.0, 250.0), 0.80),         # uncolored gap fill
    ]
    anchored, rem_b, rem_w = anchor_bumpers_to_whole_robots(bumpers, wholes)
    assert len(anchored) == 1
    assert anchored[0][1] == "blue"
    assert anchored[0][0] == (16.9, 233.0, 116.0, 309.7)
    assert anchored[0][2] == 0.87
    assert rem_b == [bumpers[2]]
    assert rem_w == [wholes[1][0]]
