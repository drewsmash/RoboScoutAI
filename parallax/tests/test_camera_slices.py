"""camera_segments job integration (docs/mid-match-camera-moves-2026-11.md sections
2-4): view slices (CameraView windows, view_stride start_frame, _frame_views,
analysis prefetch, blind-zone phases, endgame intersect), the per-segment corner /
main calibration step (find_camera_segments + corner_step mocked), auto_segment
versions never becoming an epoch, and the HUD (hud_static, renderer helpers).
The segmentation module itself (web/field/camera_segments.py) is mocked."""
import copy
import importlib
import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest

from web.analysis_prefetch import MISS, AnalysisPrefetcher
from web.field import corner_per_match as cpm
from web.field import store as field_store
from web.field.camera_view import CameraView, camera_of, is_main_camera, slice_name
from web.field.field_model import FieldModel
from web.field.match_order import SEGMENT_METHOD, is_segment_version, select_epoch
from web.field.view_stride import build_view_frame_plan
from tests._field_synth import truth_pinhole_camera

FM = FieldModel.load("2026-rebuilt-welded")
CROP = (0, 0, 1920, 1080)
BASE = truth_pinhole_camera()
MOVED = truth_pinhole_camera(target=(10.0, 4.03, 0.0))


# ------------------------------------------------------------ naming / windows

def test_slice_names_and_physical_camera():
    assert slice_name("corner_left", 0) == "corner_left"
    assert slice_name("corner_left", 2) == "corner_left~2"
    assert camera_of("corner_left~2") == "corner_left" and camera_of("main") == "main"
    assert is_main_camera("main~1") and not is_main_camera("corner_left")
    v = CameraView("corner_left~1", CROP, (), None, camera="corner_left")
    assert v.physical_camera == "corner_left" and camera_of(v) == "corner_left"
    assert CameraView("main", CROP, (), None).physical_camera == "main"


def test_active_at_honours_from_and_until():
    v = CameraView("c~1", CROP, (), None, active_until_frame=50, active_from_frame=20)
    assert [v.active_at(f) for f in (19, 20, 49, 50)] == [False, True, True, False]
    assert CameraView("c", CROP, (), None).active_at(0)


# ------------------------------------------------------------------ view_stride

FRAMES = list(range(0, 200, 10))          # kept frames 0..190, prompt idx 3 (frame 30)


def test_plan_without_start_frame_is_unchanged():
    old = build_view_frame_plan(FRAMES, 3, 2, end_frame=100)
    assert old.source_frames == [10, 30, 50, 70, 90] and old.prompt_idx == 1


def test_plan_start_frame_prompt_inside_window():
    p = build_view_frame_plan(FRAMES, 3, 1, start_frame=20, end_frame=60)
    assert p.source_frames == [20, 30, 40, 50]
    assert p.source_frames[p.prompt_idx] == 30          # global prompt kept


def test_plan_start_frame_prompt_before_window():
    p = build_view_frame_plan(FRAMES, 3, 2, start_frame=100, end_frame=160)
    # stride 2 phase-aligned to the global prompt (odd indices): 110, 130, 150
    assert p.source_frames == [110, 130, 150]
    assert p.prompt_idx == 0 and p.source_to_local[110] == 0   # nearest to frame 30


def test_plan_start_frame_prompt_after_window():
    p = build_view_frame_plan(FRAMES, 15, 1, start_frame=20, end_frame=60)
    assert p.source_frames == [20, 30, 40, 50]
    assert p.source_frames[p.prompt_idx] == 50          # last kept frame before 150


def test_plan_empty_window_raises():
    with pytest.raises(ValueError):
        build_view_frame_plan(FRAMES, 3, 1, start_frame=101, end_frame=105)


# ------------------------------------------------------------------- prefetch

def test_prefetch_skips_views_outside_their_window():
    frames = [(f, np.full((8, 8, 3), f, np.uint8)) for f in (10, 20, 30, 40)]
    seen = []

    def setup():
        return None, lambda fr: seen.append(int(fr[0, 0, 0])) or [int(fr[0, 0, 0])]
    pf = AnalysisPrefetcher(lambda: iter(frames), overhead_height=4,
                            views=[("main", lambda f: f, None),
                                   ("c", lambda f: f, 30),            # until 30
                                   ("c~1", lambda f: f, None, 30)],   # from 30
                            ocr_frames=set(), setup_gpu=setup, log=lambda *_: None)
    pf.run()
    assert pf.take_person(20, "c") == [20] and pf.take_person(30, "c") is MISS
    assert pf.take_person(20, "c~1") is MISS and pf.take_person(30, "c~1") == [30]
    assert pf.take_person(40, "main") == [40]


# ------------------------------------------------------------ job fixtures

@pytest.fixture
def app_mod(tmp_path, monkeypatch):
    mod = importlib.import_module("web.app")
    monkeypatch.setattr(field_store, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(mod, "_auto_calib_judge", lambda: None)
    return mod


def _bare_job(app_mod, views, overrides=None):
    from web.job_config import JobConfig
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.config = JobConfig(overrides or {})
    job.views = views
    job.timings = {}
    return job


def test_frame_views_and_main_view_at(app_mod):
    m0 = CameraView("main", CROP, (), BASE, active_from_frame=0, active_until_frame=100,
                    camera="main")
    m1 = CameraView("main~1", CROP, (), MOVED, active_from_frame=130, camera="main")
    c = CameraView("corner_left", CROP, (), BASE, active_until_frame=60)
    c1 = CameraView("corner_left~1", CROP, (), MOVED, active_from_frame=80,
                    camera="corner_left")
    job = _bare_job(app_mod, [m0, m1, c, c1])
    job.calib = BASE
    names = lambda f: [v.name for v in app_mod.InferenceJob._frame_views(job, f)]
    assert names(10) == ["main", "corner_left"]
    assert names(70) == ["main"]
    assert names(110) == ["corner_left~1"]          # main gap
    assert names(130) == ["main~1", "corner_left~1"]
    assert job._main_view_at(110) is None and job._main_view_at(140) is m1
    assert job._main_view_name_at(110) == "main" and job._main_view_name_at(140) == "main~1"
    # knob off / main not sliced: self.calib everywhere
    assert job._main_calib_at(140) is BASE
    job._main_sliced = True
    assert job._main_calib_at(140) is MOVED and job._main_calib_at(110) is None
    assert job._main_calib_at(None) is BASE
    # HUD panels: one per physical corner camera, the active / latest slice
    assert [v.name for v in job._panel_views(10)] == ["corner_left"]
    assert [v.name for v in job._panel_views(70)] == ["corner_left"]
    assert [v.name for v in job._panel_views(90)] == ["corner_left~1"]


def test_endgame_cutoff_intersects_existing_window(app_mod):
    c0 = CameraView("corner_left", CROP, (), BASE, active_until_frame=50)
    c1 = CameraView("corner_left~1", CROP, (), BASE, active_from_frame=60,
                    camera="corner_left")
    m1 = CameraView("main~1", CROP, (), BASE, active_from_frame=60, camera="main")
    job = _bare_job(app_mod, [CameraView("main", CROP, (), BASE), m1, c0, c1])
    job.endgame_cutoff = {"cutoff_frame": 200, "cutoff_s": 200.0, "method": "match_clock"}
    app_mod.InferenceJob._apply_endgame_corner_cutoff(job)
    assert c0.active_until_frame == 50                  # never widened
    assert c1.active_until_frame == 200
    assert m1.active_until_frame is None                # main slices untouched


class _Zone:
    def __init__(self, names):
        self.names = names

    def describe(self):
        return ",".join(self.names)

    def summary(self):
        return {"views": self.names}


def test_blind_zone_phases_follow_slice_windows(app_mod, monkeypatch):
    cal = SimpleNamespace(camera_center=(0.0, 0.0, 5.0))
    m = CameraView("main", CROP, (), cal)
    c0 = CameraView("corner_left", CROP, (), cal, active_from_frame=10,
                    active_until_frame=100, camera="corner_left")
    c1 = CameraView("corner_left~1", CROP, (), cal, active_from_frame=150,
                    camera="corner_left")
    job = _bare_job(app_mod, [m, c0, c1], {"blind_zone_coast": True})
    job.field_tracker = SimpleNamespace(blind_zone=None)
    job.field_dims = (16.5, 8.0)
    job.processing_ranges = [(10, 300)]
    monkeypatch.setattr(app_mod.InferenceJob, "_blind_zone_for",
                        lambda self, vs: _Zone(sorted(v.name for v in vs)))
    app_mod.InferenceJob._init_blind_zone(job)
    phases = job._blind_zone_record["phases"]
    assert [(p["from_frame"], p["views"]) for p in phases] == [
        (None, ["corner_left", "main"]), (100, ["main"]),
        (150, ["corner_left~1", "main"])]
    assert job.field_tracker.blind_zone.names == ["corner_left", "main"]


# ------------------------------------------------------- the segmentation step

@dataclass
class _Segs:
    camera: str
    segments: list
    gaps: list = field(default_factory=list)
    moves: list = field(default_factory=list)
    samples: int = 10
    seconds: float = 1.0

    @property
    def moved(self):
        return len(self.segments) > 1 or bool(self.gaps)


@dataclass
class _SegCfg:
    move_px: float = 8.0
    min_segment_s: float = 4.0


def _fake_segments_module(monkeypatch, result, calls=None):
    mod = types.ModuleType("web.field.camera_segments")
    mod.SegmentConfig = _SegCfg

    def find(video, cams, frame_range, fps, detect_fn=None, cfg=None):
        if calls is not None:
            calls.append((sorted(cams), tuple(frame_range), cfg))
        return {k: v for k, v in result.items() if k in cams}
    mod.find_camera_segments = find
    monkeypatch.setitem(sys.modules, "web.field.camera_segments", mod)
    return mod


def _seg_job(app_mod, tmp_path, overrides=None):
    overrides = {"camera_segments": True, **(overrides or {})}
    job = _bare_job(app_mod, [CameraView("main", (0, 0, 1920, 723), (), BASE),
                              CameraView("corner_left", CROP, (), BASE)], overrides)
    job.event_key, job.match_key = "evt", "evt_qm5"
    job.processing_ranges = [(0, 299)]
    job.video_fps = 10.0
    job.video_path = str(tmp_path / "evt_qm5.mp4")
    job.field_model = FM
    job.calib = BASE
    job._calib_version_id = "m0"
    v0 = field_store.save_version("evt", "corner_left", BASE)
    job._view_selection = {"corner_left": v0}
    return job, v0


def _outcomes_by_range(table):
    """corner_step fake: outcome by the segment frame range it is called with."""
    calls = []

    def fake(video, mk, cam, crop, masks, fm, epoch, frange, fps, cfg, **k):
        calls.append((cam, tuple(frange), cfg.detect_motion))
        status = table[tuple(frange)]
        cal = copy.deepcopy(MOVED) if status == "adopted" else None
        return cpm.CornerOutcome(status, f"fake {status}", epoch["version_id"], cal,
                                 {"check_best_m": 0.5}, overlay=np.zeros((8, 8, 3), np.uint8),
                                 seconds=0.1)
    return fake, calls


def test_knob_off_never_segments(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path, {"camera_segments": False})
    mod = types.ModuleType("web.field.camera_segments")
    monkeypatch.setitem(sys.modules, "web.field.camera_segments", mod)   # no attributes
    before = list(job.views)
    assert app_mod.InferenceJob._camera_segment_step(job) == {}
    assert job.views == before and "camera_segments" not in job.timings
    assert job._camera_segments_record is None and not job._main_sliced
    assert "camera_segments" not in app_mod.InferenceJob._replay_provenance(job)


def test_corner_segments_with_dropped_middle(app_mod, tmp_path, monkeypatch):
    job, v0 = _seg_job(app_mod, tmp_path)
    calls = []
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 299)]),
        "corner_left": _Segs("corner_left", [(0, 99), (120, 199), (220, 299)],
                             gaps=[(100, 119), (200, 219)])}, calls)
    fake, cs_calls = _outcomes_by_range({(0, 99): "kept", (120, 199): "dropped",
                                         (220, 299): "adopted"})
    monkeypatch.setattr(cpm, "corner_step", fake)
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert calls[0][0] == ["corner_left", "main"] and calls[0][1] == (0, 299)
    assert calls[0][2].move_px == 8.0 and calls[0][2].min_segment_s == 4.0
    assert [c[2] for c in cs_calls] == [False, False, False]    # motion detection off
    names = [(v.name, v.active_from_frame, v.active_until_frame) for v in job.views]
    assert names == [("main", None, None), ("corner_left", 0, 100),
                     ("corner_left~2", 220, 300)]
    c0, c2 = job.views[1], job.views[2]
    assert c0.calibration is BASE and c0.camera == "corner_left"
    assert c2.calibration is not BASE and c2.camera == "corner_left"
    assert [s["status"] for s in out["corner_left"]] == ["kept", "dropped", "adopted"]
    # the LAST segment's adoption is the usual per-match epoch anchored here
    vs = field_store.load_versions("evt", "corner_left")
    new = select_epoch(vs, "evt_qm5")
    assert new["source"]["method"] == "auto_per_match"
    assert new["source"]["segment"] == {"match_key": "evt_qm5", "from_frame": 220,
                                        "until_frame": 300}
    assert job._view_selection["corner_left"] == new["version_id"]
    log = field_store.load_permatch_log("evt", "corner_left")["evt_qm5"]
    assert log["status"] == "adopted" and log["version_id"] == new["version_id"]
    assert [s["status"] for s in log["segments"]] == ["kept", "dropped", "adopted"]
    assert log["segments"][0]["version_id"] == v0 and log["gaps"] == [[100, 119], [200, 219]]
    assert job._camera_gaps == {"corner_left": [(100, 119), (200, 219)]}
    assert "corner_left~2" in job._camera_centers_xy and job.timings["camera_segments"] >= 0
    prov = app_mod.InferenceJob._replay_provenance(job)
    assert prov["camera_segments"]["cameras"]["corner_left"]["status"] == "sliced"
    assert prov["camera_segments"]["cameras"]["main"]["status"] == "steady"
    # the corner step skips the segmented corner and keeps its outcome
    monkeypatch.setattr(cpm, "corner_step", lambda *a, **k: pytest.fail("must not run"))
    res = app_mod.InferenceJob._corner_per_match_step(job)
    assert res["corner_left"]["status"] == "adopted"
    assert [s["status"] for s in res["corner_left"]["segments"]] == ["kept", "dropped",
                                                                     "adopted"]
    assert [v.name for v in job.views] == ["main", "corner_left", "corner_left~2"]


def test_earlier_adopted_segment_is_auto_segment_not_epoch(app_mod, tmp_path, monkeypatch):
    job, v0 = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "corner_left": _Segs("corner_left", [(0, 99), (120, 299)], gaps=[(100, 119)])})
    fake, _ = _outcomes_by_range({(0, 99): "adopted", (120, 299): "kept"})
    monkeypatch.setattr(cpm, "corner_step", fake)
    out = app_mod.InferenceJob._camera_segment_step(job)
    seg_vid = out["corner_left"][0]["version_id"]
    vs = field_store.load_versions("evt", "corner_left")
    seg = next(v for v in vs if v["version_id"] == seg_vid)
    assert seg["source"]["method"] == SEGMENT_METHOD and is_segment_version(seg)
    assert select_epoch(vs, "evt_qm5")["version_id"] == v0
    assert select_epoch(vs, None)["version_id"] == v0
    assert [v.name for v in job.views] == ["main", "corner_left", "corner_left~1"]
    assert job.views[1].calibration is not BASE and job.views[2].calibration is BASE
    assert job._view_selection["corner_left"] == v0           # last segment kept
    # load_views' latest fallback skips the segment version too
    from web.field import camera_view
    monkeypatch.setattr(camera_view, "load_layout", lambda event_key=None: {
        "corner_left": SimpleNamespace(crop=CROP, masks=())})
    import json
    as_json = lambda cal: json.dumps(cal.to_json(), sort_keys=True)
    lv = field_store.load_versions("evt", "corner_left")
    latest = max(lv, key=lambda v: (v.get("created_at") or "", v.get("version_id") or ""))
    assert latest["version_id"] == seg_vid      # the newest file IS the segment one
    assert as_json(seg["calibration"]) != as_json(BASE)
    assert as_json(camera_view.load_views("evt")[0].calibration) == as_json(BASE)
    assert as_json(field_store.load("evt", "corner_left")) == as_json(BASE)


def test_steady_corner_goes_through_corner_step_without_motion_detection(
        app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {"corner_left": _Segs("corner_left", [(0, 299)])})
    app_mod.InferenceJob._camera_segment_step(job)
    seen = []

    def fake(video, mk, cam, crop, masks, fm, epoch, frange, fps, cfg, **k):
        seen.append((cam, cfg.detect_motion))
        return cpm.CornerOutcome("kept", "fake", "v0", None, {}, seconds=0.0)
    monkeypatch.setattr(cpm, "corner_step", fake)
    app_mod.InferenceJob._corner_per_match_step(job)
    assert seen == [("corner_left", False)]


def test_segmentation_error_falls_back_to_old_corner_step(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    mod = _fake_segments_module(monkeypatch, {})

    def boom(*a, **k):
        raise RuntimeError("decode failed")
    mod.find_camera_segments = boom
    app_mod.InferenceJob._camera_segment_step(job)
    assert job._camera_segment_warnings and "decode failed" in job._camera_segment_warnings[0]
    seen = []
    monkeypatch.setattr(cpm, "corner_step", lambda video, mk, cam, *a, **k: seen.append(
        a[-1].detect_motion) or cpm.CornerOutcome("kept", "fake", "v0", None, {}))
    app_mod.InferenceJob._corner_per_match_step(job)
    assert seen == [True]                     # segmentation did not answer: old check


def test_endgame_cutoff_segments_corners_on_teleop_range(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    job.endgame_cutoff = {"cutoff_frame": 250, "cutoff_s": 25.0, "method": "match_clock"}
    job.views[1].active_until_frame = 250
    calls = []
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 299)]),
        "corner_left": _Segs("corner_left", [(0, 99), (120, 249)], gaps=[(100, 119)])},
        calls)
    fake, cs_calls = _outcomes_by_range({(0, 99): "kept", (120, 249): "kept"})
    monkeypatch.setattr(cpm, "corner_step", fake)
    app_mod.InferenceJob._camera_segment_step(job)
    assert sorted((c[0], c[1]) for c in calls) == [(["corner_left"], (0, 249)),
                                                   (["main"], (0, 299))]
    assert [(v.name, v.active_until_frame) for v in job.views] == [
        ("main", None), ("corner_left", 100), ("corner_left~1", 250)]


# ---------------------------------------------------------------- main segments

def _ready(cal):
    return SimpleNamespace(record={"status": "ready", "reason": "ok", "metrics": {},
                                   "method": "full_solve"},
                           calibration=cal, overlay=None)


def test_main_later_segment_resolved_and_adopted(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 149), (170, 299)], gaps=[(150, 169)])})
    checks = []
    monkeypatch.setattr(app_mod, "_main_tag_alignment",
                        lambda video, v, frange, cal, fm, n: checks.append(frange)
                        or (float("inf"), 0))
    solved = copy.deepcopy(MOVED)
    windows = []
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda video, mk, cam, crop, fm, versions, acfg, **k:
                        windows.append(acfg.window) or _ready(solved))
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert checks == [(170, 299)] and windows == [(17.0, 29.9)]
    assert [(v.name, v.active_from_frame, v.active_until_frame) for v in job.views] == [
        ("main", 0, 150), ("main~1", 170, 300), ("corner_left", None, None)]
    assert job.views[0].calibration is BASE and job.views[1].calibration is solved
    assert job._main_sliced and job._main_calib_at(200) is solved
    assert job._main_calib_at(160) is None and job._main_calib_at(10) is BASE
    vid = out["main"][1]["version_id"]
    assert job._main_calibration_segments == [
        {"from_frame": 0, "until_frame": 150, "version_id": "m0"},
        {"from_frame": 170, "until_frame": 300, "version_id": vid}]
    v = next(x for x in field_store.load_versions("evt", "main") if x["version_id"] == vid)
    assert v["source"]["method"] == "auto_on_move" and v["start_match"] == "evt_qm5"
    log = field_store.load_permatch_log("evt", "main")["evt_qm5"]
    assert [s["status"] for s in log["segments"]] == ["kept", "adopted"]
    assert log["gaps"] == [[150, 169]]


def test_main_later_segment_kept_after_returned_move(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 149), (170, 299)], gaps=[(150, 169)],
                      moves=[{"gap": (150, 169), "returned": True}])})
    monkeypatch.setattr(app_mod, "_main_tag_alignment", lambda *a: (0.05, 6))
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda *a, **k: pytest.fail("must not re-solve"))
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert [s["status"] for s in out["main"]] == ["kept", "kept"]
    assert job.views[1].name == "main~1" and job.views[1].calibration is BASE


def test_main_moved_segment_resolved_even_when_tags_hold(app_mod, tmp_path, monkeypatch):
    """The main tag check passes an 8% zoom (2-4 far tags): a non-returned move is
    re-solved first, whatever the tag check says."""
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 149), (170, 299)], gaps=[(150, 169)],
                      moves=[{"gap": (150, 169), "returned": False}])})
    monkeypatch.setattr(app_mod, "_main_tag_alignment", lambda *a: (0.31, 3))
    solved = copy.deepcopy(MOVED)
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda *a, **k: _ready(solved))
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert [s["status"] for s in out["main"]] == ["kept", "adopted"]
    assert job.views[1].calibration is solved


def test_main_failed_resolve_falls_back_to_tag_keep(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 149), (170, 299)], gaps=[(150, 169)])})
    monkeypatch.setattr(app_mod, "_main_tag_alignment", lambda *a: (0.05, 6))
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda *a, **k: SimpleNamespace(
                            record={"status": "failed", "reason": "no tags"},
                            calibration=None, overlay=None))
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert [s["status"] for s in out["main"]] == ["kept", "kept"]
    assert "fallback" in out["main"][1]["reason"]
    assert job.views[1].calibration is BASE


def test_main_segment_dropped_when_resolve_fails(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 99), (120, 199), (220, 299)],
                      gaps=[(100, 119), (200, 219)])})
    # segment 1 fails the check and the re-solve; segment 2 holds on segment 0's cal
    monkeypatch.setattr(app_mod, "_main_tag_alignment",
                        lambda video, v, frange, cal, fm, n:
                        (float("inf"), 0) if frange == (120, 199) else (0.05, 5))
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda *a, **k: SimpleNamespace(
                            record={"status": "failed", "reason": "no tags"},
                            calibration=None, overlay=None))
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert [s["status"] for s in out["main"]] == ["kept", "dropped", "kept"]
    assert [v.name for v in job.views] == ["main", "main~2", "corner_left"]
    assert job._main_view_at(150) is None
    assert any("could not be calibrated" in w for w in job._camera_segment_warnings)
    assert [s["version_id"] for s in job._main_calibration_segments] == ["m0", "m0"]


# ---------------------------------------------------------------------- HUD

def _hud_job(app_mod, views):
    job = _bare_job(app_mod, views, {"field_wireframe_overlay": True})
    job.ocr_regions = {}
    job.calib = BASE
    job.field_model = FM
    job.overhead_height = 723
    job._radar_reference_paths = []
    job.event_key, job.camera, job._calib_version_id = "evt", "main", "m0"
    return job


def test_hud_static_unchanged_without_slices(app_mod):
    job = _hud_job(app_mod, [CameraView("main", CROP, (), BASE),
                             CameraView("corner_left", (0, 723, 960, 357), ((1, 2, 3, 4),),
                                        BASE)])
    st = app_mod.InferenceJob._hud_static(job)
    assert st["views"] == [{"name": "corner_left", "crop": [0, 723, 960, 357],
                            "masks": [[1, 2, 3, 4]]}]
    assert "calibration_segments" not in st and "camera_gaps" not in st


def test_hud_static_lists_cameras_once_with_segments(app_mod):
    c = (0, 723, 960, 357)
    job = _hud_job(app_mod, [
        CameraView("main", CROP, (), BASE, camera="main", active_until_frame=150),
        CameraView("main~1", CROP, (), MOVED, camera="main", active_from_frame=170),
        CameraView("corner_left", c, (), BASE, camera="corner_left", active_until_frame=100),
        CameraView("corner_left~2", c, (), MOVED, camera="corner_left",
                   active_from_frame=220)])
    job._main_calibration_segments = [
        {"from_frame": 0, "until_frame": 150, "version_id": "m0"},
        {"from_frame": 170, "until_frame": 300, "version_id": "m1"}]
    job._camera_gaps = {"main": [(150, 169)], "corner_left": [(100, 119), (200, 219)]}
    st = app_mod.InferenceJob._hud_static(job)
    assert [v["name"] for v in st["views"]] == ["corner_left"]
    assert st["calibration_segments"][1]["version_id"] == "m1"
    assert st["camera_gaps"] == {"main": [[150, 169]],
                                 "corner_left": [[100, 119], [200, 219]]}
    assert job._camera_in_gap("corner_left", 205) and not job._camera_in_gap("main", 205)


def test_renderer_picks_wireframe_by_frame_and_notes_gaps():
    from web import hud_draw, hud_render
    ctx = SimpleNamespace(wire_cal="CAL", wire_segments=[(0, 150, "A"), (170, 300, "B")],
                          camera_gaps={"corner_left": [(100, 119)]})
    assert hud_render._wire_cal_at(ctx, 10) == "A" and hud_render._wire_cal_at(ctx, 200) == "B"
    assert hud_render._wire_cal_at(ctx, 160) is None
    assert hud_render._wire_cal_at(ctx, None) == "CAL"
    old = SimpleNamespace(wire_cal="CAL")                   # old replay: no new keys
    assert hud_render._wire_cal_at(old, 160) == "CAL"
    assert not hud_render._in_gap(old, "corner_left", 110)
    assert hud_render._in_gap(ctx, "corner_left", 110)
    assert not hud_render._in_gap(ctx, "corner_left", 120)

    # draw_frame stamps the note only during the gap; no-keys ctx renders as before
    img = np.zeros((300, 400, 3), np.uint8)
    from web.field.radar import Radar
    radar = Radar(FM.length_m, FM.width_m, field_model=FM)
    base = dict(flags=hud_draw.draw_flags(), overhead_height=200,
                views=[{"name": "corner_left", "crop": [0, 200, 200, 100], "masks": []}],
                ocr_regions={}, wire_cal=None, field_model=FM, radar=radar, approx=False,
                phantoms=0, panel_max_width=hud_draw.PANEL_MAX_WIDTH)
    plain = hud_render.draw_frame(img, None, {}, {}, SimpleNamespace(**base))
    no_gap = hud_render.draw_frame(img, None, {}, {}, SimpleNamespace(
        **base, wire_segments=[], camera_gaps={"corner_left": [(100, 119)]}), frame_num=50)
    gap = hud_render.draw_frame(img, None, {}, {}, SimpleNamespace(
        **base, wire_segments=[], camera_gaps={"corner_left": [(100, 119)]}), frame_num=110)
    assert np.array_equal(plain, no_gap) and not np.array_equal(plain, gap)


# ------------------------------------------------------------- bumper colour

def test_bumper_colour_reads_active_main_slice_with_its_background(app_mod, monkeypatch):
    from web.field import bumper_colour
    m0 = CameraView("main", (0, 0, 8, 8), (), BASE, camera="main", active_until_frame=100)
    m1 = CameraView("main~1", (0, 0, 8, 8), (), MOVED, camera="main", active_from_frame=120)
    job = _bare_job(app_mod, [m0, m1], {"bumper_color_read": "override"})
    job._main_sliced = True
    job._bc_ready = True
    job._bc_bg = "unsliced"
    job._bc_bg_by_view = {"main": "bg0", "main~1": "bg1"}
    job._bc_stats = bumper_colour.BumperColourStats()
    seen = []
    monkeypatch.setattr(bumper_colour, "apply_bumper_colour",
                        lambda mode, dets, img, cal, bg, off, stats=None, th=None:
                        seen.append((cal, bg)))
    frame = np.zeros((8, 8, 3), np.uint8)
    job._apply_bumper_colour_read([], frame, frame_num=50)
    job._apply_bumper_colour_read([], frame, frame_num=110)      # gap: no read
    job._apply_bumper_colour_read([], frame, frame_num=130)
    assert seen == [(BASE, "bg0"), (MOVED, "bg1")]


def test_select_start_epoch_skips_this_matches_post_move_version():
    from web.field.match_order import select_epoch, select_start_epoch
    pre = {"version_id": "a", "start_match": "2026cur_qm3", "created_at": "1"}
    post = {"version_id": "b", "start_match": "2026cur_qm9", "created_at": "2",
            "source": {"method": "auto_per_match",
                       "segment": {"match_key": "2026cur_qm9", "from_frame": 900}}}
    vs = [pre, post]
    assert select_epoch(vs, "2026cur_qm9")["version_id"] == "b"
    assert select_start_epoch(vs, "2026cur_qm9")["version_id"] == "a"   # re-run of qm9
    assert select_start_epoch(vs, "2026cur_qm10")["version_id"] == "b"  # next match
    assert select_start_epoch([post], "2026cur_qm9")["version_id"] == "b"  # fallback


def test_retile_segment_indices():
    segs = [(0, 99), (130, 199), (230, 299)]
    moves = [{"gap": (100, 129), "all_cams": False, "coincident": []},
             {"gap": (200, 229), "all_cams": True, "coincident": ["main"]}]
    assert app_mod_retile(segs, moves) == frozenset({2})
    assert app_mod_retile(segs, [{"gap": (100, 129), "coincident": ["corner_right"]}]) \
        == frozenset({1})
    assert app_mod_retile(segs, []) == frozenset()


def app_mod_retile(segs, moves):
    import web.app as app
    return app._retile_segment_indices(segs, moves)


def test_retile_segment_is_check_only_and_never_saved(app_mod, tmp_path, monkeypatch):
    """A corner segment behind an all-camera re-tile is checked, never re-solved or
    saved; the next match's epoch is the last REAL segment's adoption."""
    job, v0 = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 299)]),
        "corner_left": _Segs("corner_left", [(0, 99), (120, 219), (240, 299)],
                             gaps=[(100, 119), (220, 239)],
                             moves=[{"gap": (100, 119), "all_cams": False},
                                    {"gap": (220, 239), "all_cams": True}])})
    seen = []

    def fake(video, mk, cam, crop, masks, fm, epoch, frange, fps, cfg, **k):
        seen.append((tuple(frange), k.get("rejected")))
        if tuple(frange) == (240, 299):
            assert k.get("rejected") is True          # check-only
            return cpm.CornerOutcome("dropped", "fake", epoch["version_id"], None, {},
                                     seconds=0.1)
        status = "kept" if frange[0] == 0 else "adopted"
        cal = copy.deepcopy(MOVED) if status == "adopted" else None
        return cpm.CornerOutcome(status, "fake", epoch["version_id"], cal, {}, seconds=0.1)
    monkeypatch.setattr(cpm, "corner_step", fake)
    out = app_mod.InferenceJob._camera_segment_step(job)
    assert [s["status"] for s in out["corner_left"]] == ["kept", "adopted", "dropped"]
    assert [v.name for v in job.views] == ["main", "corner_left", "corner_left~1"]
    new = select_epoch(field_store.load_versions("evt", "corner_left"), "evt_qm5")
    assert new["source"]["segment"]["from_frame"] == 120     # the last REAL segment
    log = field_store.load_permatch_log("evt", "corner_left")["evt_qm5"]
    assert log["status"] == "adopted" and log["version_id"] == new["version_id"]
    rec = app_mod.InferenceJob._replay_provenance(job)["camera_segments"]
    assert rec["cameras"]["corner_left"]["retile_segments"] == [2]


def test_never_steady_corner_is_dropped(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 299)]),
        "corner_left": _Segs("corner_left", [], gaps=[(0, 299)])})
    monkeypatch.setattr(cpm, "corner_step", lambda *a, **k: pytest.fail("must not run"))
    app_mod.InferenceJob._camera_segment_step(job)
    assert [v.name for v in job.views] == ["main"]
    app_mod.InferenceJob._corner_per_match_step(job)
    assert [v.name for v in job.views] == ["main"]


# ------------------------------------------------------------ small-move bridging

def test_bridge_segment_windows(app_mod):
    br = app_mod._bridge_segment_windows
    segs, gaps = [(0, 99), (140, 299)], [(100, 139)]
    small = [{"gap": (100, 139), "shift_px": 16.0, "settled": True}]
    wins, rest = br(segs, gaps, small, 24.0)
    assert wins == [(0, 119), (120, 299)] and rest == []
    # big knock, unknown shift, re-tile, unsettled, or knob 0: still cut
    for m in ({"shift_px": 93.0}, {"shift_px": None}, {"shift_px": 5.0, "all_cams": True},
              {"shift_px": 5.0, "coincident": ["main"]}, {"shift_px": 5.0, "settled": False}):
        w, r = br(segs, gaps, [{"gap": (100, 139), "settled": True, **m}], 24.0)
        assert w == segs and r == gaps, m
    assert br(segs, gaps, small, 0.0) == (segs, gaps)
    # two moves merged in one gap: bridged only if both are small
    two = [{"gap": (100, 115), "shift_px": 10.0}, {"gap": (116, 139), "shift_px": 40.0}]
    assert br(segs, gaps, two, 24.0) == (segs, gaps)
    # three segments, only the small gap bridged
    segs3, gaps3 = [(0, 99), (140, 199), (230, 299)], [(100, 139), (200, 229)]
    mv = [{"gap": (100, 139), "shift_px": 12.0}, {"gap": (200, 229), "shift_px": 80.0}]
    assert br(segs3, gaps3, mv, 24.0) == ([(0, 119), (120, 199), (230, 299)], [(200, 229)])


def test_small_main_move_bridged_slices_are_contiguous(app_mod, tmp_path, monkeypatch):
    job, _ = _seg_job(app_mod, tmp_path)
    _fake_segments_module(monkeypatch, {
        "main": _Segs("main", [(0, 149), (170, 299)], gaps=[(150, 169)],
                      moves=[{"gap": (150, 169), "shift_px": 16.0, "settled": True}])})
    monkeypatch.setattr(app_mod, "_main_tag_alignment", lambda *a: (0.3, 3))
    solved = copy.deepcopy(MOVED)
    windows = []
    monkeypatch.setattr(app_mod.auto_calibrate, "resolve_moved_camera",
                        lambda video, mk, cam, crop, fm, versions, acfg, **k:
                        windows.append(acfg.window) or _ready(solved))
    out = app_mod.InferenceJob._camera_segment_step(job)
    # calibration still solves on the steady segment only
    assert windows == [(17.0, 29.9)]
    assert [(v.name, v.active_from_frame, v.active_until_frame) for v in job.views[:2]] == [
        ("main", 0, 160), ("main~1", 160, 300)]
    assert job._main_view_at(155) is not None and job._main_view_at(165) is not None
    assert job._camera_gaps["main"] == []
    assert [s["steady"] for s in out["main"]] == [[0, 149], [170, 299]]
    assert job._main_calib_at(155) is BASE and job._main_calib_at(165) is solved


def test_later_corner_segment_transfers_from_the_previous_one(app_mod, tmp_path, monkeypatch):
    """camera_segments_transfer (default on): each corner segment after the first gets
    the last USED segment (its calibration + lazily its median) as the registration
    transfer reference; a dropped segment is skipped; knob off -> cfg.transfer False."""
    for knob, want in ((True, True), (False, False)):
        job, v0 = _seg_job(app_mod, tmp_path, {"camera_segments_transfer": knob})
        _fake_segments_module(monkeypatch, {
            "corner_left": _Segs("corner_left", [(0, 99), (120, 199), (220, 299)],
                                 gaps=[(100, 119), (200, 219)])})
        seen = []
        table = {(0, 99): "kept", (120, 199): "dropped", (220, 299): "adopted"}

        def fake(video, mk, cam, crop, masks, fm, epoch, frange, fps, cfg, **k):
            seen.append((tuple(frange), cfg.transfer, k.get("transfer_ref")))
            st = table[tuple(frange)]
            return cpm.CornerOutcome(st, f"fake {st}", epoch["version_id"],
                                     copy.deepcopy(MOVED) if st == "adopted" else None,
                                     {}, seconds=0.1)
        monkeypatch.setattr(cpm, "corner_step", fake)
        medians = []
        monkeypatch.setattr(app_mod.auto_calibrate, "median_frame",
                            lambda v, crop, t0, t1, n: medians.append((t0, t1)) or "img")
        app_mod.InferenceJob._camera_segment_step(job)
        assert [s[1] for s in seen] == [want] * 3
        assert seen[0][2] is None                        # segment 0: epoch frame
        r1, r2 = seen[1][2], seen[2][2]
        assert r1["calibration"] is BASE and r1["label"] == "segment 0 (0-99)"
        assert r2 is r1                                  # segment 1 was dropped
        assert medians == [] and r1["image_fn"]() == "img"
        assert medians == [(0.0, 9.9)]                   # lazily, over segment 0 only
