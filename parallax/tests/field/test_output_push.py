"""output_center_push_m: output-only near-edge -> centre push (web/field/output_push.py)."""
import copy
import math
from types import SimpleNamespace

import pytest

from web.field import output_push as op

CAM = (8.3, -5.0)


def _frames():
    return [
        {"frame_num": 0, "robots": [{"slot": "R1", "field_pos": [3.0, 2.0]},
                                    {"slot": "B1", "field_pos": [12.0, 6.0]}]},
        {"frame_num": 6, "robots": [{"slot": "R1", "field_pos": [3.1, 2.1]},
                                    {"slot": "B2", "field_pos": None}]},
        {"frame_num": 12, "robots": []},
    ]


def _paths():
    return {"R1": [{"frame_num": 0, "field_pos": [3.0, 2.0], "corner_only": False},
                   {"frame_num": 6, "field_pos": [3.1, 2.1], "corner_only": True}]}


def _range(xy, c=CAM):
    return math.hypot(xy[0] - c[0], xy[1] - c[1])


def test_push_matches_pipeline_geometry_and_round_trips():
    from web.field.calibration import push_from_camera
    cal = SimpleNamespace(camera_center=(CAM[0], CAM[1], 3.2))
    for xy in [(3.0, 2.0), (12.0, 6.0), (8.3, 0.5), (0.4, 7.9)]:
        got = op.push_xy(xy, CAM, 0.35)
        ref = push_from_camera(cal, xy, 0.35)
        assert got == pytest.approx(list(ref), abs=1e-12)
        assert _range(got) == pytest.approx(_range(xy) + 0.35)
        assert op.unpush_xy(got, CAM, 0.35) == pytest.approx(list(xy), abs=1e-12)


def test_apply_pushes_frames_in_place_and_copies_paths():
    frames, paths = _frames(), _paths()
    raw_paths = copy.deepcopy(paths)
    rec, new_paths = op.apply_output_push(frames, paths, lambda fn: CAM, 0.35)
    assert rec["m"] == 0.35 and rec["target_m"] == 0.35 and rec["view"] == "main"
    assert rec["n_positions"] == 3            # the None position is skipped
    assert rec["segments"] == [{"from_frame": 0, "until_frame": 12, "camera_xy": [8.3, -5.0]}]
    assert _range(frames[0]["robots"][0]["field_pos"]) == pytest.approx(_range((3.0, 2.0)) + 0.35)
    assert frames[1]["robots"][1]["field_pos"] is None
    assert paths == raw_paths                 # live dict untouched
    assert new_paths is not paths
    assert _range(new_paths["R1"][1]["field_pos"]) == pytest.approx(_range((3.1, 2.1)) + 0.35, abs=1e-4)
    assert new_paths["R1"][1]["corner_only"] is True


def test_ground_center_offset_is_subtracted():
    frames = _frames()
    rec, _ = op.apply_output_push(frames, None, lambda fn: CAM, 0.35, ground_center_offset_m=0.2)
    assert rec["m"] == pytest.approx(0.15)
    assert _range(frames[0]["robots"][0]["field_pos"]) == pytest.approx(_range((3.0, 2.0)) + 0.15)
    frames = _frames()
    rec, paths = op.apply_output_push(frames, _paths(), lambda fn: CAM, 0.35, ground_center_offset_m=0.475)
    assert rec is None and frames == _frames()


def test_off_and_no_pose_are_noops():
    frames, paths = _frames(), _paths()
    assert op.apply_output_push(frames, paths, lambda fn: CAM, 0.0) == (None, paths)
    assert op.apply_output_push(frames, paths, lambda fn: None, 0.35) == (None, paths)
    assert frames == _frames()


def test_main_gap_frames_stay_raw_and_split_segments():
    # camera_segments: frame 6 is in a main gap; frames 0 and 12 share a camera
    frames = _frames()
    frames[2]["robots"] = [{"slot": "R1", "field_pos": [3.2, 2.2]}]
    rec, _ = op.apply_output_push(frames, None, lambda fn: None if fn == 6 else CAM, 0.35)
    assert [(s["from_frame"], s["until_frame"]) for s in rec["segments"]] == [(0, 0), (12, 12)]
    assert frames[1]["robots"][0]["field_pos"] == [3.1, 2.1]
    assert _range(frames[2]["robots"][0]["field_pos"]) == pytest.approx(_range((3.2, 2.2)) + 0.35)


def test_unpush_meta_restores_raw_positions():
    frames, paths = _frames(), _paths()
    rec, new_paths = op.apply_output_push(frames, paths, lambda fn: CAM, 0.35)
    meta = {"summary": {"autonomous_paths": new_paths, op.SUMMARY_KEY: rec}, "frames": frames}
    raw = op.unpush_meta(meta)
    for f_raw, f_ref in zip(raw["frames"], _frames()):
        for a, b in zip(f_raw["robots"], f_ref["robots"]):
            if b["field_pos"] is None:
                assert a["field_pos"] is None
            else:
                assert a["field_pos"] == pytest.approx(b["field_pos"], abs=1e-9)
    for a, b in zip(raw["summary"]["autonomous_paths"]["R1"], _paths()["R1"]):
        assert a["field_pos"] == pytest.approx(b["field_pos"], abs=2e-4)
    assert meta["frames"][0]["robots"][0]["field_pos"] != [3.0, 2.0]   # input not mutated
    legacy = {"summary": {}, "frames": _frames()}
    assert op.unpush_meta(legacy) is legacy


def test_centre_offset_applied():
    assert op.centre_offset_applied({}) == 0.0
    assert op.centre_offset_applied({"config": {"ground_center_offset_m": 0.2}}) == pytest.approx(0.2)
    s = {"config": {}, op.SUMMARY_KEY: {"m": 0.35}}
    assert op.centre_offset_applied(s) == pytest.approx(0.35)
    assert op.centre_offset_applied(s, 0.1) == pytest.approx(0.45)


def test_hud_render_and_relabel_provenance_see_the_push():
    from web import hud_render
    s = {"config": {}, op.SUMMARY_KEY: {"m": 0.35}}
    assert hud_render._ground_center_offset(s) == pytest.approx(0.35)
    assert hud_render._ground_center_offset({"config": {}}) == 0.0
    from scripts.relabel_replay import provenance
    p = provenance({"config": {}, "duration_sec": 160.0, op.SUMMARY_KEY: {"m": 0.35}})
    assert p["ground_center_offset_m"] == 0.0
    assert p["centre_offset_applied_m"] == pytest.approx(0.35)


def test_knob_default_on_at_0_35():
    from web.job_config import KNOBS, JobConfig
    k = next(k for k in KNOBS if k.name == "output_center_push_m")
    assert k.default == 0.35
    assert JobConfig().output_center_push_m == 0.35


def test_job_hook_uses_main_calibration_and_records_summary():
    from web.app import InferenceJob
    cal = SimpleNamespace(camera_center=(CAM[0], CAM[1], 3.2))
    job = SimpleNamespace(config=SimpleNamespace(output_center_push_m=0.35, ground_center_offset_m=0.0),
                          _main_calib_at=lambda fn: cal)
    rec = SimpleNamespace(frames=_frames())
    summary = {"autonomous_paths": _paths()}
    InferenceJob._apply_output_center_push(job, rec, summary)
    assert summary[op.SUMMARY_KEY]["m"] == 0.35
    assert _range(rec.frames[0]["robots"][0]["field_pos"]) == pytest.approx(_range((3.0, 2.0)) + 0.35)
    assert _range(summary["autonomous_paths"]["R1"][0]["field_pos"]) == pytest.approx(
        _range((3.0, 2.0)) + 0.35, abs=1e-4)
    # knob off: nothing recorded, nothing moved
    job.config.output_center_push_m = 0.0
    rec, summary = SimpleNamespace(frames=_frames()), {"autonomous_paths": _paths()}
    InferenceJob._apply_output_center_push(job, rec, summary)
    assert op.SUMMARY_KEY not in summary and rec.frames == _frames()
