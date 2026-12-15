"""Job finalize hook: the robot-height sidecar from the replay's own draw log
(web/app.py InferenceJob._save_robot_height_sidecar -> robot_height.write_from_draw)."""
from __future__ import annotations

import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from web.scouting import robot_height as rh
from web.scouting.field_rules import auto_rules
from tests.test_scouting_robot_height import _look_at_cal, _robot_box

TEAMS = {"B1": (3128, 0.55), "R1": (254, 0.75)}


def _replay(tmp_path, bumper_style=False, n=40):
    """A replay dir with a draw log of two robots + the matching meta frames."""
    cal = _look_at_cal()
    rng = np.random.default_rng(0)
    frames, lines = [], []
    for k in range(n):
        fn = 100 + 30 * k
        robots, main = [], []
        for i, (slot, (team, h)) in enumerate(TEAMS.items()):
            x = rng.uniform(6.6, 9.9) if i == 0 else rng.uniform(1.5, 2.9)
            y = rng.uniform(1.2, 6.4)
            box = _robot_box(cal, x, y, rng.uniform(0, np.pi), 0.68, h)
            if bumper_style:                     # old replays: bumper-expanded, h/w ~1.5
                w = box[2] - box[0]
                box[1] = box[3] - 1.5 * w
            robots.append({"slot": slot, "team_number": team, "field_pos": [x, y], "state": "visible"})
            main.append({"slot": slot, "slot_id": i, "alliance": "blue", "box": box, "ghost": False})
        frames.append({"frame_num": fn, "robots": robots})
        lines.append({"frame_num": fn, "main_thumb": "xx", "main": main, "corners": {}, "i": k})
    with gzip.open(tmp_path / "draw.jsonl.gz", "wt", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    return cal, frames


def _job(**kw):
    base = dict(config=SimpleNamespace(robot_height_sidecar=True), event_key="2026tst",
                match_key="2026tst_qm1", _calib_version_id="v1", job_id="job-1")
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "robot_height"
    monkeypatch.setattr(rh, "DATA_DIR", d)
    return d


def _run(job, replay_dir, frames, status="complete"):
    # imported here, not at collection: importing web.app before
    # tests/test_scouting_core.py::test_envelope_shape_and_team_filter runs
    # makes that test fail (pre-existing, same with test_launch_motion_prev_live.py)
    import web.app as app_mod
    app_mod.InferenceJob._save_robot_height_sidecar(job, replay_dir, status, frames)


def test_finalize_writes_a_draw_sidecar_for_tight_boxes(tmp_path, data_dir, monkeypatch):
    cal, frames = _replay(tmp_path)
    monkeypatch.setattr(rh, "calibration_for", lambda ev, vid: cal if vid == "v1" else None)
    _run(_job(), tmp_path, frames)
    doc = rh.load_sidecar("2026tst", "2026tst_qm1")
    assert doc is not None
    assert (doc["source"], doc["model"], doc["replay_id"], doc["calibration_version"]) == \
        ("draw", None, "job-1", "v1")
    assert doc["step_frames"] == rh.STEP_FRAMES and doc["image_size"] == [1920, 1080]
    assert set(doc["teams"]) == {"3128", "254"}
    rules = auto_rules(2026)
    hs = rh.team_heights(doc, rules, rules.field_m)
    assert abs(float(np.median(hs[3128])) - 0.55) < 0.04
    assert abs(float(np.median(hs[254])) - 0.75) < 0.04


def test_finalize_writes_nothing_for_bumper_expanded_boxes(tmp_path, data_dir, monkeypatch):
    cal, frames = _replay(tmp_path, bumper_style=True)
    monkeypatch.setattr(rh, "calibration_for", lambda ev, vid: cal)
    _run(_job(), tmp_path, frames)
    assert not rh.sidecar_path("2026tst", "2026tst_qm1").exists()
    doc, why = rh.build_from_draw("2026tst", "2026tst_qm1", tmp_path, frames, "v1")
    assert doc is None and "not tight" in why


def test_finalize_skips_and_swallows_errors(tmp_path, data_dir, monkeypatch, capsys):
    cal, frames = _replay(tmp_path)
    monkeypatch.setattr(rh, "calibration_for", lambda ev, vid: cal)
    path = rh.sidecar_path("2026tst", "2026tst_qm1")
    _run(_job(config=SimpleNamespace(robot_height_sidecar=False)), tmp_path, frames)   # knob off
    _run(_job(), tmp_path, frames, status="partial")
    _run(_job(match_key=None), tmp_path, frames)
    _run(_job(_calib_version_id=None), tmp_path, frames)
    assert not path.exists()
    assert "no calibration version" in capsys.readouterr().out

    def boom(ev, vid):
        raise RuntimeError("calibration store unreadable")
    monkeypatch.setattr(rh, "calibration_for", boom)
    _run(_job(), tmp_path, frames)                     # must not raise
    assert "sidecar failed" in capsys.readouterr().out and not path.exists()
    # no draw log at all (hud_post_render off): skipped, no file
    monkeypatch.setattr(rh, "calibration_for", lambda ev, vid: cal)
    (tmp_path / "draw.jsonl.gz").unlink()
    _run(_job(), tmp_path, frames)
    assert "no draw-log boxes" in capsys.readouterr().out and not path.exists()


@pytest.mark.parametrize("key", ["../x", "2026tst/qm1", "..", "a b", "2026tst_qm1.json"])
def test_job_submit_refuses_a_match_key_that_is_not_a_plain_key(key):
    """The match key names per-match files, so /api/infer answers 400 before a job exists."""
    import asyncio
    import web.app as webapp
    before = set(webapp.jobs) if hasattr(webapp, "jobs") else None
    resp = asyncio.run(webapp.infer(match_key=key))
    assert resp.status_code == 400 and b"match_key" in resp.body
    if before is not None:
        assert set(webapp.jobs) == before
