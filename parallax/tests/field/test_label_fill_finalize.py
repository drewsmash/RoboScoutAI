"""label_fill knob through InferenceJob._apply_label_fill: when it runs, what
it writes (frames, events on filled rows, the segment rows the finalize step
stores, the summary) and that a failure leaves the replay untouched."""
import copy
from types import SimpleNamespace

import pytest

from web.app import InferenceJob
from web.field import label_fill as lf

# B1 named 3128 on frames 0-1 and 5-6, unnamed 2-4 (a bracketed stretch);
# R1 named 2724 on 0-3 then unnamed 4-6 (persist only).
B1 = ["3128", "3128", None, None, None, "3128", "3128"]
R1 = ["2724", "2724", "2724", "2724", None, None, None]
FRAMES = [{"i": i, "t": round(0.1 * i, 4), "frame_num": 420 + 6 * i, "scores": {},
           "robots": [{"slot": "B1", "alliance": "blue", "team_number": B1[i],
                       "confirmed": B1[i] is not None, "field_pos": [3.0, 2.0]},
                      {"slot": "R1", "alliance": "red", "team_number": R1[i],
                       "confirmed": False, "field_pos": [12.0, 3.0]}]} for i in range(7)]
EVENTS = [{"frame_num": 3, "slot": "B1", "team_number": None, "robot_label": "B1"},
          {"frame_num": 5, "slot": "R1", "team_number": None, "robot_label": "R1"},
          {"frame_num": 0, "slot": "B1", "team_number": "3128", "robot_label": "3128"}]
WINDOW_SEGS = {0: [{"start_frame": 420, "end_frame": 426, "team_number": "3128",
                    "confirmed": True, "score": 0.9, "source": "window_digits"},
                   {"start_frame": 432, "end_frame": 444, "team_number": None,
                    "confirmed": False, "score": None, "source": "window_none"},
                   {"start_frame": 450, "end_frame": 456, "team_number": "3128",
                    "confirmed": True, "score": 0.9, "source": "window_digits"}],
               3: [{"start_frame": 420, "end_frame": 438, "team_number": "2724",
                    "confirmed": False, "score": 0.8, "source": "window_lineup"},
                   {"start_frame": 444, "end_frame": 456, "team_number": None,
                    "confirmed": False, "score": None, "source": "window_none"}]}
SLOT_SEGS = {0: [{"start_frame": 420, "end_frame": 456, "team_number": None,
                  "confirmed": False, "score": 0.0, "source": "none", "track": 0}]}


def _job(mode="bracketed", status="completed", window_segs=True, slot_segs=True):
    job = InferenceJob.__new__(InferenceJob)
    job.status = status
    job.job_id = "lf_test"
    job.config = SimpleNamespace(label_fill=mode)
    job._window_segments = copy.deepcopy(WINDOW_SEGS) if window_segs else None
    job._slot_segments = copy.deepcopy(SLOT_SEGS) if slot_segs else None
    rec = SimpleNamespace(frames=copy.deepcopy(FRAMES), events=copy.deepcopy(EVENTS))
    return job, rec


def _apply(job, rec):
    summary = {}
    job._apply_label_fill(rec, summary)
    return summary


def _teams(rec, slot):
    return [next(r for r in f["robots"] if r["slot"] == slot)["team_number"] for f in rec.frames]


def test_off_does_nothing():
    job, rec = _job("off")
    assert _apply(job, rec) == {}
    assert rec.frames == FRAMES and rec.events == EVENTS
    assert job._window_segments == WINDOW_SEGS and job._slot_segments == SLOT_SEGS


@pytest.mark.parametrize("status", ["error", "stopped", "running"])
def test_incomplete_jobs_are_left_alone(status):
    job, rec = _job(status=status)
    assert _apply(job, rec) == {} and rec.frames == FRAMES


def test_a_user_stop_is_left_alone():
    job, rec = _job()
    job._stopped = True
    assert _apply(job, rec) == {} and rec.frames == FRAMES and rec.events == EVENTS


def test_bracketed_fills_frames_events_window_segments_and_reports(capsys):
    job, rec = _job()
    summary = _apply(job, rec)
    assert _teams(rec, "B1") == ["3128"] * 7
    assert _teams(rec, "R1") == R1                          # unbracketed tail stays
    assert all(rec.frames[i]["robots"][0]["confirmed"] is False for i in (2, 3, 4))
    assert rec.events[0] == {"frame_num": 3, "slot": "B1", "team_number": "3128",
                             "robot_label": "3128"}
    assert rec.events[1:] == EVENTS[1:]
    rows = job._window_segments[0]
    assert rows[1] == {"start_frame": 432, "end_frame": 444, "team_number": "3128",
                       "confirmed": False, "score": None, "source": "label_fill_bracketed"}
    assert rows[0] == WINDOW_SEGS[0][0] and rows[2] == WINDOW_SEGS[0][2]
    assert job._window_segments[3] == WINDOW_SEGS[3]
    assert job._slot_segments == SLOT_SEGS                  # not the rows stored
    st = summary["label_fill"]
    assert st["mode"] == "bracketed" and st["filled_robot_frames"] == 3
    assert st["filled_frames"] == 3 and st["unnamed_robot_frames"] == 6
    assert st["events_restamped"] == 1 and st["segment_rows"] == "window_segments"
    assert st["segment_rows_filled"] == 1 and st["seconds"] >= 0
    assert "[label-fill] bracketed: named 3 of 6" in capsys.readouterr().out


def test_persist_patches_the_slot_segments_when_window_labels_made_none():
    job, rec = _job("persist", window_segs=False)
    summary = _apply(job, rec)
    assert _teams(rec, "R1") == ["2724"] * 7
    assert rec.events[1]["team_number"] == "2724"
    assert job._window_segments is None
    rows = job._slot_segments[0]
    assert [(r["start_frame"], r["end_frame"], r["team_number"], r["source"]) for r in rows] == [
        (420, 426, None, "none"), (432, 444, "3128", "label_fill_persist"),
        (450, 456, None, "none")]
    assert all(r["track"] == 0 for r in rows)
    assert summary["label_fill"]["segment_rows"] == "slot_segments"


def test_no_segment_rows_still_fills_the_frames():
    job, rec = _job(window_segs=False, slot_segs=False)
    summary = _apply(job, rec)
    assert _teams(rec, "B1") == ["3128"] * 7
    assert job._window_segments is None and job._slot_segments is None
    assert "segment_rows" not in summary["label_fill"]


@pytest.mark.parametrize("where", ["restamp", "patch"])
def test_a_failure_leaves_the_replay_exactly_as_it_was(monkeypatch, capsys, where):
    def boom(*a, **kw):
        raise RuntimeError("boom")

    # both run after apply_label_fill has already rewritten the frames
    monkeypatch.setattr(lf, {"restamp": "restamp_filled_events", "patch": "patch_segments"}[where],
                        boom)
    job, rec = _job()
    if where == "patch":
        rec.events[0]["extra"] = 1                          # untouched keys survive too
    summary = _apply(job, rec)
    assert rec.frames == FRAMES
    expected_events = copy.deepcopy(EVENTS)
    if where == "patch":
        expected_events[0]["extra"] = 1
    assert rec.events == expected_events
    assert job._window_segments == WINDOW_SEGS and job._slot_segments == SLOT_SEGS
    assert summary["label_fill"] == {"mode": "bracketed", "error": "RuntimeError: boom"}
    assert "[label-fill] bracketed failed, labels unchanged: RuntimeError: boom" in \
        capsys.readouterr().out


def test_a_failed_event_restamp_is_rolled_back_too(monkeypatch):
    # the restamp itself fails after writing one event
    real = lf.restamp_events

    def half(frames, events):
        real(frames, events)
        raise RuntimeError("late")

    monkeypatch.setattr(lf, "restamp_events", half)
    job, rec = _job()
    summary = _apply(job, rec)
    assert rec.events == EVENTS and rec.frames == FRAMES
    assert summary["label_fill"]["error"] == "RuntimeError: late"
