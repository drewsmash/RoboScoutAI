"""Job finalize hook: the announcer transcript on the local FRC Judge
(web/app.py InferenceJob._apply_announcer -> web/announcer.py)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from web import announcer, judge_lifecycle

EVENT = {"teams": {"254": {"number": "254", "name": "The Cheesy Poofs"},
                   "1678": {"number": "1678", "name": "Citrus Circuits"},
                   "6369": {"number": "6369", "name": "Mercenary"}}}


def _job(**kw):
    warnings = []

    async def warn(component, message):
        warnings.append((component, message))

    base = dict(config=SimpleNamespace(announcer=True), event_key="2026tst",
                match_key="2026tst_qm1", video_path="/videos/qm1.mp4",
                match_red_teams=["254", "1678"], match_blue_teams=["6369"],
                _stopped=False, _warn_degraded=warn, warnings=warnings)
    base.update(kw)
    return SimpleNamespace(**base)


def _doc(roster, event_key, match_key):
    return {"version": announcer.SCHEMA_VERSION, "event_key": event_key, "match_key": match_key,
            "roster": roster, "words": [[1.0, 1.4, "254"], [1.4, 1.9, "stuck."]],
            "events": [{"t0": 1.0, "t1": 1.9, "team": "254", "alliance": "red", "type": "stuck",
                        "quote": "254 stuck", "matched": True}],
            "timing": {"asr_s": 30.5, "llm_s": 19.25}}


@pytest.fixture
def fakes(monkeypatch):
    """Records every judge / announcer call; each behaviour can be overridden."""
    calls = {"audio": [], "start": 0, "run": [], "save": []}
    state = {"local": True, "audio": True, "started": True, "run_error": None}

    async def ensure_started(should_stop=None):
        calls["start"] += 1
        assert should_stop is not None and should_stop() is False
        return state["started"]

    def has_audio(path):
        calls["audio"].append(path)
        return state["audio"]

    def run_for_match(media, roster, *, event_key, match_key, base_url=None, **kw):
        calls["run"].append(dict(media=media, roster=roster, event_key=event_key,
                                 match_key=match_key, base_url=base_url))
        if state["run_error"] is not None:
            raise state["run_error"]
        return _doc(roster, event_key, match_key)

    def save_doc(doc):
        calls["save"].append(doc)
        return Path("/data/announcer") / doc["event_key"] / f"{doc['match_key']}.json"

    monkeypatch.setattr(judge_lifecycle, "is_local_jev_url", lambda url=None: state["local"])
    monkeypatch.setattr(judge_lifecycle, "ensure_started", ensure_started)
    monkeypatch.setattr(announcer, "has_audio_stream", has_audio)
    monkeypatch.setattr(announcer, "run_for_match", run_for_match)
    monkeypatch.setattr(announcer, "save_doc", save_doc)
    monkeypatch.setattr(announcer, "judge_base_url", lambda jev_url=None: "http://127.0.0.1:8105")
    # imported here, not at collection (see tests/test_robot_height_sidecar_finalize.py)
    import web.app as app_mod
    monkeypatch.setattr(app_mod, "current_event", EVENT)
    return SimpleNamespace(calls=calls, state=state, app=app_mod)


def _run(fakes, job, status="complete"):
    summary, timings = {}, {}
    asyncio.run(fakes.app.InferenceJob._apply_announcer(job, status, summary, timings))
    return summary, timings


def _nothing_ran(fakes):
    c = fakes.calls
    return not c["audio"] and c["start"] == 0 and not c["run"] and not c["save"]


def test_success_saves_the_doc_and_records_counts(fakes, capsys):
    job = _job()
    summary, timings = _run(fakes, job)
    c = fakes.calls
    assert c["audio"] == ["/videos/qm1.mp4"] and c["start"] == 1
    (run,) = c["run"]
    assert run["media"] == "/videos/qm1.mp4" and run["base_url"] == "http://127.0.0.1:8105"
    assert (run["event_key"], run["match_key"]) == ("2026tst", "2026tst_qm1")
    # roster: the job's match teams + the loaded event's TBA nicknames
    assert run["roster"] == {
        "254": {"alliance": "red", "nickname": "The Cheesy Poofs",
                "aliases": announcer.nickname_aliases("The Cheesy Poofs")},
        "1678": {"alliance": "red", "nickname": "Citrus Circuits",
                 "aliases": announcer.nickname_aliases("Citrus Circuits")},
        "6369": {"alliance": "blue", "nickname": "Mercenary", "aliases": ["Mercenary"]},
    }
    (saved,) = c["save"]
    assert saved["roster"] == run["roster"] and saved["match_key"] == "2026tst_qm1"
    assert summary["announcer"] == {
        "path": str(Path("/data/announcer/2026tst/2026tst_qm1.json")),
        "n_words": 2, "n_events": 1, "asr_s": 30.5, "llm_s": 19.25}
    assert isinstance(timings["announcer"], float) and timings["announcer"] >= 0
    assert not job.warnings
    out = capsys.readouterr().out
    assert "[announcer] 2 words, 1 notes" in out


def test_knob_default_on_env_off(monkeypatch):
    from web.job_config import KNOBS, JobConfig
    for knob in KNOBS:
        monkeypatch.delenv(knob.env, raising=False)
    cfg = JobConfig()
    assert cfg.announcer is True and "announcer" not in cfg.non_defaults()
    assert JobConfig({"announcer": "0"}).announcer is False
    monkeypatch.setenv("ANNOUNCER", "0")
    assert JobConfig().announcer is False
    assert next(k for k in KNOBS if k.name == "announcer").section == "Streaming & output"


def test_knob_off_does_nothing(fakes, capsys):
    summary, timings = _run(fakes, _job(config=SimpleNamespace(announcer=False)))
    assert _nothing_ran(fakes) and not summary and not timings
    assert "[announcer]" not in capsys.readouterr().out


def test_knob_missing_defaults_on(fakes):
    summary, _ = _run(fakes, _job(config=SimpleNamespace()))
    assert "announcer" in summary


@pytest.mark.parametrize("job_kw,status,why", [
    ({}, "partial", "status partial"),
    ({"_stopped": True}, "complete", "job stopped"),
    ({"match_key": None}, "complete", "no event_key or match_key"),
    ({"event_key": None}, "complete", "no event_key or match_key"),
])
def test_incomplete_jobs_are_skipped(fakes, capsys, job_kw, status, why):
    job = _job(**job_kw)
    summary, timings = _run(fakes, job, status=status)
    assert _nothing_ran(fakes) and not summary and not timings and not job.warnings
    assert f"[announcer] skipped: {why}" in capsys.readouterr().out


def test_non_local_judge_is_skipped(fakes, capsys):
    fakes.state["local"] = False
    job = _job()
    summary, _ = _run(fakes, job)
    assert _nothing_ran(fakes) and not summary and not job.warnings
    assert "not local" in capsys.readouterr().out


def test_video_without_audio_is_skipped(fakes, capsys):
    fakes.state["audio"] = False
    job = _job()
    summary, _ = _run(fakes, job)
    assert fakes.calls["audio"] == ["/videos/qm1.mp4"]
    assert fakes.calls["start"] == 0 and not fakes.calls["run"] and not summary
    assert not job.warnings
    assert "no audio stream" in capsys.readouterr().out


def test_empty_roster_is_skipped(fakes, capsys):
    job = _job(match_red_teams=[], match_blue_teams=[])
    summary, _ = _run(fakes, job)
    assert fakes.calls["start"] == 0 and not fakes.calls["run"] and not summary
    assert not job.warnings
    assert "no match roster" in capsys.readouterr().out


def test_no_loaded_event_still_runs_without_nicknames(fakes, monkeypatch):
    monkeypatch.setattr(fakes.app, "current_event", None)
    summary, _ = _run(fakes, _job())
    (run,) = fakes.calls["run"]
    assert set(run["roster"]) == {"254", "1678", "6369"}
    assert all(r["nickname"] is None for r in run["roster"].values())
    assert "announcer" in summary


def test_judge_start_failure_is_a_degradation_warning(fakes):
    fakes.state["started"] = False
    job = _job()
    summary, timings = _run(fakes, job)
    assert fakes.calls["start"] == 1 and not fakes.calls["run"] and not fakes.calls["save"]
    assert not summary and "announcer" not in timings
    assert len(job.warnings) == 1 and job.warnings[0][0] == "announcer"
    assert "did not start" in job.warnings[0][1]


@pytest.mark.parametrize("err", [announcer.AnnouncerError("HTTP 500 from /v1/transcribe: OOM"),
                                 RuntimeError("boom")])
def test_run_failure_is_one_degradation_warning_and_never_raises(fakes, err):
    fakes.state["run_error"] = err
    job = _job()
    summary, timings = _run(fakes, job)                 # must not raise
    assert not fakes.calls["save"] and not summary and "announcer" not in timings
    assert job.warnings == [("announcer", f"announcer transcript failed: "
                                          f"{type(err).__name__}: {err}")]
