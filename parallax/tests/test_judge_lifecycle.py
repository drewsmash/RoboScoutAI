"""Tests for local Gemma 4 FRC Judge lifecycle, adapter bundling, and swarm profile wiring."""
from __future__ import annotations

import asyncio
import sys
import tarfile
from pathlib import Path

import pytest

from web import jev_reader, judge_lifecycle
from web.frc_judge import server as judge_server
from web.job_config import JobConfig


def test_local_jev_url_detection(monkeypatch):
    monkeypatch.delenv("JEV_URL", raising=False)
    assert not judge_lifecycle.is_local_jev_url()
    monkeypatch.setenv("JEV_URL", "https://api.typesafe.ai/v1/systemone")
    assert not judge_lifecycle.is_local_jev_url()
    monkeypatch.setenv("JEV_URL", "http://127.0.0.1:8105/v1/systemone")
    assert judge_lifecycle.is_local_jev_url()
    assert judge_lifecycle.health_url() == "http://127.0.0.1:8105/healthz"
    assert judge_lifecycle.port_from_url() == 8105
    monkeypatch.setenv("JEV_URL", "http://localhost:9200/v1/systemone")
    assert judge_lifecycle.is_local_jev_url()
    assert judge_lifecycle.health_url() == "http://localhost:9200/healthz"


def test_ensure_started_noop_when_up():
    calls = []

    async def fake_run(action):
        calls.append(action)
        return 0

    ok = asyncio.run(judge_lifecycle.ensure_started(check_fn=lambda: True, run_script=fake_run))
    assert ok is True
    assert calls == []


def test_ensure_started_cold_start_and_stop():
    state = {"up": False, "ticks": 0}
    actions = []
    now = [0.0]

    def check():
        if actions and actions[-1] == "start":
            state["ticks"] += 1
            if state["ticks"] >= 2:
                state["up"] = True
        elif actions and actions[-1] == "stop":
            state["up"] = False
        return state["up"]

    async def fake_run(action):
        actions.append(action)
        return 0

    async def fake_sleep(dt):
        now[0] += dt

    ok = asyncio.run(
        judge_lifecycle.ensure_started(
            ready_timeout=30.0,
            poll_interval=1.0,
            check_fn=check,
            run_script=fake_run,
            sleep_fn=fake_sleep,
            clock_fn=lambda: now[0],
        )
    )
    assert ok is True
    assert actions == ["start"]

    stopped = asyncio.run(
        judge_lifecycle.ensure_stopped(
            stop_timeout=10.0,
            poll_interval=0.5,
            check_fn=check,
            run_script=fake_run,
            sleep_fn=fake_sleep,
            clock_fn=lambda: now[0],
        )
    )
    assert stopped is True
    assert actions == ["start", "stop"]


def test_ensure_started_honors_should_stop():
    calls = []

    async def fake_run(action):
        calls.append(action)
        return 0

    ok = asyncio.run(
        judge_lifecycle.ensure_started(
            check_fn=lambda: False,
            run_script=fake_run,
            should_stop=lambda: True,
        )
    )
    assert ok is False
    assert calls == []


def test_resolve_adapter_dir_extracts_tar_once(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter_config.json").write_text('{"r": 16}')
    (src / "adapter_model.safetensors").write_bytes(b"weights-payload")

    bundle = tmp_path / "frc_judge_e4b_v3.tar"
    with tarfile.open(bundle, "w") as tf:
        tf.add(src / "adapter_config.json", arcname="adapter_config.json")
        tf.add(src / "adapter_model.safetensors", arcname="adapter_model.safetensors")

    out_dir = judge_server.resolve_adapter_dir(str(bundle))
    assert out_dir == tmp_path / "frc_judge_e4b_v3"
    assert (out_dir / "adapter_config.json").read_text() == '{"r": 16}'
    assert (out_dir / "adapter_model.safetensors").read_bytes() == b"weights-payload"

    # Second call hits cached extraction without rewriting files
    mtime = (out_dir / "adapter_model.safetensors").stat().st_mtime_ns
    out_dir_2 = judge_server.resolve_adapter_dir(str(bundle))
    assert out_dir_2 == out_dir
    assert (out_dir / "adapter_model.safetensors").stat().st_mtime_ns == mtime


def test_local_jev_session_defaults_concurrency_to_2(monkeypatch):
    monkeypatch.setenv("JEV_URL", "http://127.0.0.1:8105/v1/systemone")
    monkeypatch.delenv("CLEF_CONCURRENCY", raising=False)
    monkeypatch.delenv("JEV_TYPESAFE_API_TOKEN", raising=False)
    s = jev_reader.JevSession()
    assert s.available
    assert s.concurrency == 2

    monkeypatch.setenv("CLEF_CONCURRENCY", "4")
    s2 = jev_reader.JevSession()
    assert s2.concurrency == 4


def test_job_config_judge_knobs():
    cfg = JobConfig({})
    assert cfg.judge_phase_exclusive is True
    assert cfg.window_labels_alliance_rows is False
    cfg2 = JobConfig({"judge_phase_exclusive": False, "window_labels_alliance_rows": True})
    assert cfg2.judge_phase_exclusive is False
    assert cfg2.window_labels_alliance_rows is True


def test_runpod_profiles_judge_tier_exclusivity():
    runpod_dir = str(Path(__file__).resolve().parents[1] / "deploy" / "runpod")
    if runpod_dir not in sys.path:
        sys.path.insert(0, runpod_dir)
    import profiles

    env_24 = profiles.profile_env(profiles.tier_for_vram(24576))
    assert env_24["JEV_URL"] == "http://127.0.0.1:8105/v1/systemone"
    assert env_24["WINDOW_LABELS_LINEUP_MIN_P"] == "0.90"
    assert env_24["JUDGE_PHASE_EXCLUSIVE"] == "1"

    env_48 = profiles.profile_env(profiles.tier_for_vram(46068))
    assert env_48["JUDGE_PHASE_EXCLUSIVE"] == "0"

    env_80 = profiles.profile_env(profiles.tier_for_vram(81559))
    assert env_80["JUDGE_PHASE_EXCLUSIVE"] == "0"

    env_no_judge = profiles.profile_env(profiles.tier_for_vram(81559), use_local_judge=False)
    assert "JEV_URL" not in env_no_judge
    assert "WINDOW_LABELS_LINEUP_MIN_P" not in env_no_judge
    assert "JUDGE_PHASE_EXCLUSIVE" not in env_no_judge
