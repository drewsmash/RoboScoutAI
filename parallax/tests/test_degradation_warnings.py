"""Quality-degrading failures (SAM2 init, gallery load, frame evidence) must
be surfaced to the client, not just printed — a silently degraded run
invalidates A/B comparisons. One websocket message per component; repeats
increment a count instead of spamming."""
import asyncio

from web.app import InferenceJob


class RecordingWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(payload)


def _make_job(websocket):
    job = InferenceJob.__new__(InferenceJob)
    job.websocket = websocket
    job._websocket_send_lock = asyncio.Lock()
    return job


def test_warn_degraded_records_and_sends():
    async def run():
        ws = RecordingWebSocket()
        job = _make_job(ws)
        await job._warn_degraded("sam2", "SAM2 init failed; fell back to Kalman tracking")
        return job, ws

    job, ws = asyncio.run(run())
    assert len(job.degradation_warnings) == 1
    assert job.degradation_warnings[0]["component"] == "sam2"
    degraded = [m for m in ws.messages if m.get("type") == "degradation_warning"]
    assert len(degraded) == 1
    assert degraded[0]["component"] == "sam2"
    assert "Kalman" in degraded[0]["message"]


def test_warn_degraded_dedupes_per_component():
    async def run():
        ws = RecordingWebSocket()
        job = _make_job(ws)
        for _ in range(50):  # e.g. frame-evidence failure every frame
            await job._warn_degraded("frame_evidence", "record failed: disk full")
        await job._warn_degraded("gallery", "gallery load failed")
        return job, ws

    job, ws = asyncio.run(run())
    degraded = [m for m in ws.messages if m.get("type") == "degradation_warning"]
    assert len(degraded) == 2  # one per component, not 51
    assert len(job.degradation_warnings) == 2
    frame_ev = next(w for w in job.degradation_warnings
                    if w["component"] == "frame_evidence")
    assert frame_ev["count"] == 50


def test_warn_degraded_without_websocket_does_not_raise():
    async def run():
        job = _make_job(None)
        await job._warn_degraded("sam2", "no client attached")
        return job

    job = asyncio.run(run())
    assert job.degradation_warnings[0]["component"] == "sam2"


# --- post-job warnings and silent CUDA OOMs (Dec 5: window labels and floor
# fuel died on a full 3090, the job still ended "completed") ---------------

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from web.app import _clip_reason, _is_gpu_oom  # noqa: E402

OOM_TEXT = ("CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total "
            "capacity of 23.56 GiB of which 3.12 MiB is free. " + "x" * 400)


class OutOfMemoryError(RuntimeError):  # same name as torch.OutOfMemoryError
    pass


def test_gpu_oom_text_is_recognised():
    assert _is_gpu_oom(f"error: OutOfMemoryError: {OOM_TEXT}")
    assert _is_gpu_oom(OutOfMemoryError("anything"))
    assert _is_gpu_oom("RuntimeError: CUDA error: out of memory")
    assert not _is_gpu_oom("request errors: 300 of 2000 in the digit pass")


def test_long_reasons_are_clipped_for_the_banner():
    clipped = _clip_reason(OOM_TEXT)
    assert len(clipped) == 240 and clipped.endswith("…")
    assert _clip_reason("short\n reason") == "short reason"


def test_a_warning_after_the_log_closed_is_appended_to_the_match_log(tmp_path):
    log = tmp_path / "match.log"
    log.write_text("=== header ===\n")

    async def run():
        job = _make_job(None)
        job._log_file, job._log_path = None, log       # closed, as in the post-job stages
        await job._warn_degraded("window_labels", "aborted (OOM)")
        await job._warn_degraded("window_labels", "aborted (OOM)")   # repeat: count only
        return job

    asyncio.run(run())
    lines = log.read_text().splitlines()
    assert lines[0] == "=== header ==="
    assert len(lines) == 2
    assert lines[1].endswith("(post-job) [DEGRADED] window_labels: aborted (OOM)")


def test_a_warning_while_the_log_is_open_is_not_written_twice(tmp_path):
    log = tmp_path / "match.log"
    log.write_text("")

    async def run():
        job = _make_job(None)
        job._log_file, job._log_path = object(), log   # open: print mirrors into it
        await job._warn_degraded("floor_fuel", "step failed")

    asyncio.run(run())
    assert log.read_text() == ""


def test_floor_fuel_step_errors_become_one_counted_warning():
    def boom(frame):
        raise OutOfMemoryError(OOM_TEXT)

    async def run():
        ws = RecordingWebSocket()
        job = _make_job(ws)
        job._floor_fuel_tracker = SimpleNamespace(view_maps={"main": object()})
        job.video_fps = 30.0
        job.views = [SimpleNamespace(name="main", extract=boom)]
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        for fn in (120, 121, 122):
            job._step_floor_fuel(fn, frame, [], {}, None)
        assert [f for f, _ in job._floor_fuel_err_pending] == [120, 121, 122]
        assert all(isinstance(why, str) for _, why in job._floor_fuel_err_pending)
        await job._flush_floor_fuel_warnings()
        await job._flush_floor_fuel_warnings()          # nothing pending: no-op
        return job, ws

    job, ws = asyncio.run(run())
    assert len(job.degradation_warnings) == 1
    w = job.degradation_warnings[0]
    assert w["component"] == "floor_fuel" and w["count"] == 3
    assert "frame 120" in w["message"] and "ran out of memory" in w["message"]
    assert len(w["message"]) < 450                      # torch's OOM text is clipped
    assert len([m for m in ws.messages if m.get("type") == "degradation_warning"]) == 1
    assert job._floor_fuel_err_pending is None
