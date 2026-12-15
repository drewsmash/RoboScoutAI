"""Staggered jobs: the SAM-phase lock.

Off at the defaults (one job, no lock file). When on, one holder at a time,
in one process (asyncio lock) and across processes (flock on a shared file;
two lock objects on one path stand in for two processes, since flock is per
open file). A job that is stopped while waiting gives up within a poll and
holds nothing.
"""
import asyncio

import web.app as app_module
from web.app import _SamPhaseLock


def test_disabled_at_defaults(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_CONCURRENT_JOBS", 1)
    monkeypatch.setattr(app_module, "SAM_PHASE_EXCLUSIVE", True)
    assert not _SamPhaseLock("").enabled


def test_enabled_by_lock_file_or_job_count(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "SAM_PHASE_EXCLUSIVE", True)
    monkeypatch.setattr(app_module, "MAX_CONCURRENT_JOBS", 1)
    assert _SamPhaseLock(str(tmp_path / "sam.lock")).enabled
    monkeypatch.setattr(app_module, "MAX_CONCURRENT_JOBS", 2)
    assert _SamPhaseLock("").enabled
    monkeypatch.setattr(app_module, "SAM_PHASE_EXCLUSIVE", False)
    assert not _SamPhaseLock("").enabled
    assert not _SamPhaseLock(str(tmp_path / "sam.lock")).enabled


def test_one_holder_at_a_time_in_one_process():
    async def run():
        lock = _SamPhaseLock("")
        assert await lock.acquire()
        assert lock.locked()
        second = asyncio.create_task(lock.acquire())
        await asyncio.sleep(0.05)
        assert not second.done()
        lock.release()
        assert await asyncio.wait_for(second, timeout=3)
        lock.release()
        assert not lock.locked()

    asyncio.run(run())


def test_lock_file_excludes_another_process(tmp_path):
    async def run():
        path = str(tmp_path / "sam.lock")
        a, b = _SamPhaseLock(path), _SamPhaseLock(path)
        assert await a.acquire()
        assert b.locked()
        second = asyncio.create_task(b.acquire())
        await asyncio.sleep(0.05)
        assert not second.done()
        a.release()
        assert await asyncio.wait_for(second, timeout=5)
        assert a.locked()
        b.release()
        assert not a.locked() and not b.locked()

    asyncio.run(run())


def test_stop_while_waiting_in_one_process_holds_nothing():
    async def run():
        lock = _SamPhaseLock("")
        assert await lock.acquire()
        stopped = {"v": False}
        waiter = asyncio.create_task(lock.acquire(should_stop=lambda: stopped["v"]))
        await asyncio.sleep(0.05)
        stopped["v"] = True
        assert await asyncio.wait_for(waiter, timeout=5) is False
        lock.release()
        # the stopped waiter took nothing: the lock is free for the next job
        assert not lock.locked()
        assert await asyncio.wait_for(lock.acquire(), timeout=3)
        lock.release()

    asyncio.run(run())


def test_stop_while_waiting_on_the_lock_file_holds_nothing(tmp_path):
    async def run():
        path = str(tmp_path / "sam.lock")
        a, b = _SamPhaseLock(path), _SamPhaseLock(path)
        assert await a.acquire()
        stopped = {"v": False}
        waiter = asyncio.create_task(b.acquire(should_stop=lambda: stopped["v"]))
        await asyncio.sleep(0.05)
        stopped["v"] = True
        assert await asyncio.wait_for(waiter, timeout=5) is False
        # b released its in-process half and its file handle
        assert b._fd is None and not b._local.locked()
        a.release()
        assert await asyncio.wait_for(b.acquire(), timeout=5)
        b.release()

    asyncio.run(run())


def test_release_sam_phase_is_idempotent_and_a_no_op_when_not_held(monkeypatch):
    released = []

    class FakeLock:
        def release(self):
            released.append(1)

    monkeypatch.setattr(app_module, "_sam_phase_lock", FakeLock())
    job = app_module.InferenceJob.__new__(app_module.InferenceJob)
    job._holds_sam_phase = False
    job._release_sam_phase()
    assert released == []
    job._holds_sam_phase = True
    job._release_sam_phase()
    job._release_sam_phase()
    assert released == [1] and job._holds_sam_phase is False
