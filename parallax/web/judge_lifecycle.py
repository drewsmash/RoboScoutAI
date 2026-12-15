"""Phase-exclusive lifecycle for the local Gemma 4 E4B FRC Judge server.

Mirrors ``web/vllm_lifecycle.py`` for the local ``POST /v1/systemone`` judge
(``web/start_judge.sh`` / ``web/stop_judge.sh`` on ``127.0.0.1:8105``):

- On 24 GB cards (local RTX 3090, RunPod/Vast ``t24``): ``judge_phase_exclusive``
  is ON by default. A job stops any running bf16 judge (~14.8 GiB) before SAM 3
  tracking precompute so tracking gets the whole card, starts it (~15-20 s) once
  tracking finishes (for live bumper reads and/or the finalize ``window_labels``
  lineup pass), and stops it in ``finally`` so idle VRAM between matches is 0 GiB.
- On >= 40 GB cards (RunPod/Vast ``t48`` / ``t80`` / ``t141``): ``profiles.py``
  sets ``JUDGE_PHASE_EXCLUSIVE=0`` and ``serve.sh`` pre-starts the bf16 judge so
  it stays hot and resident alongside SAM 3 (0 s per-match startup overhead).
- When ``JEV_URL`` is unset or points to a remote host (e.g. TypeSafe Cloud Jev),
  every helper here is a fast no-op.

All effectful inputs (readiness check, script runner, sleep, clock) are
injectable for unit tests.
"""
from __future__ import annotations

import asyncio
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Awaitable, Callable, Optional

_PROJECT_ROOT = Path(__file__).parent.parent

JUDGE_START_TIMEOUT = float(os.environ.get("FRC_JUDGE_START_TIMEOUT", "180"))
JUDGE_STOP_TIMEOUT = float(os.environ.get("FRC_JUDGE_STOP_TIMEOUT", "30"))
_POLL_SECONDS = 1.5


def local_jev_url(url: Optional[str] = None) -> str:
    """Return the configured ``JEV_URL`` if it targets localhost, else ``""``."""
    raw = (os.environ.get("JEV_URL", "") if url is None else url).strip()
    if raw.startswith(("http://127.0.0.1", "http://localhost")):
        return raw
    return ""


def is_local_jev_url(url: Optional[str] = None) -> bool:
    return bool(local_jev_url(url))


def health_url(url: Optional[str] = None) -> str:
    """Derive ``http://127.0.0.1:<port>/healthz`` from ``JEV_URL``."""
    raw = local_jev_url(url) or "http://127.0.0.1:8105/v1/systemone"
    p = urllib.parse.urlparse(raw)
    host = p.hostname or "127.0.0.1"
    port = p.port or 8105
    return f"http://{host}:{port}/healthz"


def port_from_url(url: Optional[str] = None) -> int:
    raw = local_jev_url(url) or "http://127.0.0.1:8105/v1/systemone"
    return urllib.parse.urlparse(raw).port or 8105


def _default_check() -> bool:
    """True when the local FRC Judge answers ``GET /healthz`` with 200."""
    try:
        req = urllib.request.Request(health_url(), method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


async def _default_run_script(action: str) -> int:
    """Invoke ``web/start_judge.sh`` or ``web/stop_judge.sh``."""
    script = _PROJECT_ROOT / "web" / f"{action}_judge.sh"
    env = dict(os.environ)
    env.setdefault("FRC_JUDGE_PORT", str(port_from_url()))
    proc = await asyncio.create_subprocess_exec(
        str(script),
        cwd=str(_PROJECT_ROOT),
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    rc = await proc.wait()
    if rc != 0:
        print(f"  [frc_judge] {script.name} exited {rc}")
    return int(rc or 0)


async def ensure_started(
    *,
    ready_timeout: Optional[float] = None,
    poll_interval: float = _POLL_SECONDS,
    check_fn: Callable[[], bool] = _default_check,
    run_script: Callable[[str], Awaitable[int]] = _default_run_script,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock_fn: Optional[Callable[[], float]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> bool:
    """Ensure the local FRC Judge server answers ``/healthz``. Returns True when ready."""
    if check_fn():
        return True
    if should_stop and should_stop():
        return False
    rc = await run_script("start")
    if rc != 0:
        return False
    timeout = JUDGE_START_TIMEOUT if ready_timeout is None else float(ready_timeout)
    loop_clock = clock_fn or asyncio.get_running_loop().time
    deadline = loop_clock() + timeout
    while loop_clock() < deadline:
        if check_fn():
            return True
        if should_stop and should_stop():
            return False
        await sleep_fn(poll_interval)
    return bool(check_fn())


async def ensure_stopped(
    *,
    stop_timeout: Optional[float] = None,
    poll_interval: float = 0.5,
    check_fn: Callable[[], bool] = _default_check,
    run_script: Callable[[str], Awaitable[int]] = _default_run_script,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock_fn: Optional[Callable[[], float]] = None,
) -> bool:
    """Ensure the local FRC Judge server is stopped and GPU memory released."""
    if not check_fn():
        return True
    await run_script("stop")
    timeout = JUDGE_STOP_TIMEOUT if stop_timeout is None else float(stop_timeout)
    loop_clock = clock_fn or asyncio.get_running_loop().time
    deadline = loop_clock() + timeout
    while loop_clock() < deadline:
        if not check_fn():
            return True
        await sleep_fn(poll_interval)
    return not check_fn()
