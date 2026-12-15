"""Bridge to the vendored Parallax (frc-vision-scorer) pipeline.

Parallax lives under ``parallax/`` (AGPL-3.0). RoboScoutAI can report its
status, fetch model weights, and start / stop the Parallax web app as a
sibling process on ``FRC_PORT`` / ``PARALLAX_PORT`` (default 8100).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from ramscout.paths import bundle_root

PARALLAX_ROOT = bundle_root() / "parallax"
DEFAULT_PORT = int(os.environ.get("FRC_PORT") or os.environ.get("PARALLAX_PORT") or "8100")
PID_FILE = Path(os.environ.get("PARALLAX_PID_FILE") or "/tmp/roboscout-parallax.pid")
LOG_FILE = Path(os.environ.get("PARALLAX_LOG_FILE") or "/tmp/roboscout-parallax.log")


def public_base_url(port: int | None = None) -> str:
    """URL browsers should open (Docker sets PARALLAX_PUBLIC_URL)."""
    explicit = (os.environ.get("PARALLAX_PUBLIC_URL") or "").strip().rstrip("/")
    if explicit:
        return explicit
    internal = (os.environ.get("PARALLAX_URL") or "").strip().rstrip("/")
    # Prefer localhost for browser links even when the app talks to a Docker service name.
    if internal and "://vision:" not in internal and "://parallax:" not in internal:
        return internal
    return f"http://127.0.0.1:{int(port or DEFAULT_PORT)}"


def internal_base_url(port: int | None = None) -> str:
    """Base URL for server-side calls to Vision (Compose service name OK)."""
    explicit = (os.environ.get("PARALLAX_URL") or "").strip().rstrip("/")
    if explicit:
        return explicit
    return f"http://127.0.0.1:{int(port or DEFAULT_PORT)}"


def fetch_scouting_export(event_key: str, port: int | None = None) -> dict[str, Any]:
    """Pull a whole-event scouting export from a running Vision instance."""
    key = (event_key or "").strip()
    if not key:
        return {"ok": False, "error": "event_key required"}
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", key):
        return {"ok": False, "error": "invalid event_key"}
    base = internal_base_url(port)
    url = f"{base}/api/scouting/{key}/export"
    try:
        with urlopen(url, timeout=90) as resp:
            raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
    except (URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc), "url": url}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "Vision export was not a JSON object", "url": url}
    return {"ok": True, "payload": payload, "url": url, "event_key": key}

# Weights the live pipeline expects (mirrors Parallax README + HF cards).
ESSENTIAL_WEIGHTS: list[dict[str, str]] = [
    {
        "path": "runs/train/det_v5_yolo26l_1280/weights/best.pt",
        "hf_repo": "TeamParadox/parallax-det-v5",
        "hf_file": "det_v5_yolo26l_1280.pt",
        "note": "Unified detector (main view)",
    },
    {
        "path": "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        "hf_repo": "TeamParadox/parallax-det-v5",
        "hf_file": "det_v5_rtdetrl_1024.pt",
        "note": "Unified detector (corner views)",
    },
    {
        "path": "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt",
        "hf_repo": "TeamParadox/parallax-bumper-detector",
        "hf_file": "frc_bumpers_equipment_hardneg.pt",
        "note": "Bumper detector",
    },
    {
        "path": "runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt",
        "hf_repo": "TeamParadox/parallax-field-detector",
        "hf_file": "hub_zone_yolo26s_2026cur_v2.pt",
        "note": "Field / hub / fuel detector",
    },
    {
        "path": "data/teacher/models/s1_digits.pt",
        "hf_repo": "TeamParadox/parallax-team-number-reader",
        "hf_file": "s1_digits.pt",
        "note": "Digit reader (PARSeq student)",
    },
    {
        "path": "data/teacher/models/s4_embedder.pt",
        "hf_repo": "TeamParadox/parallax-robot-embedder",
        "hf_file": "s4_embedder.pt",
        "note": "Robot re-ID embedder",
    },
    {
        "path": "data/teacher/models/field_keypoints_2026.pt",
        "hf_repo": "TeamParadox/parallax-field-keypoints-2026",
        "hf_file": "field_keypoints_2026.pt",
        "note": "2026 field keypoint calibrator",
    },
    {
        "path": "models/fuel_yolo26s.pt",
        "hf_repo": "TeamParadox/parallax-fuel-detector",
        "hf_file": "fuel_yolo26s.pt",
        "note": "Fuel piece detector",
    },
    {
        "path": "models/fuel_launch_net.pt",
        "hf_repo": "TeamParadox/parallax-fuel-launch",
        "hf_file": "fuel_launch_net.pt",
        "note": "Fuel launch detector",
    },
]


def available() -> bool:
    return (PARALLAX_ROOT / "web" / "app.py").is_file()


def upstream_pin() -> str:
    path = PARALLAX_ROOT / "UPSTREAM_SHA.txt"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip().splitlines()[0].strip()


def _weight_ok(rel: str) -> dict[str, Any]:
    path = PARALLAX_ROOT / rel
    if not path.is_file():
        return {"path": rel, "present": False, "bytes": 0, "ready": False}
    size = path.stat().st_size
    # Git LFS pointers are ~130 bytes; real weights are multi-MB.
    ready = size > 10_000
    return {"path": rel, "present": True, "bytes": size, "ready": ready}


def weights_status() -> list[dict[str, Any]]:
    rows = []
    for spec in ESSENTIAL_WEIGHTS:
        row = dict(spec)
        row.update(_weight_ok(spec["path"]))
        rows.append(row)
    return rows


def env_status() -> dict[str, bool]:
    return {
        "tba": bool((os.environ.get("TBA_API_KEY") or "").strip()),
        "hf": bool((os.environ.get("HF_TOKEN") or "").strip()),
        "jev": bool((os.environ.get("JEV_TYPESAFE_API_TOKEN") or "").strip()),
        "parallax_dotenv": (PARALLAX_ROOT / ".env").is_file(),
    }


def _read_pid() -> int | None:
    if not PID_FILE.is_file():
        return None
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def _http_ok(port: int, timeout: float = 1.5) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/", timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 500
    except (URLError, OSError, TimeoutError):
        return False


def status(port: int | None = None) -> dict[str, Any]:
    port = int(port or DEFAULT_PORT)
    pid = _read_pid()
    weights = weights_status()
    ready_n = sum(1 for w in weights if w["ready"])
    base = public_base_url(port)
    from ramscout.brand import VISION_ENGINE, VISION_NAME

    return {
        "available": available(),
        "name": VISION_NAME,
        "engine": VISION_ENGINE,
        "root": str(PARALLAX_ROOT),
        "upstream_sha": upstream_pin(),
        "license": "AGPL-3.0-only",
        "port": port,
        "pid": pid,
        "running": pid is not None or _docker_reachable(),
        "reachable": _http_ok(port) or _docker_reachable(),
        "ui_url": f"{base}/",
        "calibrate_url": f"{base}/calibrate",
        "scouting_url": f"{base}/scouting",
        "weights_ready": ready_n,
        "weights_total": len(weights),
        "weights": weights,
        "env": env_status(),
        "notes": [
            f"{VISION_NAME} is RoboScoutAI's multi-camera engine (upstream {VISION_ENGINE}, AGPL).",
            "Docker: set ROBOSCOUT_PORT / PARALLAX_PORT in .env.docker, then docker compose up.",
            "Default TEAM_READER=local; add Jev/HF keys only when you want hosted identity.",
            "Detection / location / identity carry across seasons; scoring metrics are per-game.",
        ],
    }


def _docker_reachable() -> bool:
    """When RoboScout runs in Compose, Parallax may be another service (no local PID)."""
    url = (os.environ.get("PARALLAX_URL") or "").strip().rstrip("/")
    if not url:
        return False
    try:
        with urlopen(f"{url}/", timeout=1.5) as resp:
            return 200 <= getattr(resp, "status", 200) < 500
    except (URLError, OSError, TimeoutError):
        return False


def _load_dotenv() -> None:
    env_path = PARALLAX_ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def start(port: int | None = None) -> dict[str, Any]:
    if not available():
        return {"ok": False, "error": "parallax/ not found in this checkout"}
    port = int(port or DEFAULT_PORT)
    existing = _read_pid()
    if existing and _http_ok(port):
        return {"ok": True, "already_running": True, **status(port)}

    _load_dotenv()
    python = sys.executable
    # Prefer a dedicated parallax venv when present.
    venv_py = PARALLAX_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file():
        python = str(venv_py)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["FRC_PORT"] = str(port)
    env["PYTHONPATH"] = str(PARALLAX_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    log_fh = open(LOG_FILE, "a", encoding="utf-8")  # noqa: SIM115
    proc = subprocess.Popen(
        [python, "web/app.py"],
        cwd=str(PARALLAX_ROOT),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")

    # Brief wait so callers can show reachable=true when boot is fast.
    for _ in range(20):
        if _http_ok(port):
            break
        if proc.poll() is not None:
            return {
                "ok": False,
                "error": f"Parallax exited early (code {proc.returncode}). See {LOG_FILE}",
                "log": str(LOG_FILE),
                **status(port),
            }
        time.sleep(0.25)
    return {"ok": True, "already_running": False, "log": str(LOG_FILE), **status(port)}


def stop() -> dict[str, Any]:
    pid = _read_pid()
    if pid is None:
        PID_FILE.unlink(missing_ok=True)
        return {"ok": True, "stopped": False, "message": "not running"}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        PID_FILE.unlink(missing_ok=True)
        return {"ok": False, "error": str(exc)}
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(0.1)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    PID_FILE.unlink(missing_ok=True)
    return {"ok": True, "stopped": True, "pid": pid}


def seasons_summary() -> list[dict[str, Any]]:
    """Read Parallax season registry without importing its heavy web stack."""
    season_py = PARALLAX_ROOT / "web" / "field" / "season.py"
    if not season_py.is_file():
        return []
    # Prefer JSON field layouts as a lightweight inventory.
    field_dir = PARALLAX_ROOT / "data" / "field"
    rows = []
    for path in sorted(field_dir.glob("*-welded.json")) + sorted(field_dir.glob("*-crescendo.json")) + sorted(
        field_dir.glob("*-chargedup.json")
    ):
        stem = path.stem
        year = int(stem[:4]) if stem[:4].isdigit() else None
        rows.append({"stem": stem, "year": year, "path": str(path.relative_to(PARALLAX_ROOT))})
    # Dedupe
    seen = set()
    out = []
    for row in rows:
        if row["stem"] in seen:
            continue
        seen.add(row["stem"])
        out.append(row)
    return out


def new_game_checklist(year: int = 2027) -> dict[str, Any]:
    """Actionable checklist for standing up a new FRC season in Parallax + RoboScoutAI."""
    return {
        "year": year,
        "carries_over": [
            "Robot / bumper detectors (retrain only if a new game-piece class is needed)",
            "Digit reader + robot embedder (season-agnostic appearance)",
            "Multi-camera field tracker + SAM 3 identity machinery",
            "Calibration solve math (AprilTags + keypoints pipeline)",
        ],
        "must_update": [
            {
                "item": "AprilTag layout JSON",
                "where": f"parallax/data/field/{year}-<game>-welded.json",
                "source": "WPILib allwpilib AprilTag field layout",
            },
            {
                "item": "Season registry entry",
                "where": "parallax/web/field/season.py → SEASONS",
                "also": f"ramscout/games/{year}.json",
            },
            {
                "item": "Field keypoint calibrator weights",
                "where": f"parallax/data/teacher/models/field_keypoints_{year}.pt",
                "playbook": "parallax/docs/2027-kickoff-calibration-retrain.md",
            },
            {
                "item": "Scouting metrics / scoring rules",
                "where": f"parallax/web/scouting/games/<game>{year}.py + metrics with years=({year},)",
                "note": "Parallax intentionally ships detection/identity first; scoring is per-game.",
            },
            {
                "item": "RoboScoutAI field art + landmarks",
                "where": f"web/fields/{year}.png + ramscout/games/{year}.json",
            },
            {
                "item": "Optional game-piece detector class",
                "where": "YOLO field model retrain when the piece looks unlike prior seasons",
            },
        ],
        "kickoff_hours": "~2.5 h synthetic calib render+train on a 48 GB cloud GPU (~$3)",
        "template_game_json": f"ramscout/games/_template_{year}.json",
    }


def write_status_json(path: Path | None = None) -> Path:
    path = path or (bundle_root() / "data" / "parallax_status.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status(), indent=2), encoding="utf-8")
    return path
