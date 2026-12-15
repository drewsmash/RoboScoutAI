"""Cloud GPU rental status for RoboScout Vision (RunPod / vast.ai).

Rental API keys stay in parallax/.env (or the process env). This module only
reports whether they are configured and how to drive the Parallax CLI — it
never rents a pod from the web app.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ramscout.paths import bundle_root

PARALLAX_ROOT = bundle_root() / "parallax"
CLI = PARALLAX_ROOT / "deploy" / "runpod" / "runpod_cli.py"
STATE = PARALLAX_ROOT / "deploy" / "runpod" / ".state.json"


PROVIDERS: list[dict[str, Any]] = [
    {
        "id": "runpod",
        "name": "RunPod",
        "url": "https://www.runpod.io/",
        "env_key": "RUNPOD_API",
        "best_for": "Default Secure-cloud path; swarm for whole events",
        "signup": "Console → Settings → API Keys",
        "cli": [
            "rp gpus",
            'rp up --gpu "NVIDIA GeForce RTX 4090" --yes --secrets-from-env',
            "rp tunnel --reconnect   # then open the tunneled URL",
        ],
    },
    {
        "id": "vast",
        "name": "vast.ai",
        "url": "https://vast.ai/",
        "env_key": "VASTAI_API",
        "best_for": "Cheapest spot GPUs (e.g. RTX 5090); pick a specific offer",
        "signup": "Account → API key + register SSH public key",
        "cli": [
            'rp vast-offers --gpu "RTX 5090" --max-dph 1.0',
            "rp up --provider vast --offer <ID> --secrets-from-env",
            "rp tunnel --reconnect",
        ],
    },
]


def _load_dotenv_keys() -> dict[str, str]:
    """Read key names from parallax/.env without requiring python-dotenv."""
    path = PARALLAX_ROOT / ".env"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and not val.startswith("your-") and val not in {"...", "hf_..."}:
            out[key] = val
    return out


def _configured(env_key: str, dotenv: dict[str, str]) -> bool:
    return bool((os.environ.get(env_key) or "").strip() or dotenv.get(env_key))


def status() -> dict[str, Any]:
    dotenv = _load_dotenv_keys()
    providers = []
    for row in PROVIDERS:
        providers.append(
            {
                **{k: v for k, v in row.items() if k != "env_key"},
                "env_key": row["env_key"],
                "configured": _configured(row["env_key"], dotenv),
            }
        )
    state = None
    if STATE.is_file():
        try:
            import json

            state = json.loads(STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {"error": "unreadable .state.json"}

    return {
        "cli_path": str(CLI.relative_to(bundle_root())) if CLI.is_file() else None,
        "cli_ready": CLI.is_file(),
        "alias": "alias rp='.venv/bin/python deploy/runpod/runpod_cli.py'  # from parallax/",
        "docs": "docs/GPU_RENTAL.md",
        "tunnel_hint": "Default tunnel http://localhost:8014 → pod :8004; use a free local port (e.g. 8200) if needed",
        "required_app_keys": ["TBA_API_KEY", "HF_TOKEN"],
        "optional_reader": "JEV_TYPESAFE_API_TOKEN (or TEAM_READER=local)",
        "providers": providers,
        "pod_state": state,
        "recommended": [
            {"gpu": "RTX 4090 / 5090 24GB", "why": "Best $/match for single-pod weekends"},
            {"gpu": "A40 / L40S 48GB", "why": "Headroom + RunPod Secure stock"},
            {"gpu": "RTX 5090 on vast.ai", "why": "Often ~$0.75–1/h spot"},
        ],
        "notes": [
            "Rental keys (RUNPOD_API / VASTAI_API) never leave your laptop.",
            "The web UI does not charge cards — rent/terminate via the CLI.",
            "First boot downloads SAM 3 (~10–15 min).",
        ],
    }
