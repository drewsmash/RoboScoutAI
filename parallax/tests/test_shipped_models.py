"""Every model the pipeline loads by default must be committed (via Git LFS).

Present on the dev machine is not enough: web/app.py preferred the det_v5 detectors from
Dec 3, and the FRC Judge server its v3 adapter, but neither was committed, so a fresh
clone silently fell back to det_v4 and ran without the judge.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Repo-relative model paths written as string literals in the app and deploy code.
MODEL_PATH_RE = re.compile(
    r"""["'](runs/(?:train|detect)/[\w.-]+/weights/[\w.-]+\.pt"""
    r"""|data/teacher/models/[\w.-]+\.(?:pt|tar)"""
    r"""|models/[\w.-]+\.pt)["']"""
)
SCAN_DIRS = ("web", "deploy")

# Defaults built from a folder constant plus a file name, which the scan cannot see.
DYNAMIC_DEFAULTS = (
    "data/teacher/models/s1_digits.pt",  # web/students/digit_reader.py
    "data/teacher/models/s4_embedder.pt",  # web/students/s4_embedder.py
    "data/teacher/models/field_keypoints_2026.pt",  # web/field/auto_calibrate.py
)


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, check=True, text=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout")


def _referenced_model_paths() -> dict[str, str]:
    refs: dict[str, str] = {}
    for top in SCAN_DIRS:
        for src in sorted((REPO / top).rglob("*")):
            if src.suffix not in (".py", ".sh") or not src.is_file():
                continue
            for m in MODEL_PATH_RE.finditer(src.read_text(errors="ignore")):
                refs.setdefault(m.group(1), str(src.relative_to(REPO)))
    for path in DYNAMIC_DEFAULTS:
        refs.setdefault(path, "DYNAMIC_DEFAULTS")
    return refs


def test_scan_finds_the_detector_defaults():
    refs = _referenced_model_paths()
    assert "runs/train/det_v5_yolo26l_1280/weights/best.pt" in refs
    assert "data/teacher/models/frc_judge_e4b_v3.tar" in refs


def test_default_models_are_committed_via_lfs():
    tracked = set(_git("ls-files", "-z").split("\0"))
    refs = _referenced_model_paths()

    missing = {p: src for p, src in refs.items() if p not in tracked}
    assert not missing, (
        "models the code loads are not committed (git add them; .gitattributes stores "
        f"them in LFS): {missing}"
    )

    attrs = _git("check-attr", "filter", "--", *sorted(refs))
    not_lfs = [
        line.split(":", 1)[0]
        for line in attrs.splitlines()
        if not line.endswith(": filter: lfs")
    ]
    assert not not_lfs, f"model files not stored in Git LFS (.gitattributes): {not_lfs}"
