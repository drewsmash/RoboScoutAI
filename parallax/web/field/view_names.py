"""View-name helpers for camera_segments slices (pure, import-light).

A camera that moved mid-match is split into steady-segment slices
(docs/mid-match-camera-moves-2026-11.md): slice 0 keeps the camera's own name,
slice k >= 1 is named f"{camera}{SLICE_SEP}{k}". View names without the
separator are physical cameras (every job with the knob off), so every helper
here is the identity on them.
"""
from __future__ import annotations

SLICE_SEP = "~"
MAIN_CAMERA = "main"


def slice_name(camera: str, k: int) -> str:
    """View name of ``camera``'s k-th steady-segment slice (k=0: the camera name)."""
    return camera if k == 0 else f"{camera}{SLICE_SEP}{k}"


def camera_of(view_or_name) -> str:
    """The physical camera of a CameraView or of a view name ("corner_left~2" ->
    "corner_left"; a plain name is returned unchanged)."""
    if isinstance(view_or_name, str):
        return view_or_name.split(SLICE_SEP, 1)[0]
    cam = getattr(view_or_name, "camera", None)
    return cam if cam else camera_of(view_or_name.name)


def is_main_camera(view_or_name) -> bool:
    """True for the main camera's view(s), whatever its slice."""
    return camera_of(view_or_name) == MAIN_CAMERA
