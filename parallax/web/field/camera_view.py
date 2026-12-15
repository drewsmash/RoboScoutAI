"""A physical camera = a crop rect into the composite + overlay masks + its own
calibration. extract() turns a composite frame into this camera's working frame."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from web.field.composite_layout import load_layout
from web.field import store as field_store
from web.field.match_order import is_segment_version

# camera_segments slice naming (re-exported for callers of this module).
from web.field.view_names import (  # noqa: E402,F401
    MAIN_CAMERA, SLICE_SEP, camera_of, is_main_camera, slice_name)


@dataclass
class CameraView:
    name: str
    crop: tuple                  # (x, y, w, h) in full-composite pixels
    masks: tuple                 # tuple of (x, y, w, h), relative to crop origin
    calibration: Optional[object]  # web.field.calibration.CameraCalibration or None
    # First source frame this view must NOT feed tracking from (None: the whole
    # match). Set on corner views of a season whose broadcast re-tiles them at the
    # endgame (Season.endgame_layout_switch, 2025): after it their pixels no
    # longer match the crop/calibration. The HUD still shows the raw panel.
    active_until_frame: Optional[int] = None
    # First source frame this view feeds tracking from (None: from the start).
    # Set on camera_segments slices: a camera that moved mid-match becomes one
    # view per steady segment, active on [active_from_frame, active_until_frame).
    active_from_frame: Optional[int] = None
    # Physical camera this view is a slice of (None: the view IS the camera,
    # ``name``). Use ``physical_camera`` / ``camera_of`` to read it.
    camera: Optional[str] = None

    @property
    def physical_camera(self) -> str:
        return self.camera or self.name

    def active_at(self, frame_num: int) -> bool:
        return ((self.active_from_frame is None or frame_num >= self.active_from_frame)
                and (self.active_until_frame is None or frame_num < self.active_until_frame))

    def extract(self, composite_frame: np.ndarray) -> np.ndarray:
        x, y, w, h = self.crop
        crop = composite_frame[y:y + h, x:x + w].copy()  # copy: never mutate source
        for (mx, my, mw, mh) in self.masks:
            crop[my:my + mh, mx:mx + mw] = 0
        return crop


def load_views(event_key: str, selection: dict | None = None) -> list["CameraView"]:
    """Build the list of calibrated CameraViews for an event. Cameras without a
    saved calibration are omitted. 'main' is always ordered first so it remains the
    reference view for fusion.

    selection: optional {camera_name: version_id} map. When provided, each named
    camera uses the specified calibration version. Cameras not in the map (and
    cameras when selection is None) default to the latest version by created_at
    (with version_id as a microsecond-resolution tie-breaker).

    Falls back to the legacy field_store.load() when no versioned records exist,
    for backward compatibility with the single-file calibration format.

    Crops come from the event's own composite layout when it has one
    (web.field.composite_layout.load_layout(event_key=...)), else the global one.
    """
    layout = load_layout(event_key=event_key)   # per-event layout, else global
    views = []
    for name, cl in layout.items():
        versions = field_store.load_versions(event_key, name)
        if versions:
            chosen = None
            if selection and name in selection:
                chosen = next((v for v in versions if v["version_id"] == selection[name]), None)
            if chosen is None:
                # camera_segments "auto_segment" versions describe one window of
                # one match only: never the latest-version default.
                pool = [v for v in versions if not is_segment_version(v)] or versions
                chosen = max(pool,
                             key=lambda v: (v.get("created_at") or "", v.get("version_id") or ""))
            cal = chosen["calibration"]
        else:
            # Legacy fallback: single-file calibration (supports test mocks of field_store.load)
            cal = field_store.load(event_key, name)
            if cal is None:
                continue
        masks = cal.masks if (hasattr(cal, "masks") and cal.masks) else cl.masks
        views.append(CameraView(name=name, crop=cl.crop, masks=tuple(masks), calibration=cal))
    views.sort(key=lambda v: (v.name != "main", v.name))  # main first, then stable
    return views
