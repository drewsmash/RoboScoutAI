# Mid-match camera moves: steady segments instead of dropping the camera

Status: in progress (branch `camera-segments`, from main cfd213b3, 2026-11-28).
Knob: `camera_segments` (env `CAMERA_SEGMENTS`), **default OFF** until the A/B.

## Problem

`corner_per_match.corner_step` runs `camera_motion.detect_camera_move` (tags only,
3 s stride, ONE split) and **drops** a corner for the whole match when it moved.
The per-match logs show this is common: 2026cur corner_left moved mid-match on 15
matches (qm9, 38, 41, 46, 56, 68, 69, 78 ... 50-165 px), corner_right on 12;
2026cabl 19, 2026cascmp 18. Every drop throws away 30-160 s of good footage.
Main has no mid-match handling: the start-of-job check covers the first range
only; `drift_monitor` just warns after a move.

## Design (view slices)

A camera that moves mid-match is split into **steady segments**. Each segment
becomes its own `CameraView` slice with its own calibration and an active
window `[active_from_frame, active_until_frame)`. The moving gap between
segments belongs to no slice, so nothing from that camera feeds tracking
during the pan/zoom (SAM3 never sees the jump; field tracks coast).

This generalises the 2025 endgame re-tile cutoff (`active_until_frame`,
`_frame_views`, `build_view_frame_plan(end_frame=)`, blind-zone phases), which
already proves the "view stops feeding at frame F" path end to end.

### 1. Segmentation: `web/field/camera_segments.py` (new, pure apart from video reads)

```python
@dataclass
class SegmentConfig:
    coarse_stride_s: float = 2.0     # coarse sample cadence
    fine_step_s: float = 0.2         # fine scan cadence inside a coarse jump
    move_px: float = 8.0             # shift vs the segment reference that counts as moved
    settle_px: float = 1.5           # frame-to-frame shift that counts as still
    settle_s: float = 1.0            # stillness needed to call the camera settled
    min_segment_s: float = 4.0       # shorter steady runs are folded into the gap
    confirm_samples: int = 1         # extra coarse samples that must confirm a move
    work_width: int = 640            # downscale width for ORB registration
    min_tags_for_tag_shift: int = 2  # tag-centre shift used when >= N common tags

@dataclass
class CameraSegments:
    camera: str
    segments: list[tuple[int, int]]  # steady [f_start, f_end] (inclusive), frame order
    gaps: list[tuple[int, int]]      # excised moving windows (f_move_start, f_move_end)
    moves: list[dict]                # per move: {t_s, f_move_start, f_move_end, shift_px, method}
    samples: int                     # frames decoded
    seconds: float
    @property
    def moved(self) -> bool: ...     # len(segments) > 1 or gaps non-empty

def find_camera_segments(video, cams: dict[str, tuple[crop, masks]], frame_range,
                         fps, detect_fn=None, cfg=None) -> dict[str, CameraSegments]
```

* Coarse pass: one decode per sampled frame shared by all cameras. Shift of each
  sample vs the **current segment's reference** (not the previous sample, so a
  slow creep accumulates): median AprilTag-centre displacement when
  >= `min_tags_for_tag_shift` common tags, else ORB/RANSAC homography p90 inlier
  shift (`view_registration.register_views`; robots are RANSAC outliers). A
  failed registration (blur mid-pan) counts as moving.
* Fine pass on a coarse jump t_a -> t_b: scan at `fine_step_s` for the last
  frame still on the old reference (`f_move_start`) and the first frame after
  which frame-to-frame shift stays < `settle_px` for `settle_s`
  (`f_move_end`; may extend past t_b). The new reference is `f_move_end`.
* A move must persist (`confirm_samples`): a transient occlusion / bad
  registration that returns to the reference is not a move.
* Multiple moves per match supported; segments < `min_segment_s` fold into the gap.

### 2. Per-segment calibration (job step `_camera_segment_step`, before corner step)

Corners: for each segment, `corner_per_match.corner_step(frame_range=segment,
detect_motion off)` -> kept / adopted / dropped per segment (existing gates:
check_epoch, same-view fallback, re-solve, fresh full solve, keypoint fallback,
plausibility). A pre-move segment normally passes `check_epoch` immediately.
Dropped segment = that slice only; the rest of the camera survives.

Main: the start-of-job check already validates the first segment. Each later
segment runs the tag check against the active calibration, then
`auto_calibrate.resolve_moved_camera` on the segment window when it fails.
A main segment that cannot be solved is dropped (main is inactive there; corners
still feed and the tracker coasts).

Persistence: the LAST segment's adopted calibration is saved as the usual
per-match version anchored at this match (it is the framing the next match
starts with). Earlier segments' adoptions are saved as versions with
`source.method = "auto_segment"` + `source.segment = {match_key, from_frame,
until_frame}` and are **excluded from epoch selection** (they describe a window
of one match only); the HUD loads them by version id. Per-match log entries gain
`segments: [...]` with each segment's outcome.

### 3. Tracking per slice

* `CameraView` gains `camera` (physical name, default = name) and
  `active_from_frame`. Slice k>=1 is named `f"{camera}~{k}"`; slice 0 keeps the
  plain name, so the one-segment case (99% of matches) is byte-identical.
* `build_view_frame_plan(start_frame=)`; a slice's prompt frame is the kept frame
  nearest the global prompt inside its window (SAM seeds there and propagates
  both ways inside the slice only). The export loop's `is_prompt` is per view.
* Everything that honours `active_until_frame` honours `active_from_frame`:
  `_frame_views`, `AnalysisPrefetcher`, view span/stride averaging, blind-zone
  phases.
* `v.name == "main"` checks that mean "the main camera" use the physical camera;
  frame-specific main consumers (drift monitor, bumper-colour read) use the main
  slice active at that frame; bumper-colour background is built per main slice.

### 4. HUD / replay

* `hud_static.views` lists physical cameras once; corner entries are recorded
  under the physical camera name, so a slice never adds a panel.
* `hud_static.calibration_segments` (main): `[{from_frame, until_frame,
  version_id}]` so the post-render wireframe follows the active framing.
* `hud_static.camera_gaps`: `{camera: [[f0, f1], ...]}`; the renderer stamps a
  small "camera moving" note on that panel during a gap.

## Validation

1. Segmentation offline on real moves (cur qm9/41/78, cascmp, cabl, hop creep) and
   on no-move matches (false-positive rate), with before/after frame strips.
2. Synthetic: warp one corner tile (pan + zoom homography) from time T in
   `2026mantasim_qm8` (exact truth) and `2026cur_qm8` (GT) -> score GT for
   no-move baseline (reuse existing runs) vs move+knob OFF (corner dropped) vs
   move+knob ON.
3. Live: real move matches (cur qm41/qm78) knob ON vs existing baseline runs.
