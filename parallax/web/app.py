"""
Parallax (FRC vision scouting) - YOLO26s Hub-Zone Model
Clean rebuild focused on per-robot scoring attribution
"""

# Set the CUDA caching-allocator config BEFORE torch initializes CUDA (the var is
# read at the first CUDA allocation). expandable_segments lets freed blocks
# coalesce, cutting fragmentation-driven OOMs on the 24GB card. setdefault so an
# explicit shell/.env value still wins.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# AMD (ROCm) only: only the MIOpen conv path reads it. PyTorch hands MIOpen the
# channels-last (NHWC) layout whenever a conv input has channels-last strides,
# which SAM 3's ViT features do after their permute. For bf16/fp16 NHWC on RDNA3
# (e.g. RX 7900 XTX) MIOpen has only its reference "naive_conv" kernels: the SAM 3
# segmentation-head 3x3 conv at 288x288 takes 641 ms vs 3.9 ms with this set, and
# SAM 3 tracking ran 3.70 -> 0.65 s/frame. setdefault so an explicit value wins.
os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "0")
# ultralytics/__init__.py sets OMP_NUM_THREADS=1 when unset, pinning torch's CPU
# ops to one thread for the whole server; seed it (cgroup-aware) first.
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # see below
from web.cpu_budget import seed_omp_env as _seed_omp_env  # noqa: E402
_seed_omp_env()
# Host-RAM ratchet fix: pin glibc's mmap threshold + cap malloc arenas before
# torch / cv2 / any worker thread exists, so the multi-MB per-frame buffers
# every job churns go back to the kernel when freed instead of piling up in
# per-thread arena heaps (10 GiB after one short job; see web/malloc_tune.py).
from web.malloc_tune import configure_malloc as _configure_malloc  # noqa: E402
_MALLOC_TUNING = _configure_malloc()
print(f"  [malloc] glibc tuning: {_MALLOC_TUNING}")
# AMD RDNA3 only (no-op on CUDA builds): route plain SDPA calls to a Triton flash
# kernel, ~3x faster than PyTorch's ROCm kernels at SAM 3's head_dim 256
# (web/rocm_attention.py). ROCM_TRITON_SDPA=0 turns it off.
from web.rocm_attention import install as _install_rocm_sdpa  # noqa: E402
if _install_rocm_sdpa():
    print("  [rocm] Triton SDPA installed for RDNA3")

import asyncio
import base64
import cv2
import datetime
import hashlib
import io
import json
import math
import numpy as np
import os
import pytesseract
import re
import shutil
from PIL import Image
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yt_dlp
from fastapi import (FastAPI, File, Form, HTTPException, Request, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import supervision as sv

# This file is launched as `python web/app.py`, which puts web/ (not the project
# root) on sys.path — so the `web` package below would not resolve. Put the
# project root on the path so `web.embedder`/`web.reid` import the same way they
# do under pytest (which runs from the root). Harmless when already present.
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from web.embedder import (
    ACTIVE_MODEL as EMBED_ACTIVE_MODEL, DINOV3_THRESHOLDS, RobotEmbedder, _apply_mask,
    cosine_similarity, embedder_model_name, make_robot_embedder, resolve_embedder_backend,
    thresholds_for,
)
from web.job_config import (
    FRAME_KNOB_REF_FPS, JobConfig, scale_accel_noise, scale_alpha, scale_decay,
    scale_frames, scale_step)
from web.env_compat import sam3_env
from web.ytdlp_cookies import with_cookies as with_ytdlp_cookies
from web import clef_reader
from web import jev_reader
from web import job_config as job_config_registry
from web.legibility import legibility_score
from web.score_ocr_filter import ScoreOcrFilter
from web.bumper_register import deinterlace_crop
from web import reid
from web.diagnostic import DiagnosticRecorder, NullRecorder
from web.field import store as field_store
from web.field.mask_tracker import TrackStopped
from web.field.match_order import select_epoch, select_start_epoch
from web.field.field_model import FieldModel
from web.field import season as field_season_mod
from web.field.calibration import (CameraCalibration, Calibrator, CalibrationError,
                                   holdout_field_error, tag_alignment_error, MIN_POSE_TAGS,
                                   push_from_camera)
from web.field.pose_autofix import resolve_pose_from_video, PoseFixConfig
from web.field import auto_calibrate
from web.field.apriltag_detect import detect_tags
from web.field.drift_monitor import DriftMonitor
from web.field.composite_layout import load_layout
from web.field.tracker import FieldTracker, FieldDetection
from web.field.occlusion import (
    _merge_occlusion,
    hub_prisms,
    occluded_by_hub,
    resolve_occlusion,
)
from web.field.occlusion_portal import predict_exit, path_crosses_footprint
from web.field.blind_zone import compute_blind_zone
from web.field.overlay_geometry import (
    bump_wireframe_edges,
    hub_wireframe_edges,
    structure_footprints,
    tower_wireframe_edges,
    trench_wireframe_edges,
)
from web.field.detect_bridge import (
    to_field_detections,
    field_adjacent_persons,
    box_exceeds_frac,
    corner_detection_weight,
    filter_field_robot_boxes,
)
from web.field.detect_schema import (
    DetectionSchema,
    anchor_bumpers_to_whole_robots,
    bumper_admissible,
    coalesce_spanning_bumpers,
    expand_bumper_to_robot,
    blob_window_open,
    box_ios,
    dedupe_against,
    dedupe_seed_robots,
    diff_box_energy,
    is_fuel_ball_robot_fp,
    merge_robot_detections,
    motion_blob_boxes,
    motion_diff,
    partition_low_conf_movers,
    plausible_bumper_box,
    reject_ball_pile_candidates,
    reject_person_candidates,
    select_gap_fills,
)
from web.field.selective_prop import SelectiveConfig
from web.field.parallel_views import call_on_cuda_stream, serialized
from web.analysis_prefetch import MISS as _PREFETCH_MISS
from web.field.hard_negatives import HardNegativeLogger
from web.field.detection_archive import DetectionArchive
from web.field.hardneg_miner import mine_hard_negatives
from web.field.number_lock import ConsecutiveValueTracker
from web.field.radar import Radar, RadarTrack
from web.field import field2d as field2d_mod
from web.field.manta import overlay_paths_for_job
from web.field.appearance_gallery import AppearanceGallery, classify_match
from web.field.camera_view import load_views
from web.field.view_names import camera_of as _cam_of, is_main_camera as _is_main_cam
from web.field.view_stride import build_view_frame_plan, scale_frame_knob
from web.field.fusion import fuse_detections, merge_same_id_observations
from web.field.fused_track_id import FusedTrackRegistry
from web.field.crop_buffer import CropBuffer
from web.hud_util import select_coasting_ghosts, draw_dashed_box
from web import hud_draw
from web import hud_render
from web.field.bumper import bumper_band_box, bumper_crop
from web.field.zones import (
    inflate_zones,
    load_zones,
    point_in_zones,
    prism_bounding_zones,
    ray_enters_zones,
    save_zones,
    start_zones,
)
from web.replay_recorder import ReplayRecorder
from web.scouting.api import router as scouting_router
from web import database
from web.field.identity import (
    DISRUPTING_BINDING_EVENTS,
    appearance_ema_similarity,
    IdentityObservation,
    IdentityRegistry,
    RobotIdentity,
    live_robot_tracks,
)
from web.field.identity_confidence import (
    IMMEDIATE_AMBIGUOUS,
    IMMEDIATE_APPEARANCE_DIVERGENT,
    IMMEDIATE_CONTRADICTION,
    IMMEDIATE_LOW_MARGIN,
    IMMEDIATE_RE_ATTACHMENT,
    IMMEDIATE_ROSTER_CLEAR,
    IMMEDIATE_ROSTER_CONFLICT,
    TRIGGER_EARLY_OCR,
    TRIGGER_UNSPECIFIED,
    ConfidenceConfig,
    best_owned_team,
    blend_read_confidence,
    census_read_decision,
    decide_vlm_read,
    read_backoff_sec,
    read_trigger,
    slot_evidence_margin,
    dedupe_batch_team_reads,
    digit_token_conf,
    normalize_surface,
    occlusion_blocks_read,
    prob_vote_multiplier,
    is_tentative_read,
    read_can_lock,
    read_clock_sec,
    read_vote_base,
    surface_vote_multiplier,
    tentative_claim_winners,
    vote_ray_cross_m,
)
from web.field.identity_ambiguity import CoOcclusionTracker
from web.field.identity_diagnostics import IdentityDiagnosticRecorder, DiagnosticEvents, DiagnosticReasons
from web.field.track_evidence import MatchEvidence
from web.field.field_qc import track_is_static, parse_object_class

# yt-dlp needs a JavaScript runtime (deno) to unlock YouTube's high-res (720p/1080p)
# formats — without it YouTube only serves a 360p progressive stream. The deno
# installer drops the binary in ~/.deno/bin, which usually isn't on the PATH of the
# shell that launches this app, so put it there ourselves if present.
_deno_bin = os.path.expanduser("~/.deno/bin")
if os.path.isdir(_deno_bin) and _deno_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _deno_bin + os.pathsep + os.environ.get("PATH", "")


def jsonify(obj):
    """Recursively convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, dict):
        return {k: jsonify(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):  # any other numpy scalar -> native Python
        return obj.item()
    return obj


def _replay_confs(t) -> dict:
    """Per-point model confidence for a replay ``frames[].robots[]`` record
    (payload only): ``tracker_prob`` (SAM3 per-object tracker score) and
    ``det_conf`` (robot detector box confidence) of the measurement behind a
    VISIBLE track, rounded to 4 dp; both None for a coasting track (no
    measurement this frame) or when unknown."""
    visible = getattr(t, "state", None) == "visible"

    def _r(v):
        if not visible or v is None:
            return None
        v = float(v)
        return round(v, 4) if math.isfinite(v) else None
    return {"tracker_prob": _r(getattr(t, "tracker_prob", None)),
            "det_conf": _r(getattr(t, "det_conf", None))}


_POINT_PAYLOAD_KEYS = ("state", "tracker_prob", "det_conf")


def _carry_point_payload(rebuilt: list, orig_frames: list) -> list:
    """Copy the live per-point payload (``state``, ``tracker_prob``,
    ``det_conf``) from the recorded replay robot rows onto the finalize
    re-resolve's rebuilt rows, matched by (frame_num, slot). The rebuild
    (reresolve_frames_by_slot) emits fresh rows from the identity log, which
    has none of these keys, so without this every replay lost them. Rows with
    no recorded counterpart are left as rebuilt. In place; returns
    ``rebuilt``."""
    by_frame = {f.get("frame_num"): {r.get("slot"): r for r in f.get("robots") or []}
                for f in orig_frames}
    for f in rebuilt:
        recorded = by_frame.get(f.get("frame_num")) or {}
        for r in f.get("robots") or []:
            src = recorded.get(r.get("slot"))
            if src is None:
                continue
            for k in _POINT_PAYLOAD_KEYS:
                if k in src and k not in r:
                    r[k] = src[k]
    return rebuilt


def _box_iou(box_a, box_b):
    """Intersection over Union (IoU) of two bounding boxes (x1, y1, x2, y2)."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union == 0.0:
        return 0.0
    return inter / union


def _on_field(xy, dims, margin=1.0):
    """Check if field coordinate (x, y) is on the field bounds plus some margin."""
    L, W = dims
    return -margin <= xy[0] <= L + margin and -margin <= xy[1] <= W + margin


def _restore_mask_to_view(
    mask2d: Optional[np.ndarray],
    view_shape,
    top_offset_px: int = 0,
) -> Optional[np.ndarray]:
    """Map a tracker mask from its top-cropped frame back into full-view pixels.

    Returns None when ``mask2d`` is None (selective mode's TBD-only tracker_raw
    entries carry no mask) so callers can distinguish "no mask" from "an
    empty mask" instead of silently getting an all-False array.
    """
    if mask2d is None:
        return None
    full_h, full_w = int(view_shape[0]), int(view_shape[1])
    top_offset_px = max(0, min(int(top_offset_px), full_h))
    tracked_h = full_h - top_offset_px
    restored = np.zeros((full_h, full_w), dtype=bool)
    if tracked_h <= 0 or np.asarray(mask2d).size == 0:
        return restored
    resized = cv2.resize(
        np.asarray(mask2d, dtype=np.uint8),
        (full_w, tracked_h),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    restored[top_offset_px:, :] = resized
    return restored


def ground_uv(box, mask: Optional[np.ndarray], use_footprint: bool):
    """Pick the ground-contact ``(u, v)`` image point for a box/mask pair.

    Returns the box bottom-center when ``mask`` is None, ``use_footprint`` is
    False, or the mask is empty (no footprint to find). Returns the mask's
    carpet-contact footprint (:func:`web.field.mask_tracker.mask_bottom_center`)
    only when a mask exists AND ``use_footprint`` is True.

    ``box`` and ``mask`` must share the same coordinate space -- the caller is
    responsible for scaling the returned point into whatever space it needs
    (e.g. from the tracker's 0.5x top-cropped export space to full-frame pixels).
    """
    x1, _y1, x2, y2 = box
    if mask is not None and use_footprint:
        from web.field.mask_tracker import mask_bottom_center
        mp = mask_bottom_center(mask)
        if mp is not None:
            return mp
    # Box bottom-center in export space; the caller scales it into full-frame
    # pixels (avg-then-divide). Byte-identical to the pre-refactor scale-then-
    # average uv at a power-of-two sam3_export_scale (default 0.5); at a
    # non-power-of-two scale the two orders differ by <=1 ULP, negligible into
    # the homography.
    return ((x1 + x2) / 2.0, float(y2))



# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
# Prefer unified high-res det_v5 Option C hybrid (fallback to det_v4 -> legacy):
#   - main view:   det_v5_yolo26l_1280 (5-class unified @ 960px)
#   - corner view: det_v5_rtdetrl_1024 (5-class unified @ 1024px)
# Fallback to det_v4, then the legacy 2-model cascade (hub_zone_yolo26s_2026cur_v2 +
# frc_bumpers_equipment_hardneg @ 640px). Override per-process via
# FRC_HUB_MODEL / FRC_BUMPER_MODEL / FRC_CORNER_MODEL (set FRC_CORNER_MODEL=off
# to disable the dedicated corner model).
_DET_V5_MAIN_MODEL = PROJECT_ROOT / "runs/train/det_v5_yolo26l_1280/weights/best.pt"
_DET_V5_CORNER_MODEL = PROJECT_ROOT / "runs/train/det_v5_rtdetrl_1024/weights/best.pt"
_DET_V4_MAIN_MODEL = PROJECT_ROOT / "runs/train/det_v4_yolo26l_synth/weights/best.pt"
_DET_V4_CORNER_MODEL = PROJECT_ROOT / "runs/train/det_v4_rtdetrl_1024/weights/best.pt"
_PREFERRED_MAIN_MODEL = (
    _DET_V5_MAIN_MODEL if _DET_V5_MAIN_MODEL.exists() else _DET_V4_MAIN_MODEL
)
_PREFERRED_CORNER_MODEL = (
    _DET_V5_CORNER_MODEL if _DET_V5_CORNER_MODEL.exists() else _DET_V4_CORNER_MODEL
)
_HUB_MODEL_HARDNEG = PROJECT_ROOT / "runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt"
_HUB_MODEL_BASE = PROJECT_ROOT / "runs/train/hub_zone_yolo26s/weights/best.pt"
BUMPER_MODEL_HARDNEG_PATH = (
    PROJECT_ROOT / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt"
)
BUMPER_MODEL_BASE_PATH = PROJECT_ROOT / "runs/train/frc_bumpers/weights/best.pt"


def _resolve_bumper_model_path(
    override: Optional[str] = None,
    hardneg_path: Path = BUMPER_MODEL_HARDNEG_PATH,
    base_path: Path = BUMPER_MODEL_BASE_PATH,
) -> Path:
    """Prefer the latest hard-negative retrain, with a base-model fallback."""
    if override:
        return Path(override).expanduser()
    if hardneg_path.exists():
        return hardneg_path
    return base_path


def _infer_det_imgsz(
    model_path: Optional[Path],
    env_var: Optional[str] = None,
) -> Optional[int]:
    """Infer optimal inference resolution for a detector checkpoint.

    Returns ``None`` for legacy 640px checkpoints so Ultralytics uses its
    default (and mock stubs without an ``imgsz`` kwarg stay compatible).
    """
    if env_var:
        raw = os.environ.get(env_var)
        if raw is not None and raw.strip() != "":
            val = int(raw.strip())
            return val if val > 0 else None
    if model_path is None:
        return None
    s = str(model_path).lower()
    if "rtdetr" in s:
        return 1024
    if "det_v5" in s or "det_v4" in s:
        return 960
    return None


def _predict_det(model, frame, *, conf: float, imgsz: Optional[int] = None):
    """Run an Ultralytics YOLO/RT-DETR model, passing ``imgsz`` only when set."""
    if imgsz is not None:
        return model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    return model(frame, conf=conf, verbose=False)[0]


_UNIFIED_DEFAULT = (
    not os.environ.get("FRC_HUB_MODEL")
    and not os.environ.get("FRC_BUMPER_MODEL")
    and _PREFERRED_MAIN_MODEL.exists()
)
MODEL_PATH = (
    Path(os.environ["FRC_HUB_MODEL"]).expanduser() if os.environ.get("FRC_HUB_MODEL")
    else _PREFERRED_MAIN_MODEL if _PREFERRED_MAIN_MODEL.exists()
    else _HUB_MODEL_HARDNEG if _HUB_MODEL_HARDNEG.exists()
    else _HUB_MODEL_BASE
)
BUMPER_MODEL_PATH = (
    _PREFERRED_MAIN_MODEL if _UNIFIED_DEFAULT
    else _resolve_bumper_model_path(os.environ.get("FRC_BUMPER_MODEL"))
)
_CORNER_MODEL_OVERRIDE = os.environ.get("FRC_CORNER_MODEL")
CORNER_MODEL_PATH: Optional[Path] = (
    None
    if (
        _CORNER_MODEL_OVERRIDE is not None
        and _CORNER_MODEL_OVERRIDE.strip().lower() in ("", "none", "off", "0")
    )
    else Path(_CORNER_MODEL_OVERRIDE).expanduser()
    if _CORNER_MODEL_OVERRIDE
    else _PREFERRED_CORNER_MODEL
    if (_UNIFIED_DEFAULT and _PREFERRED_CORNER_MODEL.exists())
    else None
)
ROBOT_BOX_FROM_BUMPER_FACTOR = float(
    os.environ.get("ROBOT_BOX_FROM_BUMPER_FACTOR", "3.0")
)
STATIC_DIR = Path(__file__).parent / "static"
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
# Frames where the detector fired on likely non-robots (gated by HARD_NEG_LOG=1),
# accumulated per event/run for hard-negative retraining.
HARD_NEG_DIR = Path(__file__).resolve().parents[1] / "data" / "hard_negatives"
REPLAYS_DIR = Path(__file__).parent / "replays"
REPLAYS_DIR.mkdir(exist_ok=True)
LOGS_DIR = Path(__file__).parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)
SCORE_REGIONS_FILE = PROJECT_ROOT / "score_regions.json"
CALIB_TEST_VIDEO = Path(__file__).resolve().parents[1] / "data/test_footage/qual1_first_champs_2026.mp4"
# Per-camera crop regions now come from data/field/composite_layout.json (load_layout).

# --- Per-match logging -------------------------------------------------------
# Mirror everything this module print()s into any open match-log file(s) so a
# full, timestamped record of the pipeline's actions and errors is saved for
# later review. Terminal output is unchanged; files only receive copies while a
# job's log is open. (Designed for one match at a time — concurrent jobs would
# interleave into each other's logs.)
_real_print = print            # capture the builtin before shadowing it below
_active_job_logs = []          # open log file objects to mirror prints into


def _logging_print(*args, **kwargs):
    _real_print(*args, **kwargs)
    if not _active_job_logs:
        return
    sep, end = kwargs.get("sep", " "), kwargs.get("end", "\n")
    stamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{stamp}] " + sep.join(str(a) for a in args) + end
    for f in list(_active_job_logs):
        try:
            f.write(line)
            f.flush()
        except Exception:
            pass


print = _logging_print  # all bare print() in this module now mirrors to job logs
# -----------------------------------------------------------------------------


def _is_gpu_oom(text) -> bool:
    """True for a CUDA out-of-memory error or its text (torch's
    OutOfMemoryError message, or a stage's 'error: OutOfMemoryError: ...')."""
    s = text if isinstance(text, str) else f"{type(text).__name__}: {text}"
    return "OutOfMemoryError" in s or "out of memory" in s.lower()


def _clip_reason(text: str, limit: int = 240) -> str:
    """A failure reason short enough for a warning banner (torch's OOM text
    runs to several hundred characters)."""
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


OVERHEAD_CROP_RATIO = 0.67
FRAME_SKIP = 2
LOST_TRACK_BUFFER = 150
MAX_ROBOTS_PER_ALLIANCE = 3
MAX_ROBOTS_TOTAL = 6  # Absolute max: 3 blue + 3 red on the field

# OCR regions defined at 1920x1080 reference resolution (x, y, w, h)
# Scaled proportionally to actual video resolution at runtime
# These are the default regions; can be overridden per event via API
OCR_REGIONS_1080P = {
    "blue_center": (775, 63, 120, 66),
    "red_center": (1015, 59, 124, 68),
    "match_clock": (905, 68, 118, 56),
}

# Custom OCR regions per event (set via API)
custom_ocr_regions: Optional[Dict] = None

# Hub positions per event (set during setup, static for entire event)
# Format: {"blue": [x, y], "red": [x, y]} in overhead crop coordinates at reference resolution
event_hub_positions: Optional[Dict] = None

def scale_ocr_regions(video_width: int, overhead_height: int) -> dict:
    """Scale OCR regions from reference overhead crop resolution to actual overhead crop.
    
    OCR regions are drawn on the overhead crop (top 67% of frame) in the setup UI.
    They must be applied to the overhead crop frame, NOT the full frame.
    Reference: 1920x723 (67% of 1920x1080).
    """
    regions = {**OCR_REGIONS_1080P, **(custom_ocr_regions or {})}
    sx = video_width / 1920.0
    sy = overhead_height / 723.0  # Scale to actual overhead crop height
    scaled = {}
    for key, (x, y, w, h) in regions.items():
        scaled[key] = (int(x * sx), int(y * sy), int(w * sx), int(h * sy))
    return scaled
OCR_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789"
MATCH_CLOCK_OCR_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789:"
MATCH_CLOCK_SAMPLE_SECONDS = 0.5
# With fps known, the countdown walk keeps going through consecutive bad
# reads (unreadable, or out of sequence) as long as the last good read is at
# most this many seconds back. One bad read in a row was the old limit:
# 2026cc's Chezy Champs HUD lost "1:11" twice and read "1:09" as 109 twice,
# so teleop was never found and the whole video was processed.
MATCH_CLOCK_BAD_GAP_SECONDS = float(os.environ.get("MATCH_CLOCK_BAD_GAP_SECONDS", "2.0") or "2.0")
MATCH_CLOCK_LEAD_SECONDS = 0.5
# The auto `start_frame` is the last 0.5 s sample still showing 0:20, but the
# broadcast clock holds 0:20 for 1.0-1.8 s after the real start, so a 0.5 s
# lead lost the true starting positions and first motion. The auto period is
# padded with this lead instead (job knob auto_start_lead_seconds; teleop
# keeps MATCH_CLOCK_LEAD_SECONDS), never earlier than the clock run's first
# sample.
MATCH_CLOCK_AUTO_LEAD_SECONDS = 2.5
# Measured median lag of the auto clock's first tick behind the real start
# (25 matches, 0.65-1.72 s): the true-start estimate when the scoreboard's
# start indicator is not available (2025 and earlier broadcasts).
MATCH_CLOCK_AUTO_START_OFFSET_SECONDS = 1.0
# 2026 FIRST audience display: two yellow arrows light on the scoreboard the
# instant auto starts (robot motion follows by 0.15-1.07 s and never precedes
# it). Boxes (x0, y0, x1, y1) on the FULL 1920x1080 frame, mirror-symmetric
# about x = 960; scaled by W/1920, H/1080. A box reads ~0.32 yellow once lit,
# 0.0 before; 2025 broadcasts have no arrows (stays ~0 -> clock fallback).
AUTO_START_INDICATOR_BOXES_1080P = ((290, 45, 350, 95), (1570, 45, 1630, 95))
AUTO_START_INDICATOR_THRESHOLD = 0.15
AUTO_START_INDICATOR_MIN_RUN = 3
MATCH_CLOCK_TAIL_SECONDS = 3.0
# Clock scan decode: grab() every frame and retrieve() only the sampled ones
# instead of seeking per sample (each CAP_PROP_POS_FRAMES seek re-decodes from
# the previous keyframe, ~5x the cost). Exact frames by construction; the seek
# path stays as the kill-switch for A/B.
CLOCK_SCAN_SEQUENTIAL = os.environ.get("CLOCK_SCAN_SEQUENTIAL", "1") not in ("0", "false", "False")
# pytesseract spawns a subprocess per read, so a thread pool parallelises the
# clock OCR almost linearly. Applies to the sequential path only.
CLOCK_SCAN_OCR_WORKERS = max(1, int(
    os.environ.get("CLOCK_SCAN_OCR_WORKERS", "") or min(8, os.cpu_count() or 1)
))
TITLE_SCREEN_FRAMES = 180
EARLY_OCR_FRAME = 200
OCR_FRAME_INTERVAL = 5  # OCR every 5th processed frame
BUMPER_OCR_FRAME_INTERVAL = 15  # Run bumper OCR every 15th processed frame (slower, GPU-heavy)
OCR_TEAM_CONFIRM_VOTES = 3  # Votes needed to lock in a team number from continuous OCR
APPEARANCE_CONFIRM_VOTES = 8  # Votes needed to confirm via appearance (higher bar — histograms are noisier)

# Embedding re-ID (DINOv2)
EMBED_MODEL_NAME = "facebook/dinov2-small"
APP_FLOOR = 0.55          # min cosine to merge a new detection into a track
POS_GATE_PX = 200.0       # max pixel distance to consider a merge
W_POS, W_APP = 0.4, 0.6   # continuity score weights
ASSIGN_MAX_COST = 0.45    # max Hungarian cost (≈ min cosine 0.55) to accept a label
IDENTITY_INTERVAL = 15    # run joint identity assignment every Nth processed frame
EMBED_EMA_ALPHA = 0.3     # weight of the new embedding in the running EMA

LEGIBILITY_FLOOR = 0.005       # crops below this are not worth a Qwen call
VLM_TOP_K = 6                  # max crops to send to Qwen per pass (whole field)
# One padded generate over all due crops instead of one generate per crop
# (2-4x read throughput; same model, same prompts). Kill-switch for A/B.
VLM_BATCH_READS = os.environ.get("VLM_BATCH_READS", "1") not in ("0", "false", "False")
# Fold the model's own per-digit token probability into read confidence
# (sqrt-damped in blend_read_confidence): a wavering read loses its
# full-weight vote instead of riding the 0.95 exact-roster-match ladder.
VLM_LOGPROB_CONFIDENCE = os.environ.get("VLM_LOGPROB_CONFIDENCE", "1") not in ("0", "false", "False")
# Server-side structured output for vLLM reads: constrain generation to the
# reply schema (OpenAI response_format json_schema) so a read can never be
# lost to malformed JSON. Automatic single retry without the schema on an
# HTTP 400 (older vLLM builds). Kill-switch for A/B.
VLM_GUIDED_JSON = os.environ.get("VLM_GUIDED_JSON", "1") not in ("0", "false", "False")
# Live-view frame streaming: display sends are rate-capped and pushed through
# a latest-only queue so a slow websocket client never back-pressures the
# inference loop. The replay recorder keeps its own full-rate copy.
FRAME_STREAM_INTERVAL_SEC = float(os.environ.get("FRAME_STREAM_INTERVAL_SEC", "0.1"))
FRAME_STREAM_JPEG_QUALITY = int(os.environ.get("FRAME_STREAM_JPEG_QUALITY", "70"))
# Upper bound on any single websocket send. uvicorn's ws send can await
# indefinitely on a stalled transport — even across a client disconnect —
# which left a finished job wedged in its completion drain for 60+ minutes
# (status already "completed", `complete` never sent, replay never saved).
# On timeout the socket is treated as failed, same as a transport error.
WS_SEND_TIMEOUT = float(os.environ.get("WS_SEND_TIMEOUT", "30"))
# Scheduling slack over WS_SEND_TIMEOUT when the completion drain waits for a
# sender task: at most ONE in-flight send resolves at the timeout (it detaches
# the socket, so every queued payload behind it short-circuits on None).
WS_STOP_GRACE = float(os.environ.get("WS_STOP_GRACE", "5"))
# Never schedule a read for a slot whose bumper is occluded in EVERY camera.
VLM_OCCLUSION_GATE = os.environ.get("VLM_OCCLUSION_GATE", "1") not in ("0", "false", "False")
# Bumper-read cadence on ONE real-time clock. ON: the scheduler runs on the
# source-video seconds of the frame being processed and read stamps use the
# crop frame, so unconfirmed retries / backoff / audits elapse in real match
# seconds; and a completed read attempt without a usable team consumes its
# immediate-read request (fall back to backoff cadence until a NEW trigger).
# OFF (legacy, for A/B): processed_frame_num/fps scheduler (frame_skip x slow)
# vs real-time stamps -> only immediate reads ever fire, and an illegible
# robot stays "immediate" on every processed frame. Also moves the loop's
# other current_match_time consumers (calibration drift monitor, equipment
# adjudication cooldown/static window) onto real seconds.
VLM_READ_CLOCK_FIX = os.environ.get("VLM_READ_CLOCK_FIX", "1") not in ("0", "false", "False")
AUDIT_FLOOR_SECONDS = 30.0     # min match seconds between audits for a confirmed identity
VLM_UNCONFIRMED_FAST_INTERVAL_SEC = 0.75
VLM_UNCONFIRMED_MED_INTERVAL_SEC = 1.25
VLM_UNCONFIRMED_SLOW_INTERVAL_SEC = 2.0
VLM_CONFIRMED_AUDIT_INTERVAL_SEC = 8.0
OVERTURN_VOTE_MARGIN = 3.0     # competitor team's votes must exceed current by this to overturn
VLM_DIRECT_CONTRADICTION_CONF = 0.9  # exact/high-confidence read that unlocks a wrong confirmed label
CORNER_VOTE_WEIGHT = 2.5       # corner-camera reads out-weigh a same-modality main read
CORNER_READ_INTERVAL = 15      # process-frames between corner-camera bumper read passes


def parse_match_clock_text(text: str) -> Optional[int]:
    """Parse a broadcast match clock into seconds, rejecting implausible values."""
    cleaned = re.sub(r"\s+", "", text or "")
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    if match:
        minutes, seconds = map(int, match.groups())
        if seconds >= 60:
            return None
        total = minutes * 60 + seconds
    elif re.fullmatch(r"\d{1,3}", cleaned):
        total = int(cleaned)
    else:
        return None
    return total if 0 <= total <= 180 else None


def _find_clock_period(
    samples: List[Tuple[int, Optional[int]]],
    target_start: int,
    after_frame: int = -1,
    fps: Optional[float] = None,
) -> Optional[dict]:
    """Find one decreasing countdown, tolerating a single bad OCR sample.

    With ``fps``, a read that falls faster than real time (more than the
    seconds elapsed since the last good read, plus slack) is a bad sample
    too: a single digit misread low mid-teleop (69->60) otherwise became the
    running minimum, every true read after it looked like a high outlier, and
    the match fell back to full-video processing. With ``fps`` the walk also
    survives a RUN of bad samples spanning up to MATCH_CLOCK_BAD_GAP_SECONDS
    since the last good read. None = legacy behaviour (one bad sample)."""
    candidates = [
        i for i, (frame, value) in enumerate(samples)
        if frame > after_frame
        and value is not None
        and target_start - 10 <= value <= target_start + 5
    ]
    for start_idx in candidates:
        start_frame, start_value = samples[start_idx]
        # Walk back over readable samples (one unreadable sample tolerated,
        # as in the countdown walk below) to where the clock appeared.
        first_idx = start_idx
        j = start_idx - 1
        while j >= 0 and samples[j][0] > after_frame:
            if samples[j][1] is not None:
                first_idx = j
            elif j - 1 < 0 or samples[j - 1][1] is None:
                break
            j -= 1
        clock_first_frame = samples[first_idx][0]
        last_value = start_value
        previous_frame = start_frame
        running_start_frame = start_frame
        running_start_value = start_value
        end_frame = start_frame
        decreases = 0
        bad_samples = 0
        reached_near_zero = False

        def result():
            return {
                "start_frame": running_start_frame,
                "end_frame": end_frame,
                "start_seconds": running_start_value,
                "end_seconds": last_value,
                # First sample of the contiguous READABLE clock run that
                # leads into this period (any value: 2026 holds 0:20 before
                # the start, 2025 shows 0:00): the earliest frame a lead may
                # reach and still be on the live broadcast clock rather
                # than pre-match footage without a clock.
                "clock_first_frame": clock_first_frame,
            }

        for frame, value in samples[start_idx + 1:]:
            if (
                value is None
                or value > last_value + 2
                or (
                    fps is not None and fps > 0
                    and value < last_value - ((frame - previous_frame) / fps + 2)
                )
            ):
                bad_samples += 1
                # The gap budget only applies once the clock is ticking: in
                # the pre-start hold two bad reads still split the run (it
                # bounds clock_first_frame, the auto lead's floor).
                give_up = bad_samples > 1 and (
                    fps is None or fps <= 0 or decreases == 0
                    or frame - previous_frame > MATCH_CLOCK_BAD_GAP_SECONDS * fps
                )
                if give_up:
                    if reached_near_zero:
                        return result()
                    break
                continue
            bad_samples = 0
            if value < last_value:
                if decreases == 0:
                    running_start_frame = previous_frame
                    running_start_value = last_value
                decreases += last_value - value
            last_value = min(last_value, value)
            end_frame = frame
            previous_frame = frame
            if value <= 2:
                if decreases >= max(8, int(target_start * 0.6)):
                    reached_near_zero = True
                    if value == 0:
                        return result()
                else:
                    break
        if reached_near_zero:
            return result()
    return None


def _merge_frame_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[List[int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _pad_clock_period(
    label: str,
    period: dict,
    fps: float,
    total_frames: int,
    lead_frames: int,
    tail_frames: int,
    floor_frame: Optional[int] = None,
) -> dict:
    """Label a raw clock period and add its padded processing window.

    Extends the end by any residual clock seconds (the countdown is sampled
    sparsely, so the true end is `end_frame` + `end_seconds`), then pads
    `lead_frames` before the countdown start and `tail_frames` after. With
    ``floor_frame`` the padded start never goes earlier than it.
    """
    item = dict(period, label=label)
    if item["end_seconds"] > 0:
        item["end_frame"] = min(
            total_frames - 1,
            item["end_frame"] + int(round(item["end_seconds"] * fps)),
        )
        item["end_seconds"] = 0
    item["processing_start_frame"] = max(0, period["start_frame"] - lead_frames)
    if floor_frame is not None:
        item["processing_start_frame"] = max(item["processing_start_frame"], floor_frame)
    item["processing_end_frame"] = min(
        total_frames - 1, item["end_frame"] + tail_frames
    )
    return item


def _retile_segment_indices(segs, moves) -> frozenset:
    """camera_segments: indices of steady segments that START right after a move
    every camera made at once (``all_cams``) or with other cameras (``coincident``)
    — a broadcast re-tile / cut (2026cascmp end-of-match layout switch, cabl
    sponsor-tile swaps), not a re-aim. Such a segment shows a different feed:
    it is checked against the existing calibration only, never re-solved or saved
    (an adoption there would become the next match's epoch)."""
    out = set()
    for m in moves or ():
        if not (m.get("all_cams") or m.get("coincident")):
            continue
        g = m.get("gap") or (m.get("f_move_start"), m.get("f_move_end"))
        try:
            g0 = int(g[0])
        except (TypeError, ValueError, IndexError):
            continue
        k = next((i for i, s in enumerate(segs) if int(s[0]) >= g0), None)
        if k is not None and k > 0:
            out.add(k)
    return frozenset(out)


def _bridge_segment_windows(segs, gaps, moves, max_px: float):
    """camera_segments: active windows for the steady segments, with SMALL moves
    bridged. A gap whose every move settled, measured a shift <= ``max_px`` (crop
    px) and is not a broadcast re-tile (all_cams / coincident) is split at its
    midpoint between the two neighbouring slices instead of being cut: a slow
    16 px creep of 2026cur qm41 main cut main for 7.4 s of auto (visible robots
    4.84 -> 3.53 per frame), while either calibration is only a few px off there.
    A quick knock (large shift, blurred frames) is still cut. Calibration keeps
    using the steady segments; only the slices' active windows change.

    Returns (windows, remaining_gaps): windows[k] = [from, until] inclusive."""
    wins = [[int(a), int(b)] for a, b in segs]
    if max_px is None or max_px <= 0 or len(segs) < 2:
        return [tuple(w) for w in wins], [tuple(g) for g in gaps]
    bridged = set()
    for i in range(len(segs) - 1):
        lo, hi = int(segs[i][1]), int(segs[i + 1][0])
        inside = []
        for m in moves or ():
            g = m.get("gap") or (m.get("f_move_start"), m.get("f_move_end"))
            try:
                g0, g1 = int(g[0]), int(g[1])
            except (TypeError, ValueError, IndexError):
                continue
            if g0 > lo and g1 < hi:
                inside.append(m)
        if not inside:
            continue
        if all(m.get("shift_px") is not None and float(m["shift_px"]) <= max_px
               and m.get("settled", True) and not m.get("all_cams")
               and not m.get("coincident") for m in inside):
            mid = (lo + hi) // 2
            wins[i][1] = mid
            wins[i + 1][0] = mid + 1
            bridged.add((lo, hi))
    rest = [tuple(g) for g in gaps
            if not any(lo < int(g[0]) and int(g[1]) < hi for lo, hi in bridged)]
    return [tuple(w) for w in wins], rest


def _returned_segment_indices(segs, moves) -> frozenset:
    """camera_segments: indices of steady segments that start right after a move
    the detector saw come back to the previous framing (``returned``: a bump and
    settle back, or a transient occluder). The previous segment's calibration is
    expected to hold there."""
    out = set()
    for m in moves or ():
        if not m.get("returned"):
            continue
        g = m.get("gap") or (m.get("f_move_start"), m.get("f_move_end"))
        try:
            g0 = int(g[0])
        except (TypeError, ValueError, IndexError):
            continue
        k = next((i for i, s in enumerate(segs) if int(s[0]) >= g0), None)
        if k is not None and k > 0:
            out.add(k)
    return frozenset(out)


def _view_active_until(view) -> Optional[int]:
    """A view's CameraView.active_until_frame (the first frame it no longer feeds
    tracking from), None when it has none (the whole match)."""
    until = getattr(view, "active_until_frame", None)
    return int(until) if isinstance(until, (int, np.integer)) else None


# camera_segments: HUD note on a camera panel / the main view while that camera is
# between steady segments (web/hud_render.py draws the same text).
CAMERA_MOVING_NOTE = "camera moving"


def _view_active_from(view) -> Optional[int]:
    """A view's CameraView.active_from_frame (the first frame it feeds tracking
    from; camera_segments slices), None when it has none (from the start)."""
    frm = getattr(view, "active_from_frame", None)
    return int(frm) if isinstance(frm, (int, np.integer)) else None


def _view_active_at(view, frame_num: int) -> bool:
    """``view`` feeds tracking at ``frame_num`` ([active_from, active_until))."""
    frm, until = _view_active_from(view), _view_active_until(view)
    return (frm is None or frame_num >= frm) and (until is None or frame_num < until)


def compute_active_windows(
    samples: List[Tuple[int, Optional[int]]],
    fps: float,
    total_frames: int,
    lead_seconds: float = MATCH_CLOCK_LEAD_SECONDS,
    tail_seconds: float = MATCH_CLOCK_TAIL_SECONDS,
    auto_only: bool = False,
    auto_s: float = 20,
    teleop_s: float = 140,
    auto_lead_seconds: Optional[float] = None,
) -> Tuple[List[Tuple[int, int]], List[dict], bool, Optional[str]]:
    """Return merged processing ranges, labeled core periods, and fallback state.

    When ``auto_only`` is set, restrict processing to the autonomous window and
    skip the teleop search entirely — auto-only ground-truth runs (vs. Manta)
    don't need teleop, and a clip that ends in auto still locks cleanly.
    ``auto_s`` / ``teleop_s``: the season's countdown starts (2026: 20 / 140;
    2025 and earlier: 15 / 135 — web.field.season).
    ``auto_lead_seconds``: lead before the auto period only (None = the same
    ``lead_seconds`` as teleop). Lead beyond ``lead_seconds`` stops at the
    auto clock run's first sample (``clock_first_frame``).
    """
    full_range = [(0, max(0, total_frames - 1))]
    if not samples or fps <= 0 or total_frames <= 0:
        return full_range, [], True, "missing clock samples or video metadata"

    auto = _find_clock_period(samples, int(round(auto_s)), fps=fps)
    if auto is None:
        return full_range, [], True, "autonomous countdown was not found"

    lead_frames = int(round(lead_seconds * fps))
    tail_frames = int(round(tail_seconds * fps))
    auto_lead_frames = (
        lead_frames if auto_lead_seconds is None
        else int(round(auto_lead_seconds * fps))
    )
    # The clamp only trims the EXTRA auto lead: the legacy lead_seconds pad
    # is never shortened, so auto_lead_seconds == lead_seconds is unchanged.
    auto_floor = min(
        auto.get("clock_first_frame", 0), auto["start_frame"] - lead_frames
    )

    def pad_auto():
        return _pad_clock_period(
            "auto", auto, fps, total_frames, auto_lead_frames, tail_frames,
            floor_frame=auto_floor,
        )

    if auto_only:
        item = pad_auto()
        return (
            [(item["processing_start_frame"], item["processing_end_frame"])],
            [item],
            False,
            None,
        )

    teleop = _find_clock_period(
        samples, int(round(teleop_s)), after_frame=auto["end_frame"], fps=fps
    )
    if teleop is None:
        return full_range, [dict(auto, label="auto")], True, "teleop countdown was not found"

    periods = []
    padded = []
    for label, period in (("auto", auto), ("teleop", teleop)):
        item = (
            pad_auto() if label == "auto"
            else _pad_clock_period(label, period, fps, total_frames, lead_frames, tail_frames)
        )
        periods.append(item)
        padded.append((item["processing_start_frame"], item["processing_end_frame"]))
    return _merge_frame_ranges(padded), periods, False, None


def frame_in_ranges(frame: int, ranges: List[Tuple[int, int]]) -> bool:
    return any(start <= frame <= end for start, end in ranges)


def find_indicator_onset(
    fractions: List[Tuple[int, float, float]],
    threshold: float = AUTO_START_INDICATOR_THRESHOLD,
    min_run: int = AUTO_START_INDICATOR_MIN_RUN,
) -> Optional[int]:
    """First frame where BOTH start indicators light and stay lit.

    ``fractions``: ``[(frame, frac_left, frac_right), ...]`` in frame order.
    Returns the frame starting the first run of ``min_run`` entries with both
    fractions >= ``threshold``. The window must open with at least ``min_run``
    entries where both are off: an indicator already lit at the window start
    gives no onset (the true start may lie before the window), so None.
    """
    def lit(entry):
        return entry[1] >= threshold and entry[2] >= threshold

    def dark(entry):
        return entry[1] < threshold and entry[2] < threshold

    if min_run < 1 or len(fractions) < 2 * min_run:
        return None
    if not all(dark(e) for e in fractions[:min_run]):
        return None
    for i in range(min_run, len(fractions) - min_run + 1):
        if all(lit(e) for e in fractions[i:i + min_run]):
            return int(fractions[i][0])
    return None


def start_indicator_fractions(frame) -> Tuple[float, float]:
    """Yellow-pixel fraction in the (left, right) start-indicator boxes of one
    FULL broadcast frame (boxes scale with the frame size)."""
    h, w = frame.shape[:2]
    sx, sy = w / 1920.0, h / 1080.0
    out = []
    for x0, y0, x1, y1 in AUTO_START_INDICATOR_BOXES_1080P:
        crop = frame[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
        if crop.size == 0:
            out.append(0.0)
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        yellow = (hue > 20) & (hue < 35) & (sat > 150) & (val > 150)
        out.append(float(yellow.mean()))
    return out[0], out[1]


def detect_start_indicator_onset(
    video_path, lo: int, hi: int,
    threshold: float = AUTO_START_INDICATOR_THRESHOLD,
    min_run: int = AUTO_START_INDICATOR_MIN_RUN,
) -> Optional[int]:
    """Decode every frame in [lo, hi] (one seek, sequential reads — the onset
    needs single-frame resolution, which the 0.5 s clock samples lack) and
    return ``find_indicator_onset`` over the indicator fractions."""
    fractions: List[Tuple[int, float, float]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(lo)))
        for frame_idx in range(max(0, int(lo)), int(hi) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            left, right = start_indicator_fractions(frame)
            fractions.append((frame_idx, left, right))
    finally:
        cap.release()
    return find_indicator_onset(fractions, threshold=threshold, min_run=min_run)


def _scan_clock_samples_seek(video_path, total_frames, sample_step,
                             overhead_height, read_fn):
    """Legacy scan: seek to each sampled frame, OCR it inline."""
    samples = []
    scan_cap = cv2.VideoCapture(str(video_path))
    try:
        for frame_idx in range(0, total_frames, sample_step):
            scan_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = scan_cap.read()
            if not ok:
                continue
            overhead = frame[:overhead_height, :]
            samples.append((frame_idx, read_fn(overhead)))
    finally:
        scan_cap.release()
    return samples


def _scan_clock_samples_sequential(video_path, total_frames, sample_step,
                                   overhead_height, read_fn, workers):
    """Decode once front-to-back; OCR sampled strips on a thread pool.

    Every frame is decoded exactly once (a seek re-decodes from the previous
    keyframe per sample); unsampled frames are only grab()bed, skipping
    retrieve()'s colour conversion and copy-out. In-flight OCR is capped at
    2x workers so a slow reader back-pressures the decoder instead of
    buffering the whole video."""
    samples = []
    pending = deque()
    max_in_flight = 2 * workers
    scan_cap = cv2.VideoCapture(str(video_path))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clock-ocr")
    try:
        # total_frames (CAP_PROP_FRAME_COUNT) can overshoot: stop at the
        # first failed grab, which is end of stream.
        for frame_idx in range(total_frames):
            if not scan_cap.grab():
                break
            if frame_idx % sample_step:
                continue
            ok, frame = scan_cap.retrieve()
            if not ok:
                continue
            # Copy: the strip outlives this iteration on a worker thread.
            overhead = frame[:overhead_height, :].copy()
            pending.append((frame_idx, pool.submit(read_fn, overhead)))
            if len(pending) >= max_in_flight:
                idx, fut = pending.popleft()
                samples.append((idx, fut.result()))
        # FIFO drain keeps the output in frame order.
        while pending:
            idx, fut = pending.popleft()
            samples.append((idx, fut.result()))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        scan_cap.release()
    return samples


def read_match_clock_roi(overhead_frame, region) -> Optional[int]:
    """OCR the match clock in ``region`` (x, y, w, h) of an overhead-crop frame.
    Thread-safe: each pytesseract call runs in its own subprocess."""
    if overhead_frame is None or overhead_frame.size == 0 or region is None:
        return None
    x, y, w, h = region
    fh, fw = overhead_frame.shape[:2]
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > fw or y + h > fh:
        return None
    roi = overhead_frame[y:y + h, x:x + w]
    roi = cv2.resize(roi, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresholded = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    text = pytesseract.image_to_string(
        thresholded, config=MATCH_CLOCK_OCR_CONFIG
    ).strip()
    return parse_match_clock_text(text)


def clock_scan_cache_path(video_path, sample_step: int, overhead_height: int) -> Path:
    """Clock-scan cache file for ``video_path``. Keyed on the video CONTENT
    (size + head hash), not the filename: every job re-uploads the same bytes
    under a fresh uuid name. Shared by the job's scan and auto-calibration."""
    video_path = Path(video_path)
    h = hashlib.md5()
    with open(video_path, "rb") as f:
        h.update(f.read(1 << 20))
    h.update(f"{video_path.stat().st_size}:{sample_step}:{overhead_height}".encode())
    return UPLOAD_DIR / f"clockscan_{h.hexdigest()}.json"


def scan_clock_samples(
    video_path,
    total_frames: int,
    sample_step: int,
    overhead_height: int,
    read_fn,
    *,
    workers: Optional[int] = None,
    sequential: Optional[bool] = None,
) -> List[Tuple[int, Optional[int]]]:
    """OCR the match clock at frames ``range(0, total_frames, sample_step)``.

    Returns ``(frame_idx, seconds_or_None)`` in frame order for every sampled
    frame that decoded. ``read_fn`` gets the overhead strip
    (``frame[:overhead_height]``) and must be thread-safe on the sequential
    path. ``workers``/``sequential`` default to the CLOCK_SCAN_* knobs."""
    if sequential is None:
        sequential = CLOCK_SCAN_SEQUENTIAL
    if not sequential:
        return _scan_clock_samples_seek(
            video_path, total_frames, sample_step, overhead_height, read_fn
        )
    return _scan_clock_samples_sequential(
        video_path, total_frames, sample_step, overhead_height, read_fn,
        max(1, int(workers or CLOCK_SCAN_OCR_WORKERS)),
    )

# Appearance gallery (per-event re-ID exemplar memory)
GALLERY_ENABLED = os.environ.get("GALLERY_ENABLED", "1") not in ("0", "false", "False")
GALLERY_CONFIRM_SIM = float(os.environ.get("GALLERY_CONFIRM_SIM", "0.88"))
GALLERY_CONFIRM_GAP = float(os.environ.get("GALLERY_CONFIRM_GAP", "0.06"))
GALLERY_SUPPLEMENT_SIM = float(os.environ.get("GALLERY_SUPPLEMENT_SIM", "0.80"))
GALLERY_MAX_EXEMPLARS = int(os.environ.get("GALLERY_MAX_EXEMPLARS", "12"))
GALLERY_DEDUP_SIM = float(os.environ.get("GALLERY_DEDUP_SIM", "0.92"))
GALLERY_STRONG_VOTE_WEIGHT = float(os.environ.get("GALLERY_STRONG_VOTE_WEIGHT", "1.0"))
GALLERY_WEAK_VOTE_WEIGHT = float(os.environ.get("GALLERY_WEAK_VOTE_WEIGHT", "0.4"))
# Human-verified exemplars (created when a user corrects an identity) out-weigh
# auto-deposited ones so corrections reliably override bad OCR.
GALLERY_VERIFIED_VOTE_WEIGHT = float(os.environ.get("GALLERY_VERIFIED_VOTE_WEIGHT", "2.0"))

# SAM periodic re-prompting: re-run the detector every REPROMPT_SECONDS of
# tracked footage to catch robots that start occluded (e.g. behind the hub) and
# emerge mid-match. This is the new-robot ACQUISITION LATENCY: a robot is
# invisible until the next boundary. Env-tunable for A/B; note the cull and
# eviction evidence windows are counted in boundaries, so halving this also
# halves their time horizons.
REPROMPT_SECONDS = float(os.environ.get("REPROMPT_SECONDS", "2.0") or "2.0")
# Seed after robots have begun moving out of their often-obscured starting
# positions, then run the initial SAM propagation backward to the active start.
# Legacy module default; jobs read the sam3_prompt_offset_seconds knob.
SAM3_PROMPT_OFFSET_SECONDS = max(
    0.0,
    float(sam3_env("PROMPT_OFFSET_SECONDS", "3.0") or "3.0"),
)
MAX_TRACKED_ROBOTS = 6         # FRC match maximum (3 per alliance); caps phantom tracks

# Resolution of the JPEG frames exported for SAM tracking, as a fraction of the
# view-crop resolution. SAM resizes every input to a fixed square (SAM2 1024²,
# SAM3 1008²), so this does NOT change its compute or VRAM — but 0.5 hands it a
# ~960px-wide image,
# *below* its native input, discarding detail for small/far robots (sliver-prone
# masks past midfield). Raising it costs only export disk/decode time plus mask
# RAM in tracker_raw (output masks come back at export resolution: 1.0 is 4x the
# bool-mask memory of 0.5). Legacy module default; jobs read the
# sam3_export_scale knob.
SAM3_EXPORT_SCALE = float(sam3_env("EXPORT_SCALE", "0.5") or "0.5")

# Honor the per-camera calibrated top exclusion by default. This prevents stands,
# outposts, and other above-field structures from becoming robot tracks. It remains
# disableable for camera layouts where cropping materially hurts SAM tracking.
ROBOT_TRACK_TOP_CROP_ENABLED = os.environ.get(
    "ROBOT_TRACK_TOP_CROP_ENABLED", "1"
) not in ("0", "false", "False")

# User-drawn static-structure zones are inflated by this margin (meters) at every
# seed-gating site. Corner cams project a structure's ground contact with enough
# range error to land just outside a tightly drawn rect (2026hop qm28: the red
# outpost projected 17cm outside its zone and held a phantom slot for ~60s).
ZONE_SEED_MARGIN_M = float(os.environ.get("ZONE_SEED_MARGIN_M", "0.4") or "0.4")

# Cameras at or below this height get the ray-beyond-contact zone test at SAM2/3
# seed sites: a low camera sees a structure's base occluded (balls, wall lip), so
# the contact projects SHORT of the structure — qm28 corner_left put the blue
# outpost 1.9m inside the field, beyond any sane point margin. High cameras have
# reliable contacts and robots legitimately park flush to hubs, so they keep the
# plain point test. 0 disables ray gating entirely.
ZONE_RAY_GATE_CAM_Z_M = float(os.environ.get("ZONE_RAY_GATE_CAM_Z_M", "1.5") or "1.5")

# SAM2 model size — the single biggest speed lever.  Robots are large, high-contrast
# blobs, so the "small" Hiera encoder tracks them well at ~3-5x the throughput of the
# "large" model (which ran ~650-730 ms/frame, i.e. ~hours per match).  Override via
# `SAM2_MODEL_SIZE=large python web/app.py` when maximum mask fidelity is needed.
# All variants resize every frame to a 1024² square, so per-frame VRAM (and thus the
# SAM3_MAX_GPU_FRAMES budget below) is identical across sizes — only compute differs.
# sam3 default since the June 10 A/B: better identity (qm24 6/6, qm72 5/6 vs
# 4/3 and 4/4), identical scores, half the wall-clock on both matches.
TRACKING_BACKEND = os.environ.get("TRACKING_BACKEND", "sam3").lower()
if TRACKING_BACKEND not in {"sam2", "sam3"}:
    TRACKING_BACKEND = "sam2"
SAM2_MODEL_SIZE = os.environ.get("SAM2_MODEL_SIZE", "small").lower()
# Config paths are resolved by SAM2's hydra search path (package-relative); the
# checkpoint paths are OURS and must be absolute — a CWD-relative path silently
# fell back to Kalman tracking when the server was started from web/ (start.sh).
_SAM2_MODELS = {
    "tiny":      ("configs/sam2.1/sam2.1_hiera_t.yaml",  str(PROJECT_ROOT / "checkpoints/sam2.1_hiera_tiny.pt")),
    "small":     ("configs/sam2.1/sam2.1_hiera_s.yaml",  str(PROJECT_ROOT / "checkpoints/sam2.1_hiera_small.pt")),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", str(PROJECT_ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")),
    "large":     ("configs/sam2.1/sam2.1_hiera_l.yaml",  str(PROJECT_ROOT / "checkpoints/sam2.1_hiera_large.pt")),
}
SAM2_CONFIG, SAM2_CHECKPOINT = _SAM2_MODELS.get(SAM2_MODEL_SIZE, _SAM2_MODELS["small"])
# Display metadata for the UI model picker (ordered fast -> precise).
_SAM2_SIZE_INFO = [
    ("tiny",      "Tiny",      "~39M params · fastest, coarsest masks"),
    ("small",     "Small",     "~46M params · default, fast"),
    ("base_plus", "Base+",     "~81M params · balanced"),
    ("large",     "Large",     "~224M params · slowest, finest masks"),
]


def _resolve_sam2_model(size: str):
    """Map a UI size string to (config, checkpoint), falling back to 'small'."""
    return _SAM2_MODELS.get((size or "").lower(), _SAM2_MODELS["small"])


def _sam2_checkpoint_present(size: str) -> bool:
    """True if the .pt checkpoint for a size is downloaded (paths are repo-relative)."""
    cfg = _SAM2_MODELS.get((size or "").lower())
    return bool(cfg) and os.path.exists(cfg[1])


# EXPERIMENTAL: torch.compile the SAM2 image encoder via the VOS-optimized predictor
# for a further ~2x.  Disabled by default — its CUDA-graph capture is incompatible with
# our multi-chunk re-prompting flow (we read mask tensors every frame and re-enter
# propagate_in_video per chunk, which trips "accessing tensor output of CUDAGraphs that
# has been overwritten").  Only safe with reprompt disabled.  Enable via SAM2_VOS_OPTIMIZED=1.
SAM2_VOS_OPTIMIZED = os.environ.get("SAM2_VOS_OPTIMIZED", "0") not in ("0", "false", "False")
SAM3_USE_FA3 = os.environ.get("SAM3_USE_FA3", "0") not in ("0", "false", "False")
SAM3_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT") or None

# SAM tracking frame rate — the single biggest *controllable* speed lever.  Total SAM
# time is near-linear in the number of tracked frames, and frame count = source_fps /
# this value.  Robots move slowly relative to frame rate and the field tracker
# interpolates between samples, so 8 fps tracks them fine while a 60 fps match drops from
# ~4223 to ~1100 tracked frames.  Override via SAM3_TRACK_FPS.  (Previously this was
# implicitly forced to 20 fps whenever VRAM >= 16 GB — exactly backwards for speed.)
# Legacy module default; jobs read the sam3_track_fps knob.
SAM3_TRACK_FPS = float(sam3_env("TRACK_FPS", "8.0") or "8.0")

# VRAM-fit tunable knob (speed/quality experiment).  When > 0, the SAM pass keeps
# all video + state tensors on the GPU (no CPU offload, which removes the per-frame
# host->device copy that dominates runtime) and raises frame_skip so the tracked
# segment stays within this many frames.  Trades temporal resolution for speed.
# Set via env, e.g. `SAM3_MAX_GPU_FRAMES=1200 python web/app.py`.  0 = disabled.
SAM3_MAX_GPU_FRAMES = int(sam3_env("MAX_GPU_FRAMES", "0") or "0")
# Per-frame GPU video memory for the VRAM-fit estimate: SAM2 stores each frame as
# float32 (3 x 1024 x 1024) = 12.0 MiB (SAM3 is ~14 MB/frame at 1008²).
TRACKER_FRAME_GPU_MIB = 12.0


def _hud_flag(name: str, default: str) -> bool:
    """Read a boolean HUD overlay toggle from the environment ('0'/'false' = off)."""
    return os.environ.get(name, default) not in ("0", "false", "False")


# HUD overlay toggles.  Now that SAM masks highlight each robot's silhouette, the
# extra per-robot bounding box, ground-contact plane, and velocity arrow are redundant
# clutter (see the busy overlay), so they default OFF.  The mask highlight, alliance
# bumper band, and team/slot label carry the useful information and stay ON.  Flip any
# of these back via env (e.g. `HUD_DRAW_ROBOT_BOX=1 python web/app.py`).
HUD_DRAW_ROBOT_MASK     = _hud_flag("HUD_DRAW_ROBOT_MASK", "1")      # SAM mask silhouette highlight
HUD_DRAW_BUMPER_BAND    = _hud_flag("HUD_DRAW_BUMPER_BAND", "1")     # alliance-color bumper band
HUD_DRAW_ROBOT_LABEL    = _hud_flag("HUD_DRAW_ROBOT_LABEL", "1")     # team #/slot/confidence text
HUD_DRAW_ROBOT_BOX      = _hud_flag("HUD_DRAW_ROBOT_BOX", "0")       # full bounding box (redundant w/ mask)
HUD_DRAW_GROUND_PLANE   = _hud_flag("HUD_DRAW_GROUND_PLANE", "0")    # bumper ground-contact polygon
HUD_DRAW_VELOCITY_ARROW = _hud_flag("HUD_DRAW_VELOCITY_ARROW", "0")  # motion-direction arrow
HUD_DRAW_BALL_BOXES     = _hud_flag("HUD_DRAW_BALL_BOXES", "0")      # per-ball detection boxes (hundreds = noise)
HUD_DRAW_COASTING_GHOST = _hud_flag("HUD_DRAW_COASTING_GHOST", "1")  # dashed last-known box for coasting tracks


def _live_hud_flags() -> "hud_draw.HudFlags":
    """The HUD_DRAW_* flags above as a hud_draw.HudFlags, read at call time."""
    return hud_draw.HudFlags(
        robot_mask=HUD_DRAW_ROBOT_MASK, bumper_band=HUD_DRAW_BUMPER_BAND,
        robot_label=HUD_DRAW_ROBOT_LABEL, robot_box=HUD_DRAW_ROBOT_BOX,
        ground_plane=HUD_DRAW_GROUND_PLANE, velocity_arrow=HUD_DRAW_VELOCITY_ARROW,
        ball_boxes=HUD_DRAW_BALL_BOXES, coasting_ghost=HUD_DRAW_COASTING_GHOST)

# Bumper-number reading VLM. Loaded via AutoModelForImageTextToText, so any
# transformers-supported image-text-to-text model works.  Override via VLM_MODEL_NAME
# env to A/B a smaller/faster reader without code edits — the Qwen3-VL family ships
# 2B and 4B Instruct variants that are drop-in (same processor/chat-template API) and
# much faster than 8B for digit transcription, e.g.:
#   VLM_MODEL_NAME=Qwen/Qwen3-VL-8B-Instruct python web/app.py   # fall back to 8B
# Default is the 4B Instruct variant: drop-in with the 8B (same processor/chat API),
# much faster, and adequate for bumper-digit transcription.
VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "Qwen/Qwen3-VL-4B-Instruct")
# team_reader="vllm": same model served by a vLLM OpenAI-compatible server
# (web/start_vllm.sh). Continuous batching replaces VLM_BATCH_READS, and the
# weights live in the vLLM process, so job pruning here never reloads them.
VLM_SERVER_URL = os.environ.get("VLM_SERVER_URL", "http://127.0.0.1:8006/v1")
# Valid per-job bumper readers. "clef" = Cloudflare Workers AI decision models
# (web/clef_reader.py), "jev" = TypeSafe Jev (web/jev_reader.py): cloud
# decision-model readers — no GPU, vLLM never started, no in-process fallback.
_TEAM_READERS = ("local", "deepseek", "vllm", "clef", "jev")
_CLOUD_READERS = ("clef", "jev")


def _read_diag_extras(res: dict) -> dict:
    """Optional vlm_read diagnostic fields a read result carries: multi-frame
    clef (clef_frames, clef_same_robot), jev (jev_probs; tentative +
    runner_up / runner_up_p only on reads that set them). Empty for the other
    readers, so their rows are unchanged."""
    out = {k: res[k] for k in ("clef_frames", "clef_same_robot", "jev_probs",
                               "runner_up", "runner_up_p")
           if res.get(k) is not None}
    if res.get("tentative"):
        out["tentative"] = True
    return out

# Active served model for the analysis-phase read path's chat payload. Default
# keeps today's exact behavior (Qwen3-VL-4B on vLLM, no extra payload keys). A
# per-job `vlm_model` knob repoints both at job start via _apply_vlm_model:
# `_active_vlm_payload_model` is the served HF id for the payload's `model`
# field, and `_active_vlm_extra_body` is any per-model keys merged top-level into
# the chat payload (e.g. GLM's enable_thinking=false).
# `_active_vlm_read_prompt` picks _vllm_read_bumpers' prompt/schema variant
# ("incumbent" | "escape", vlm_models.read_prompt).
_active_vlm_payload_model = VLM_MODEL_NAME
_active_vlm_extra_body: dict = {}
_active_vlm_read_prompt = "incumbent"


def _apply_vlm_model(key: str) -> None:
    """Point the read path + lifecycle at a job's selected VLM model.

    Records the requested model with the phase-exclusive lifecycle (so
    ensure_started serves/verifies the right model) and sets the payload model
    name + extra body used by _vlm_chat_payload, and the bumper-read prompt
    variant used by _vllm_read_bumpers. The default key (qwen3-vl-4b) is a no-op
    that leaves behavior byte-identical to the incumbent.
    """
    global _active_vlm_payload_model, _active_vlm_extra_body, _active_vlm_read_prompt
    from web import vlm_models, vllm_lifecycle
    if key is None:
        key = vlm_models.DEFAULT_KEY
    vllm_lifecycle.set_active_model(key)
    _active_vlm_payload_model = vlm_models.payload_model(key, default=VLM_MODEL_NAME)
    _active_vlm_extra_body = vlm_models.extra_body(key)
    _active_vlm_read_prompt = vlm_models.read_prompt(key)

# Match-start calibration drift check: sample a few in-match frames from the main
# view, auto-detect AprilTags, and verify the selected calibration epoch still
# reprojects them accurately. If the camera moved/zoomed since calibration the job
# aborts (needs recalibration) BEFORE the expensive SAM tracking pass.
CALIB_CHECK_ENABLED = os.environ.get("CALIB_CHECK_ENABLED", "1") not in ("0", "false", "False")
CALIB_DRIFT_MAX_M = float(os.environ.get("CALIB_DRIFT_MAX_M", "0.5"))
CALIB_CHECK_MIN_TAGS = int(os.environ.get("CALIB_CHECK_MIN_TAGS", "2"))
CALIB_CHECK_SAMPLE_FRAMES = int(os.environ.get("CALIB_CHECK_SAMPLE_FRAMES", "5"))
# On drift, attempt an automatic pose re-solve (lens fixed, only pose re-solved from
# AprilTags) and stage it for HUMAN APPROVAL rather than aborting outright. The
# operator approves (promotes to a new epoch) or rejects (falls back to today's
# manual recalibration). Set to 0 to keep the old abort-straight-to-manual behavior.
CALIB_AUTOFIX_ENABLED = os.environ.get("CALIB_AUTOFIX_ENABLED", "1") not in ("0", "false", "False")
# Auto-calibration on event load (docs/superpowers/specs/2026-11-10-auto-calibration-
# review-design.md): loading an event schedules a background solve/verify per camera
# whose result waits for operator confirmation on /calibrate. 0 disables the hook
# (the /api/calibration/auto/run route still works).
AUTO_CALIB_ON_LOAD = os.environ.get("AUTO_CALIB_ON_LOAD", "1") not in ("0", "false", "False")

# Mid-match drift monitor: low-cadence AprilTag re-checks on frames the main
# loop already decoded. Sustained drift WARNS and records (never aborts — the
# match is already running); the calibrate page picks the record up like a
# match-start failure. ~8 detect_tags calls per 150s match at the default.
CALIB_MONITOR_ENABLED = os.environ.get("CALIB_MONITOR_ENABLED", "1") not in ("0", "false", "False")
CALIB_MONITOR_INTERVAL_S = float(os.environ.get("CALIB_MONITOR_INTERVAL_S", "20"))

# Minimum YOLO detection confidence. Raised from the 0.25 default to cut false-positive
# "robot" detections (people, carts) that otherwise steal canonical slots and inherit labels.
DET_CONF_THRESHOLD = 0.35

PERSON_OVERLAP_IOS = float(os.environ.get("PERSON_OVERLAP_IOS", "0.3"))
PERSON_ROBOT_REJECT_COVERAGE = float(
    os.environ.get("PERSON_ROBOT_REJECT_COVERAGE", "0.6")
)

BACKWARD_CONFIRM_ENABLED = os.environ.get("BACKWARD_CONFIRM_ENABLED", "1") == "1"
# Re-resolution must retain at least this fraction of the live replay rows, else it
# falls back to the slice-2 prune (guards against identity-churn gutting the replay).
RERESOLVE_MIN_KEEP_FRAC = float(os.environ.get("RERESOLVE_MIN_KEEP_FRAC", "0.5"))
# Per-segment resolution: split a slot's track at gap-jumps and drop phantom /
# wrong-robot segments inside an otherwise-robot slot (do-no-harm). Nested under
# backward-confirm; off -> exactly the prior per-slot behavior.
SEGMENT_RESOLVE_ENABLED = os.environ.get("SEGMENT_RESOLVE_ENABLED", "1") == "1"
# Debug: when set, dump a per-frame fused-observation + slot-assignment trace to
# /tmp/frc-tracker-trace.json to diagnose multi-camera slot churn. Off by default.
TRACKER_TRACE = os.environ.get("TRACKER_TRACE", "") == "1"

# Whole-robot gap-fill parameters
ROBOT_FILL_ENABLED = os.environ.get("ROBOT_FILL_ENABLED", "1") == "1"
ROBOT_FILL_CONF = float(os.environ.get("ROBOT_FILL_CONF", str(DET_CONF_THRESHOLD)))
ROBOT_FILL_IOS = float(os.environ.get("ROBOT_FILL_IOS", "0.5"))
# Motion-tier subordination: a motion hint is deduped against YOLO-tier
# boxes inflated by MOTION_TIER_INFLATE per side, at this (deliberately low)
# IoS — adjacency to a YOLO robot counts as redundancy for a hint.
MOTION_TIER_DEDUP_IOS = float(os.environ.get("MOTION_TIER_DEDUP_IOS", "0.1"))
MOTION_TIER_INFLATE = float(os.environ.get("MOTION_TIER_INFLATE", "0.25"))
# Colorless candidates >= this fraction covered by ball detections are ball
# piles, not robots (the whole-robot class fires on dense piles).
BALL_PILE_COVERAGE = float(os.environ.get("BALL_PILE_COVERAGE", "0.5"))
ROBOT_FILL_MAX_BOX_FRAC = float(os.environ.get("ROBOT_FILL_MAX_BOX_FRAC", "0.5"))
# Relaxed cap used when det_frac_backstop="uncalibrated": a robot close to a
# low corner camera legitimately spans most of the short panel's height, and
# 0.5 made the whole-robot fill blind exactly where corners matter (qm10 4027).
ROBOT_FILL_MAX_BOX_FRAC_CLOSE = float(
    os.environ.get("ROBOT_FILL_MAX_BOX_FRAC_CLOSE", "0.9"))

# Scoring parameters
BALL_PROXIMITY_FRAMES = 30  # Look back this many frames for ball near robot
HUB_DISTANCE_HIGH_CONF = 150  # px
HUB_DISTANCE_MED_CONF = 300   # px

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

app = FastAPI(title="RoboScout Vision", description="RoboScoutAI multi-camera vision engine (Parallax / AGPL-3.0)")

# Global state for inference jobs
jobs: Dict[str, "InferenceJob"] = {}

# One job runs at a time by default: SAM + the VLM saturate the GPU, and a
# concurrent job forces SAM state offload to CPU (5-6x slower corners) and
# confounds A/B timing. Extra submissions queue FIFO-ish and the waiting
# client gets "queued" heartbeats. Raise for multi-GPU / spare-VRAM setups.
MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "1") or "1")
_job_slots = asyncio.Semaphore(max(1, MAX_CONCURRENT_JOBS))
# Staggered jobs: with MAX_CONCURRENT_JOBS > 1 (or several app processes sharing
# SAM_PHASE_LOCK_FILE), only one job at a time is in its GPU-bound SAM propagation
# phase. The next job tracks while the previous one runs its mostly-CPU analysis
# loop, so the GPU stays busy and two propagations never compete for VRAM.
# SAM_PHASE_EXCLUSIVE=0 lets concurrent jobs propagate at the same time again.
SAM_PHASE_EXCLUSIVE = os.environ.get("SAM_PHASE_EXCLUSIVE", "1") != "0"
# SAM_PHASE_LOCK_FILE: share the lock between app processes (one job per process,
# several processes on one GPU). Separate processes avoid the GIL contention of two
# jobs in one interpreter: the tracker's Python loop vs the analysis loop.
SAM_PHASE_LOCK_FILE = os.environ.get("SAM_PHASE_LOCK_FILE", "").strip()
# Staggered jobs: run SAM propagation on a high-priority GPU stream (=0 to disable).
SAM_STREAM_HIGH_PRIORITY = os.environ.get("SAM_STREAM_HIGH_PRIORITY", "1") != "0"


class _SamPhaseLock:
    """asyncio.Lock in-process; plus an fcntl.flock on SAM_PHASE_LOCK_FILE across processes."""

    def __init__(self, path: str):
        self._local = asyncio.Lock()
        self._path = path
        self._fd = None

    @property
    def enabled(self) -> bool:
        return SAM_PHASE_EXCLUSIVE and (MAX_CONCURRENT_JOBS > 1 or bool(self._path))

    def locked(self) -> bool:
        if self._local.locked():
            return True
        if not self._path:
            return False
        import fcntl
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    async def acquire(self, should_stop=None) -> bool:
        """Wait for the lock. Returns False, holding nothing, once ``should_stop()``
        turns true while waiting (a stopped job must not wait out a whole tracking
        phase, nor start tracking afterwards)."""
        def _stop() -> bool:
            return should_stop is not None and bool(should_stop())

        while True:  # poll so a stop request is seen within a second
            try:
                await asyncio.wait_for(self._local.acquire(), timeout=1.0)
                break
            except asyncio.TimeoutError:
                if _stop():
                    return False
        if not self._path:
            return True
        import fcntl
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while True:  # non-blocking, so the event loop stays live
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if _stop():
                        os.close(fd)
                        self._local.release()
                        return False
                    await asyncio.sleep(1.0)
        except BaseException:
            os.close(fd)
            self._local.release()
            raise
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is not None:
            import fcntl
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
        self._local.release()


_sam_phase_lock = _SamPhaseLock(SAM_PHASE_LOCK_FILE)


def _staggering_reader_conflict() -> str:
    """Staggered jobs overlap one job's tracking with another's analysis. A local
    bumper reader that is stopped for tracking and started for analysis (phase-
    exclusive vLLM / FRC Judge, the 24 GB-card default) can't serve both: return a
    warning in that case, else ""."""
    if not _sam_phase_lock.enabled:
        return ""
    cfg = JobConfig()
    reader = os.environ.get("TEAM_READER", "")
    if reader == "vllm" and cfg.vllm_phase_exclusive:
        return "TEAM_READER=vllm with VLLM_PHASE_EXCLUSIVE=1"
    if reader == "jev" and cfg.judge_phase_exclusive:
        from web import judge_lifecycle
        if judge_lifecycle.is_local_jev_url():
            return "a local FRC Judge (JEV_URL on localhost) with JUDGE_PHASE_EXCLUSIVE=1"
    return ""
_QUEUE_POLL_SECONDS = 2.0
# Finished jobs kept in `jobs` for inspection; older ones are pruned at the
# next submit so completed jobs stop pinning their YOLO models and frame
# state in memory across a long event day.
JOB_RETENTION = int(os.environ.get("JOB_RETENTION", "4") or "4")


def _prune_finished_jobs() -> None:
    """Drop all but the newest JOB_RETENTION finished jobs (insertion order).
    Jobs that are still initializing/queued/processing are never pruned."""
    finished = [job_id for job_id, job in jobs.items()
                if job.status in ("completed", "error")]
    for job_id in finished[:max(0, len(finished) - JOB_RETENTION)]:
        jobs.pop(job_id, None)


async def _run_job_serialized(job: "InferenceJob") -> None:
    """Run process_video once a job slot frees up.

    While queued, the client gets a heartbeat every poll; a stop request or a
    dead websocket abandons the run before it starts. With multiple waiters,
    ordering is best-effort (each poll rejoins the semaphore queue)."""
    waited = False
    while True:
        try:
            await asyncio.wait_for(_job_slots.acquire(), timeout=_QUEUE_POLL_SECONDS)
            break
        except asyncio.TimeoutError:
            waited = True
            if job._stopped:
                job.status = "error"
                job.error = "stopped while queued"
                await job._send_ws({"type": "error", "error": job.error})
                return
            job.status = "queued"
            sent = await job._send_ws({
                "type": "status", "status": "queued",
                "message": "Waiting for a free job slot…",
            })
            if not sent and job.websocket is None:
                job.status = "error"
                job.error = "client disconnected while queued"
                print(f"  [queue] job {job.job_id} abandoned: client disconnected")
                return
    try:
        if job._stopped:
            job.status = "error"
            job.error = "stopped while queued"
            await job._send_ws({"type": "error", "error": job.error})
            return
        if waited:
            await job._send_ws({"type": "status", "status": "processing",
                                "message": "Job slot free — starting…",
                                "progress": 0.0})
        await job.process_video()
    finally:
        # Drop the job's GPU models (embedder, per-job YOLO detectors, extra
        # SAM3 predictors) so finished jobs (kept JOB_RETENTION deep) don't
        # pin them, return the CUDA cache, and log the post-job VRAM line.
        try:
            job._release_gpu()
        except Exception:
            pass
        job._release_sam_phase()
        _job_slots.release()


# Global state for current event session
current_event: Optional[Dict] = None


@dataclass
class DetectedHub:
    """Hub position detected from hub_opening class"""
    x: float
    y: float
    alliance: str  # 'blue' or 'red'
    # Bounding box for overlap detection
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0


@dataclass
class RobotTrack:
    """Canonical robot track after consolidation"""
    robot_id: int
    alliance: str
    team_number: Optional[str]
    last_position: Tuple[float, float]
    positions_history: deque  # deque of (frame_num, x, y)
    scores: int = 0
    # Alliance voting: only flip after consistent detections
    blue_votes: int = 0
    red_votes: int = 0
    # Continuous OCR voting: accumulate team number reads over time
    team_ocr_votes: Optional[Dict[str, float]] = None  # team_number -> vote weight
    team_number_confirmed: bool = False  # True once OCR or calibration locked it in
    # Appearance embedding for re-ID (DINOv2, EMA-updated)
    appearance_embedding: Optional[np.ndarray] = None
    appearance_votes: Optional[Dict[str, float]] = None  # team_number -> vote score
    # Latest masked whole-robot crop (base64 JPEG) — the image behind the
    # appearance signature, shown in the gallery / replay-review UI.
    appearance_crop_b64: Optional[str] = None
    # Diagnostic / embedding-freshness state. Set when a re-ID match resolves
    # to this canonical, and on the field path when the slot's fused track
    # receives a fresh embedding (source frame); read by
    # _emit_diagnostic_snapshot. None sentinels are load-bearing — frame 0 is
    # a real, valid frame number, so we cannot use 0 to mean "never set"
    # without colliding with legitimate frame-0 values.
    last_embedding_frame: Optional[int] = None
    last_reid_similarity: Optional[float] = None
    last_reid_gap: Optional[float] = None
    last_seen_frame: Optional[int] = None
    # Field-space position (meters) from the FieldTracker. last_position stays
    # pixel-space for the (unchanged) pixel-space scoring/ball math.
    field_position: Optional[Tuple[float, float]] = None
    # Consecutive-agreement team number lock state
    consecutive_tracker: Optional[Any] = None


@dataclass
class BallTrajectory:
    """Tracked ball trajectory across frames"""
    ball_id: int
    positions: List[Tuple[int, float, float]]  # [(frame_num, x, y), ...]
    alive: bool = True  # Still being tracked
    scored: bool = False  # Entered a hub
    scored_alliance: Optional[str] = None
    shooter_robot_id: Optional[int] = None
    frames_missing: int = 0  # Consecutive frames not detected


@dataclass
class ScoringEvent:
    """A scoring attribution event"""
    frame_num: int
    timestamp: float
    alliance: str
    robot_id: int
    team_number: Optional[str]
    confidence: str  # 'high', 'medium', 'low'
    distance_to_hub: float


def _apply_gallery_vote(robot, gallery,
                        confirm_sim=GALLERY_CONFIRM_SIM, confirm_gap=GALLERY_CONFIRM_GAP,
                        supplement_sim=GALLERY_SUPPLEMENT_SIM,
                        strong_w=GALLERY_STRONG_VOTE_WEIGHT, weak_w=GALLERY_WEAK_VOTE_WEIGHT):
    """Cast a gallery-derived vote into a track's existing vote/lock state.

    Returns (verdict, team, sim) where verdict is 'confirm'|'supplement'|'none'.
    Skips confirmed tracks (never overrides a lock)."""
    if gallery is None or robot.team_number_confirmed or robot.appearance_embedding is None:
        return ("none", None, 0.0)
    color = robot.alliance if robot.alliance in ("red", "blue") else None
    ranked = gallery.query(robot.appearance_embedding, color)
    verdict, team, sim = classify_match(
        ranked, confirm_sim=confirm_sim, confirm_gap=confirm_gap, supplement_sim=supplement_sim)
    if verdict == "none" or not team:
        return ("none", None, sim)
    # A human-verified top match out-weighs the normal strong/weak vote so that
    # user corrections reliably override bad OCR. ranked holds (team, sim, verified).
    best_verified = bool(ranked[0][2]) if ranked else False
    if best_verified:
        weight = GALLERY_VERIFIED_VOTE_WEIGHT
    else:
        weight = strong_w if verdict == "confirm" else weak_w
    if robot.team_ocr_votes is None:
        robot.team_ocr_votes = {}
    robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0.0) + weight
    if verdict == "confirm":
        if robot.consecutive_tracker is None:
            robot.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
        locked_team, confirmed = robot.consecutive_tracker.update(team)
        if confirmed and locked_team:
            robot.team_number = locked_team
            robot.team_number_confirmed = True
    return (verdict, team, sim)


class _LazyCrop:
    """Deferred bumper-crop encode. Detections carry one of these instead of an
    eager base64 string; the VLM dispatcher resolves it only for the top-K
    candidates it actually sends (most processed frames dispatch no read at
    all, and each pass sends at most VLM_TOP_K of the ~6-18 per-frame crops).
    Memoized so status payloads / crop capture reuse the first encode.

    ``src`` (clef_multiframe only, else None) is ``(view_frame, box,
    box_is_bumper)``: the multi-frame crop buffer cuts the RAW band crop from
    it on the frame it was built (_band_crop_for_buffer) and then clears it, so
    a buffered entry never holds this thunk or its view frame."""
    __slots__ = ("_fn", "_done", "_val", "src")

    def __init__(self, fn, src=None):
        self._fn = fn
        self._done = False
        self._val = None
        self.src = src

    def __call__(self):
        if not self._done:
            self._val = self._fn()
            self._done = True
            self._fn = None  # release the captured view frame
        return self._val


def _resolve_crop(crop):
    """Evidence crops are either eager base64 strings (tests, corner sweep) or
    _LazyCrop thunks (per-frame detections). Returns str or None."""
    return crop() if callable(crop) else crop


def _band_crop_for_buffer(src, deinterlace: bool = False):
    """(raw band crop, legibility) from a _LazyCrop ``src`` — the same pixels
    _bumper_crop_b64 would encode, BEFORE its upscale/JPEG — or None for a
    degenerate box. The crop is a view into the frame; CropBuffer.push copies
    it. legibility_score is computed here (pre-upscale), like the read path."""
    if not src:
        return None
    frame, box, box_is_bumper = src
    x1, y1, x2, y2 = map(int, box)
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = (frame[y1:y2, x1:x2] if box_is_bumper
            else bumper_crop(frame, (x1, y1, x2, y2)))
    if crop is None or crop.size == 0:
        crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    score = legibility_score(crop)
    if deinterlace:
        crop = deinterlace_crop(crop)   # bumper_deinterlace; after the legibility score
    return crop, score


def _encode_band_crop_b64(crop) -> Optional[str]:
    """Upscale + JPEG/base64 a raw band crop exactly as _bumper_crop_b64 does
    after cropping, so a buffered earlier frame is prepared like the newest
    (lazily encoded) one."""
    if crop is None or crop.size == 0:
        return None
    if crop.shape[0] < 384:
        scale = max(2, int(np.ceil(384 / max(1, crop.shape[0]))))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    return base64.b64encode(buf).decode('utf-8')


def _clef_mf_encode_plan(items: list, metas: list, fps: float):
    """Worker-thread step of a multi-frame read (InferenceJob.
    _plan_clef_multiframe): each planned item is the newest crop string
    (single read, untouched) or [newest_b64, raw_crop, ...]. Encodes the raw
    buffered crops like the newest one; an older crop that fails to encode is
    dropped with its frame, and a list left with one image collapses back to
    its string (a plain single-crop read). Returns (items, metas)."""
    out_items, out_metas = [], []
    for item, meta in zip(items, metas):
        if isinstance(item, str):
            out_items.append(item)
            out_metas.append(meta)
            continue
        frames = list((meta or {}).get("frames") or [])
        keep_b64, keep_frames = [item[0]], frames[:1]
        for k, raw in enumerate(item[1:], start=1):
            b64 = _encode_band_crop_b64(raw)
            if b64:
                keep_b64.append(b64)
                if k < len(frames):
                    keep_frames.append(frames[k])
        if len(keep_b64) < 2:
            out_items.append(item[0])
            out_metas.append(None)
            continue
        span = (meta or {}).get("span_s")
        if len(keep_frames) >= 2 and len(keep_frames) != len(frames):
            span = round((keep_frames[0]["frame"] - keep_frames[-1]["frame"]) / (fps or 30.0), 2)
        out_items.append(keep_b64)
        out_metas.append({**(meta or {}), "frames": keep_frames, "span_s": span})
    return out_items, out_metas


class JobStopped(Exception):
    """Raised inside ``process_video`` when the user's STOP flag is seen.

    Every long phase runs on a worker thread (``asyncio.to_thread``) that can't
    be killed from outside, so the pipeline polls ``self._stopped`` at each
    phase boundary and inside the hot loops and raises this to unwind. The
    ``process_video`` handler turns it into a terminal ``error`` state (unless
    the analysis loop has already started, which keeps its partial-results
    behavior) and always runs the ``finally`` cleanup.
    """


_PROVENANCE_KNOBS = ("window_labels", "window_labels_reader", "auto_period_only",
                     "ground_center_offset_m",
                     # Tracking rate + fps-relative frame knobs: offline tools
                     # (scripts/fill_replay_labels.py) rescale frame counts by
                     # them. The default moved 5 -> 10 fps Nov 17 2026, so a
                     # missing key = a pre-flip replay = 5 fps.
                     "sam3_track_fps", "frame_knobs_fps_relative")



def _main_tag_alignment(video_path, main_view, frame_range, calib, field_model,
                        n: int):
    """The start-of-job drift check's measurement: ``tag_alignment_error`` of ``calib``
    on ``n`` frames evenly spaced in ``frame_range`` (main view crop, masks applied).
    Returns (best error m over frames with >= CALIB_CHECK_MIN_TAGS tags, its tag
    count); (inf, 0) when no frame showed enough tags."""
    lo, hi = frame_range
    frame_idxs = [int(lo + (hi - lo) * i / (n - 1)) for i in range(n)] if n > 1 else [lo]
    best_err, best_n = float("inf"), 0
    cap = cv2.VideoCapture(str(video_path))
    try:
        for fidx in frame_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            crop = main_view.extract(frame)
            detected = detect_tags(crop)
            err_m, ntags = tag_alignment_error(calib, detected, field_model)
            if ntags >= CALIB_CHECK_MIN_TAGS and err_m < best_err:
                best_err, best_n = err_m, ntags
    finally:
        cap.release()
    return best_err, best_n


class InferenceJob:
    """Manages a single video inference job"""

    def __init__(self, job_id: str, video_path: Path, team_reader: str = "local",
                 match_key: Optional[str] = None,
                 config: Optional[JobConfig] = None):
        self.job_id = job_id
        self.video_path = video_path
        self._holds_sam_phase = False  # staggered jobs: see _sam_phase_lock
        # Per-job knob values (override > env > default), validated at submit.
        # Legacy callers that don't pass a config get pure env/defaults.
        self.config = config if config is not None else JobConfig()
        # Appearance embedder backend (robot_embedder knob) + its per-model
        # cosine thresholds. Resolved up front (cheap: checkpoint + CUDA check)
        # so the gallery load, registries and the tracker all agree on one
        # embedding space; the weights load later with the tracker.
        self.embed_backend, self._embed_fallback_reason = resolve_embedder_backend(
            getattr(self.config, "robot_embedder", "dinov3"))
        self.embed_thresholds = thresholds_for(self.embed_backend)
        if self._embed_fallback_reason:
            print(f"  [embedder] WARNING: {self._embed_fallback_reason}")
        if config is not None:
            self.team_reader = self.config.team_reader
        else:
            self.team_reader = team_reader if team_reader in _TEAM_READERS else "local"
        self.status = "initializing"
        self.error: Optional[str] = None
        # Match this job processes; drives calibration-epoch selection. The
        # __init__ plumbing that populates this from the job request lands in a
        # separate change; None here means select_epoch() falls back to latest.
        self.match_key = getattr(self, "match_key", None)
        self._calib_version_id = None
        self.needs_calibration = None
        # Mid-match drift monitor: real instance built in _init_field_tracking once
        # calibration is loaded. None here is also the correct disabled state for
        # any caller that bypasses that method (e.g. mocks it out in tests).
        self._drift_monitor = None
        self._drift_warned = False
        self._log_file = None
        self._log_path: Optional[Path] = None
        # Wall-clock creation time, surfaced by /api/job/active so a
        # reloaded page can show truthful start/elapsed clocks on rejoin.
        self.started_at = time.time()
        # Last status progress (0-100) / message the job emitted, recorded
        # whether or not a client is attached, for /api/job/active pollers.
        self.last_progress: Optional[float] = None
        self.last_message: Optional[str] = None
        # Process Jev spend when the job was made: /api/job/active reports
        # the difference as the job's Jev cost so far. Everything Jev does
        # in the process meanwhile counts (one job runs at a time per app).
        self._jev_usd_at_start = clef_reader.process_spend_usd("jev")
        self.websocket: Optional[WebSocket] = None
        self._websocket_send_lock = asyncio.Lock()
        # First ws connection claims the run; later connections only attach
        # for streaming and wait on _done_event (no second process_video).
        self._run_claimed = False
        self._done_event = asyncio.Event()
        self._paused = False
        self._stopped = False
        self._pause_frame = 0
        self._current_frame = 0
        
        # Model and tracking. SP2 replaced ByteTrack + DINOv2 re-ID with the
        # field-space FieldTracker (built in process_video once the calibration
        # loads), so neither the ByteTracker nor the embedder is instantiated here.
        self.model = YOLO(str(MODEL_PATH))
        self.main_det_imgsz = _infer_det_imgsz(MODEL_PATH, "FRC_MAIN_DET_IMGSZ")
        self.bumper_model = None
        self.det_schema = None
        self.bumper_class_names = None  # /api/status; outlives _release_gpu
        if BUMPER_MODEL_PATH.exists():
            if BUMPER_MODEL_PATH.resolve() == MODEL_PATH.resolve():
                # Unified 5-class detector: share one GPU instance for both
                # fuel/hub/robot and red/blue bumper detection.
                self.bumper_model = self.model
            else:
                self.bumper_model = YOLO(str(BUMPER_MODEL_PATH))
            self.det_schema = DetectionSchema.from_names(self.bumper_model.names)
            self.bumper_class_names = dict(self.bumper_model.names)
            print(
                f"[detect] bumper model={BUMPER_MODEL_PATH.parent.parent.name}/{BUMPER_MODEL_PATH.name} "
                f"unified={self.bumper_model is self.model and self.det_schema.is_unified} "
                f"imgsz={self.main_det_imgsz or 'default'} "
                f"classes={self.bumper_model.names} "
                f"robots={self.det_schema.robot_class_color}"
            )
        else:
            print(
                f"[detect] bumper model not found at {BUMPER_MODEL_PATH}; "
                "falling back to existing model robot detections with unknown color"
            )

        self.corner_model = None
        self.corner_det_schema = None
        self.corner_det_imgsz = None
        if CORNER_MODEL_PATH is not None and CORNER_MODEL_PATH.exists():
            if CORNER_MODEL_PATH.resolve() == MODEL_PATH.resolve():
                self.corner_model = self.model
            else:
                self.corner_model = YOLO(str(CORNER_MODEL_PATH))
            self.corner_det_schema = DetectionSchema.from_names(self.corner_model.names)
            self.corner_det_imgsz = _infer_det_imgsz(
                CORNER_MODEL_PATH, "FRC_CORNER_DET_IMGSZ"
            )
            print(
                f"[detect] corner model={CORNER_MODEL_PATH.parent.parent.name}/{CORNER_MODEL_PATH.name} "
                f"imgsz={self.corner_det_imgsz or 'default'} "
                f"classes={self.corner_model.names}"
            )

        # Resolve the whole-robot class ID once
        self.whole_robot_class_id = 1
        if self.det_schema is not None:
            for cid, col in self.det_schema.robot_class_color.items():
                if col is None:
                    self.whole_robot_class_id = cid
                    break
        # Person detector for occlusion reasoning (run per processed frame, classes=[0]).
        # Absolute path so it doesn't depend on CWD (a bare name would trigger a
        # hub auto-download attempt for a non-existent release).
        self.person_model = YOLO(str(PROJECT_ROOT / "yolo26n.pt"))

        # Field-space tracking — bound to the loaded event/camera calibration.
        # Snapshot the active event key at construction; calibration + field model
        # are loaded at the top of process_video() (decision 7 gate).
        self.event_key = (current_event or {}).get('event_key')
        self.match_key = match_key
        self.camera = "main"
        # hud_post_render: record a draw list (no live encode); scouted routes
        # drawn on the field map, kept for meta.summary.hud_static.
        self._replay_draw_list = False
        self._replay_render_pending = False
        # gdrive_upload knob: set at replay save, used once the identity rows exist.
        self._gdrive_after_finalize = False
        self._gdrive_video_path = None
        self._radar_reference_paths: list = []
        self.calib = None
        self.field_model = None
        self.hub_prisms = []
        self.hub_no_robot_zones = []
        self.static_seed_zones = []
        self.user_seed_zones = []
        self.field_tracker: Optional[FieldTracker] = None
        self.radar: Optional[Radar] = None
        self._radar_trails: dict = {}   # slot_id -> deque of recent filtered positions
        self._floor_fuel_tracker = None
        self._floor_fuel_frames: list = []
        self._floor_fuel_persons: dict = {}
        self._floor_fuel_persons_t: float = -1e9
        self._fuel_launch_detector = None
        self._fuel_launch_timeline: list = []
        self._fuel_launch_video_timeline: list = []
        self._airborne_ball_tracker = None
        self._fuel_score_timeline: list = []
        self._match13_xp: dict = {}
        self._high_hz_ring: deque = deque(maxlen=15)
        self._high_hz_was_active: bool = False
        self._live_solo_pts: dict = {}
        self._live_solo_s: dict = {}
        self.field_tracking = False
        # Per-frame occlusion state. `_view_flags` feeds the NEXT frame's tracker
        # (view_occluded -> longer coast); `_occ` is this frame's full result and
        # gates VLM reads (bumper_occluded). Both keyed by slot_id.
        self._view_flags: Dict[int, dict] = {}
        self._occ: Dict[int, dict] = {}
        self._occ_by_cam: Dict[str, Dict[int, dict]] = {}
        # Occlusion exit portals (knob: occlusion_portal). slot_id ->
        # (exit_x, exit_y, radius_m). Set when a slot transitions into
        # hub-occluded coasting; radius grows with coast uncertainty; cleared
        # on re-acquire/expire. Fed into the NEXT frame's tracker update.
        self._portal_state: Dict[int, tuple] = {}
        # slot_id -> last-known (x, y), for teleport-suspect logging.
        self._portal_prev_pos: Dict[int, tuple] = {}
        # blind_zone_coast knob: camera blind zones per active view set
        # (frozenset of view names -> BlindZone), the one in use, and the
        # JSON record for logs / the replay summary (None when off).
        self._blind_zones: dict = {}
        self._blind_zone = None
        self._blind_zone_record: Optional[dict] = None

        # Video metadata
        self.video_width = 0
        self.video_height = 0
        self.video_fps = 0
        self._match_evidence = MatchEvidence()
        self._binding_log: list[dict] = []   # [{"frame_num": int, "bindings": {track_id: slot_id}}]
        self._identity_log: list[dict] = []   # per-frame identity snapshots for re-resolution
        self._evidence_frame = 0             # current processed frame, set at loop TOP
        self.total_frames = 0
        self.overhead_height = 0
        self.frame_skip = FRAME_SKIP
        self.target_tracking_fps = None
        self.processing_ranges: List[Tuple[int, int]] = []
        self.match_periods: List[dict] = []
        self.timer_gate_fallback = True
        self.timer_gate_fallback_reason: Optional[str] = None
        # The clock scan's (frame, seconds) samples and the event's season, kept
        # for the endgame cutoff (Season.endgame_layout_switch, 2025): from it on
        # the broadcast re-tiles the corner cameras (_compute_endgame_cutoff).
        self._clock_samples: List[Tuple[int, Optional[int]]] = []
        self._match_season = None
        self.endgame_cutoff: Optional[dict] = None
        self.tracker_source_to_local: Dict[int, int] = {}
        # Per-view source-frame -> tracker-local-index maps. Corner views may
        # be decimated (corner_track_stride), so each view has its own index
        # space; main's map equals tracker_source_to_local.
        self.tracker_view_source_to_local: Dict[str, Dict[int, int]] = {}
        self.autonomous_paths: Dict[str, List[dict]] = defaultdict(list)
        # Analysis-loop stage accumulators. Also (re)initialized in the run loop
        # next to self.timings, but declared here so crop-encode timers work when
        # _bumper_crop_b64 / _masked_robot_crop_b64 fire on early pre-loop paths.
        self._loop_stage_s = defaultdict(float)
        # stream_analysis prefetcher + its worker task (None unless the knob
        # is on and the SAM pass started one).
        self._analysis_prefetch = None
        self._analysis_prefetch_task = None
        # Per-job A/B knobs, all resolved through self.config (override > env >
        # default). The attributes survive because downstream plumbing and the
        # job-control endpoints read them directly.
        self.sam3_max_gpu_frames = self.config.sam3_max_gpu_frames
        self.model_size = self.config.sam2_model_size
        self.sam3_export_scale = self.config.sam3_export_scale
        # JobConfig consults the same env vars the tracker defaults read, so
        # passing these explicitly is equivalent to the old None-defers logic.
        self.cull_hijack_enabled: Optional[bool] = self.config.cull_hijack_enabled
        self.reanchor_enabled: Optional[bool] = self.config.reanchor_enabled
        # SAM3 remains opt-in until it has been benchmarked on the event hardware.
        self.tracking_backend = self.config.tracking_backend
        # Display tag for log lines / status messages / degradation
        # components, so SAM3 runs no longer label themselves "[SAM2]".
        self.tracker_tag = "SAM3" if self.tracking_backend == "sam3" else "SAM2"

        # Detection state
        self.hubs: List[DetectedHub] = []
        # identity_continuity (default OFF): don't let the appearance veto split
        # an identity on an undisturbed slot; young identities warm up their
        # appearance samples. See IdentityRegistry.
        self.identity_registry = self._build_identity_registry()
        # slot_id -> fused track id that last fed it (binding-disruption check).
        self._slot_feed_track: Dict[int, Any] = {}
        self.confidence_config = ConfidenceConfig(
            confident_margin=self._emb_thr().confident_margin,
            # Per-frame confidence ramps at the tracking fps (5-fps values
            # at 5 fps / frame_knobs_fps_relative OFF).
            **self._confidence_rate_kwargs())
        self.co_occlusion_tracker = CoOcclusionTracker()
        # max_events raised well above a full multi-view match's event volume so
        # late-match diagnostics (e.g. sam3.object_culled) aren't truncated — the
        # detailed record needed to compare cull on/off runs. The uncapped
        # "<sam3|sam2>_objects_culled" counter is the truncation-proof backstop.
        self.identity_diagnostics = IdentityDiagnosticRecorder(max_events=100000)
        self.identity_diagnostics.set_context(job_id=self.job_id)
        self.robot_identities = self.identity_registry.identities
        self._last_bindings: Dict[int, int] = {}
        self.robot_tracks: Dict[int, RobotTrack] = {}
        self.gallery: Optional[AppearanceGallery] = None  # loaded in process_video if enabled
        self._gallery_deposits = AppearanceGallery(
            dedup_sim=self._gallery_dedup_sim(),
            max_exemplars=GALLERY_MAX_EXEMPLARS,
        )
        self._pending_gallery_rows: list = []  # buffered exemplar rows, flushed (awaited) at finalize
        self._slot_crops: dict = {}   # slot_id -> list of {quality, crop_b64, embedding} (top-3)
        self._slot_source: dict = {}  # identity_id -> "ocr" | "gallery" | "global_resolve" (last confirm source)
        # Global-resolve per-slot overrides (identity_id-keyed, same key space as
        # _slot_source): the whole-match exact assignment writes the resolved team
        # + confirmed here so the match_robot_identity DB row matches the replay
        # overlay on changed slots. Empty unless global_identity_resolve is on.
        self._resolved_team_by_slot: dict[int, str | None] = {}  # None = stripped stale label
        self._resolved_confirmed_by_slot: dict[int, bool] = {}
        # Final per-slot labels from the whole-match resolve (slot_id -> meta);
        # None unless global_identity_resolve ran. Feeds the replay row's
        # blue_teams/red_teams.
        self._final_slot_meta: Optional[dict] = None
        # Per-slot {team: score} behind the whole-match labels (slot_id ->
        # scores; None unless global_identity_resolve ran). The DB rows and
        # the replay summary derive label_share / runner_up from it.
        self._slot_label_scores: Optional[dict] = None
        # Time-varying per-slot team segments (slot_id -> [segment dict]); None
        # unless identity_swap_resolve or identity_segment_resolve ran. Feeds
        # the replay per-frame labels, the replay events and
        # match_robot_identity_segment.
        self._slot_segments: Optional[dict] = None
        self._window_segments: Optional[dict] = None   # window_labels stage rows
        # Exact per-(frame, slot) discontinuity rows (web/field/slot_boundaries.py);
        # collected only with slot_boundary_log / identity_segment_resolve.
        self._slot_boundaries: list[dict] = []
        self._boundary_prev_corner: Dict[int, bool] = {}
        self.tracker_obj_color: dict[str, dict[int, str | None]] = {}
        self.bytetrack_to_canonical: Dict[int, int] = {}
        self.next_canonical_id = 0
        
        # Scoring state
        self.alliance_scores = {"blue": 0, "red": 0}
        self.last_alliance_scores = {"blue": 0, "red": 0}
        self.scoring_events: List[ScoringEvent] = []
        self.deferred_attributions: List[dict] = []
        self.recent_ball_detections: deque = deque(maxlen=BALL_PROXIMITY_FRAMES)
        self.last_ocr_crops: list = []     # crops fed to the VLM + reads, for UI spot-check
        self._ocr_crops_dirty = False      # only stream crops on frames where a new batch exists
        self.vlm_status = {
            "provider": self.team_reader,
            "calls": 0,
            "last_frame": None,
            "last_candidates": 0,
            "last_sent": 0,
            "last_interval_sec": None,
            "unconfirmed": 0,
            "last_results": [],
            "last_error": None,
        }
        
        # OCR state (raw reads for authoritative score sync): per-alliance
        # misread guard that re-syncs after a real jump (score_ocr_filter).
        self._score_ocr = {"blue": ScoreOcrFilter(), "red": ScoreOcrFilter()}
        self._ball_score_cooldown = {}
        
        # Ball trajectory tracking
        self.ball_trajectories: List[BallTrajectory] = []
        self.next_ball_id = 0
        self.scored_balls: List[BallTrajectory] = []  # Balls that entered hub with trajectory info
        # Max distance to link a ball detection to an existing trajectory
        self.BALL_LINK_DISTANCE = 60  # px — balls are small and fast
        self.BALL_MAX_MISSING = 3  # frames before trajectory is considered dead
        
        # Team numbers from OCR
        self.team_numbers = {"blue": [], "red": []}

        # Known match teams from TBA (set via WebSocket before inference)
        self.match_teams: List[str] = []
        self.match_blue_teams: List[str] = []
        self.match_red_teams: List[str] = []

        # Appearance re-ID: reference embeddings from calibration
        self._reference_embeddings: Dict[str, np.ndarray] = {}  # team_number -> DINOv2 embedding

        # Claude Vision: track when we've called it during inference
        self._claude_vision_calls = 0
        # Single-flight background handle for the VLM bumper-read pass. The read
        # runs as an event-loop task (create_task) so frame processing never
        # blocks on the 0.6-1.5s generate; only one pass is in flight at a time.
        self._vlm_task = None
        # team_reader="clef": per-job Workers AI session (credentials, the
        # quota/auth latch, cost counters). Built lazily by _get_clef_session.
        self._clef_session = None
        self._clef_warned = False
        self._clef_usage_done = False
        # clef_multiframe: per-identity rolling crop buffer (built on the first
        # push) + the push hook's previous-frame snapshot for flush triggers.
        self._crop_buffer = None
        self._mf_state = None
        self._mf_counts = {"multi": 0, "single": 0}
        # Read-trigger telemetry (always on, diagnostics only): per-trigger
        # counts of recorded vlm_read rows, the escalation behind each pending
        # immediate-read request ({identity_id: reason}), and the latest
        # scheduler pass's {identity_id: trigger} (snapshotted per read pass).
        self._read_trigger_counts: dict[str, int] = {}
        self._read_dropped_counts: dict[str, int] = {}
        # read_keep_evicted: per-trigger rows written for reads whose identity
        # was evicted in flight (a subset of _read_dropped_counts).
        self._read_kept_evicted_counts: dict[str, int] = {}
        self._immediate_reasons: dict[int, str] = {}
        self._due_triggers: dict[int, str] = {}
        # read_census: per-slot clock of the last read attempt on the slot and
        # per-slot {team: accumulated vote_weight} of named reads (the
        # weakest-evidence-first margin). Only maintained with the knob on.
        self._slot_last_read_attempt: dict[int, float] = {}
        self._census_slot_votes: dict[int, dict[str, float]] = {}
        self._census_warned = False
        # Single-flight background handle + per-identity position history for
        # the observe-only equipment-adjudication pass (equipment_adjudicate).
        self._adjudicate_task = None
        self._ident_pos_history: dict[int, deque] = {}
        self._claude_vision_max_calls = 20  # Max API calls per match during inference
        self._claude_vision_interval_sec = 5  # Call every 5 seconds until all identified
        self._claude_vision_last_time = 0.0  # Timestamp of last call

        # Diagnostic recorder — writes JSONL during inference and pushes
        # live records over the existing websocket (multiplex by type).
        # Constructor already swallows OSError internally and falls back to
        # a null state (is_null=True), so no outer try/except is needed.
        self.diagnostic = DiagnosticRecorder(
            UPLOAD_DIR / f"diagnostic_{self.job_id}.jsonl",
            ws_send=None,  # wired in Task 7
        )
        # Hard-negative capture: no-op unless HARD_NEG_LOG=1. Bucketed per event
        # (falls back to job_id) so negatives accumulate across runs of an event.
        self.hard_neg_logger = HardNegativeLogger(
            HARD_NEG_DIR / (self.event_key or self.job_id)
        )
        # Per-boundary detection archive: every re-prompt boundary's YOLO
        # detections (all views, full-res coords), beside diagnostics.
        # Pure telemetry — best-effort, never alters detection/tracking.
        self.detection_archive = (
            DetectionArchive(str(UPLOAD_DIR / f"detections_{self.job_id}.jsonl"))
            if self.config.detection_archive else DetectionArchive(None)
        )

    def extract_team_numbers(self, frame: np.ndarray) -> None:
        """Extract team numbers from scoreboard using OCR on early frame"""
        if frame is None or frame.size == 0:
            return
        fh, fw = frame.shape[:2]
        # Try each OCR region
        for alliance in ["blue", "red"]:
            for region_key in [f"{alliance}_corner", f"{alliance}_center"]:
                if region_key not in self.ocr_regions:
                    continue
                x, y, w, h = self.ocr_regions[region_key]
                if x + w > fw or y + h > fh or w <= 0 or h <= 0:
                    continue
                roi = frame[y:y+h, x:x+w]
                if roi.size == 0:
                    continue
                
                # Preprocess for OCR
                roi_resized = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
                _, roi_thresh = cv2.threshold(roi_gray, 180, 255, cv2.THRESH_BINARY)
                
                text = pytesseract.image_to_string(roi_thresh, config=OCR_CONFIG).strip()
                
                # Parse team numbers (could be multiple digits)
                if text and text.isdigit():
                    # Split into potential team numbers (4 digits each typically)
                    for i in range(0, len(text), 4):
                        team_num = text[i:i+4]
                        if len(team_num) >= 3 and team_num not in self.team_numbers[alliance]:
                            self.team_numbers[alliance].append(team_num)
                            if len(self.team_numbers[alliance]) >= MAX_ROBOTS_PER_ALLIANCE:
                                break
                
                if len(self.team_numbers[alliance]) >= MAX_ROBOTS_PER_ALLIANCE:
                    break

    def ocr_robot_bumpers(self, frame: np.ndarray, tracked_robots: list) -> None:
        """Run EasyOCR on tracked robot bumpers during inference.
        Accumulates team number votes per robot. When a team number gets enough
        votes (OCR_TEAM_CONFIRM_VOTES), it's locked in and retroactively applied.

        Partial reads are matched against known match teams:
        - "31" uniquely matches 3128 → full vote for 3128
        - "28" matches both 3128 and 3328 → half vote to each
        - Exact matches always get a full vote

        tracked_robots: list of (canonical_id, box) tuples for robots detected this frame.
        """
        if not self.match_teams:
            return  # No known teams to match against

        # Filter to teams not yet confirmed on another robot
        confirmed_teams = {
            r.team_number for r in self.robot_tracks.values()
            if r.team_number_confirmed and r.team_number
        }
        available_teams = [t for t in self.match_teams if t not in confirmed_teams]

        for canonical_id, box in tracked_robots:
            robot = self._get_slot_track_if_exists(canonical_id)
            if not robot or robot.team_number_confirmed:
                continue  # Already confirmed, skip OCR
            if self._occ.get(canonical_id, {}).get("bumper_occluded"):
                continue  # bumper hidden by hub/person/robot — an unreliable read

            result = _ocr_bumper_number(frame, box, self.match_teams)
            raw = result.get("ocr_raw", "").strip()
            if not raw or len(raw) < 2:
                continue

            # Initialize vote dict if needed
            if robot.team_ocr_votes is None:
                robot.team_ocr_votes = {}

            # Find all available teams that contain this partial read
            # "31" in "3128" ✓, "28" in "3128" ✓ and "3328" ✓
            matching_teams = [t for t in available_teams if raw in t]

            # Also check if the raw read IS a team number exactly
            if raw in available_teams and raw not in matching_teams:
                matching_teams.append(raw)

            # If _ocr_bumper_number found an exact/fuzzy match, include it too
            matched = result.get("matched_team")
            if matched and matched in available_teams and matched not in matching_teams:
                matching_teams.append(matched)

            if not matching_teams:
                continue

            # EasyOCR votes are weighted lower (0.3) since Qwen VL is more accurate
            EASYOCR_VOTE_WEIGHT = 0.3
            if len(matching_teams) == 1:
                # Unique partial match
                team = matching_teams[0]
                robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0) + EASYOCR_VOTE_WEIGHT
                
                # Update consecutive tracker
                if robot.consecutive_tracker is None:
                    robot.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
                locked_team, confirmed = robot.consecutive_tracker.update(team)
                if confirmed and locked_team and locked_team != robot.team_number:
                    already_assigned = any(
                        r.team_number == locked_team and r.team_number_confirmed
                        for r in self.robot_tracks.values() if r.robot_id != canonical_id
                    )
                    if not already_assigned:
                        old_team = robot.team_number
                        robot.team_number = locked_team
                        robot.team_number_confirmed = True
                        self._clear_team_from_other_robots(canonical_id, locked_team)
                        for event in self.scoring_events:
                            if event.robot_id == canonical_id:
                                event.team_number = locked_team
                        print(f"  OCR confirmed: Robot {canonical_id} = Team {locked_team} (was {old_team})")
            else:
                # Ambiguous partial match — split vote among candidates
                vote_share = EASYOCR_VOTE_WEIGHT / len(matching_teams)
                for team in matching_teams:
                    robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0) + vote_share

    def _raise_if_stopped(self) -> None:
        """Raise ``JobStopped`` if the user has requested a stop.

        Called at every phase boundary in ``process_video`` so a STOP set
        during a long synchronous phase takes effect promptly instead of only
        at the queue-wait / analysis-loop poll points.
        """
        if self._stopped:
            raise JobStopped()

    @contextmanager
    def _stage(self, name):
        """Accumulate wall time for one analysis-loop stage. Timers may nest
        (sub-stages are also inside their parent's span); the report labels
        which keys overlap. ~100ns overhead per use — negligible at 8fps."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            # Lazy-init: direct callers of _stage-wrapped methods (e.g. the
            # VLM read pass exercised by unit tests) build the job via __new__
            # and never enter the analysis loop that sets up the accumulator.
            acc = getattr(self, "_loop_stage_s", None)
            if acc is None:
                acc = self._loop_stage_s = defaultdict(float)
            acc[name] += time.perf_counter() - t0

    def _stage_add(self, name, seconds) -> None:
        """Add ``seconds`` to one stage's total: for spans a ``with`` block
        does not fit (same accumulator and lazy init as ``_stage``)."""
        acc = getattr(self, "_loop_stage_s", None)
        if acc is None:
            acc = self._loop_stage_s = defaultdict(float)
        acc[name] += seconds

    def _bumper_crop_b64(
        self,
        frame: np.ndarray,
        box,
        robot_id=None,
        enforce_floor: bool = True,
        box_is_bumper: bool = False,
        crop_frame=None,
    ):
        """Crop the bumper band (lower part of the robot box), upscale, and JPEG/base64
        encode it for the VLM. Returns (crop_b64, legibility_score) for usable crops, or
        None when the crop is empty or, when enforce_floor=True, below LEGIBILITY_FLOOR.

        When a non-None robot_id is supplied and the crop is below the legibility floor,
        the rejected crop is recorded as a vlm_filtered diagnostic (preserving the prior
        behavior of vision_identify_robots), stamped with crop_frame (the frame `frame`
        was cut from; defaults to self._current_frame).
        """
        with self._stage("loop.crop_encode"):
            x1, y1, x2, y2 = map(int, box)
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            if x2 <= x1 or y2 <= y1:
                return None

            crop = (
                frame[y1:y2, x1:x2]
                if box_is_bumper
                else bumper_crop(frame, (x1, y1, x2, y2))
            )
            if crop is None or crop.size == 0:
                crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            score = legibility_score(crop)
            if enforce_floor and score < LEGIBILITY_FLOOR:
                # Record the rejected crop so the diagnostic view can show why this robot
                # went unread.
                if robot_id is not None:
                    try:
                        _, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        rejected_b64 = base64.b64encode(buf).decode('utf-8')
                    except Exception as e:
                        print(f"  vlm_filtered: imencode failed for robot {robot_id}: {e}")
                        rejected_b64 = ""
                    self.diagnostic.record_vlm_filtered(
                        frame=self._current_frame if crop_frame is None else crop_frame,
                        robot_id=robot_id,
                        crop_b64=rejected_b64, legibility=score,
                        reason="below_legibility_floor",
                    )
                return None

            # bumper_deinterlace: native-res comb removal BEFORE the upscale
            # (no-op unless the crop combs; the legibility score above is of
            # the raw crop so the floor gate is unchanged).
            if getattr(getattr(self, "config", None), "bumper_deinterlace", False):
                crop = deinterlace_crop(crop)

            # Upscale so the bumper crop is at least ~384px tall (existing behavior).
            if crop.shape[0] < 384:
                scale = max(2, int(np.ceil(384 / max(1, crop.shape[0]))))
                # LINEAR over CUBIC: 3-6x faster and the VLM is insensitive to
                # upscale interpolation (unlike the OCR preprocess paths).
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            _, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            crop_b64 = base64.b64encode(buf).decode('utf-8')
            return crop_b64, score

    def _masked_robot_crop_b64(self, frame: np.ndarray, box, mask=None):
        """Crop the whole SAM-tracked robot (background blacked out via `mask`),
        upscale, and JPEG/base64 encode it for the appearance gallery image.

        This is the image *behind* the appearance signature — the same region
        DINOv2 embeds — so the gallery shows the whole robot, not the bumper band.
        Returns a base64 string, or None when the box is empty.
        """
        with self._stage("loop.crop_encode"):
            x1, y1, x2, y2 = map(int, box)
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            if x2 <= x1 or y2 <= y1:
                return None
            crop = _apply_mask(frame[y1:y2, x1:x2], mask)
            if crop.size == 0:
                return None
            if crop.shape[0] < 192:
                scale = max(2, int(np.ceil(192 / max(1, crop.shape[0]))))
                # LINEAR over CUBIC: runs per detection per frame; display-only image.
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return None
            return base64.b64encode(buf).decode('utf-8')

    def _select_unified_detector(self, view_name: Optional[str] = None):
        """Return ``(model, schema, imgsz)`` when a unified 5-class detector
        should serve ``view_name`` in a single forward pass, else ``(None, None, None)``.

        Option C hybrid routing:
        - non-main (corner) views prefer ``self.corner_model`` (RT-DETR-l @ 1024px)
          when loaded with a unified 5-class schema.
        - ``main`` (or unspecified view) uses ``self.model`` when it is shared
          with ``self.bumper_model`` and has a unified 5-class schema.
        """
        # camera_segments: routing follows the physical camera ("main~1" is main).
        if view_name is not None and not _is_main_cam(view_name):
            cm = getattr(self, "corner_model", None)
            cs = getattr(self, "corner_det_schema", None)
            if cm is not None and cs is not None and cs.is_unified:
                return cm, cs, getattr(self, "corner_det_imgsz", None)
        bm = getattr(self, "bumper_model", None)
        ds = getattr(self, "det_schema", None)
        if bm is not None and bm is getattr(self, "model", None) and ds is not None and ds.is_unified:
            return bm, ds, getattr(self, "main_det_imgsz", None)
        return None, None, None

    def _detect_whole_robots(self, frame: np.ndarray, with_balls: bool = False,
                             conf_out: Optional[dict] = None):
        """Run YOLO model on the frame, select only the whole-robot class, and
        filter out boxes that exceed ROBOT_FILL_MAX_BOX_FRAC. With
        ``with_balls``, also return the fuel-ball boxes from the same pass
        (motion-attribution exclusions). ``conf_out`` (payload only): when a
        dict, each returned whole-robot box (the exact tuple) maps to its YOLO
        box confidence (max on a duplicate box)."""
        if not ROBOT_FILL_ENABLED:
            return ([], []) if with_balls else []
        results = _predict_det(
            self.model, frame, conf=ROBOT_FILL_CONF,
            imgsz=getattr(self, "main_det_imgsz", None),
        )
        dets = sv.Detections.from_ultralytics(results)

        max_frac = (ROBOT_FILL_MAX_BOX_FRAC_CLOSE
                    if self.config.det_frac_backstop == "uncalibrated"
                    else ROBOT_FILL_MAX_BOX_FRAC)
        schema = getattr(self, "det_schema", None)
        fuel_cls = (schema.fuel_class
                    if schema is not None and schema.fuel_class is not None
                    else 0)
        valid_boxes = []
        ball_boxes = []
        for i in range(len(dets)):
            cid = int(dets.class_id[i])
            box = tuple(float(v) for v in dets.xyxy[i])
            if cid == self.whole_robot_class_id:
                if not box_exceeds_frac(box, frame.shape, max_frac):
                    valid_boxes.append(box)
                    if conf_out is not None and dets.confidence is not None:
                        c = float(dets.confidence[i])
                        conf_out[box] = max(c, conf_out.get(box, c))
            elif with_balls and cid == fuel_cls:
                ball_boxes.append(box)
        return (valid_boxes, ball_boxes) if with_balls else valid_boxes

    def _robot_seed_candidates(self, frame: np.ndarray, conf: float = 0.4,
                               motion_grays=None, blobs_allowed: bool = False,
                               zone_probe=None, corrob_floor: float = 0.0,
                               with_corrob_band: bool = False,
                               conf_out: Optional[dict] = None,
                               view_name: Optional[str] = None):
        """Shared SAM seeding/re-prompt detection cascade on a full-res view
        frame (already top-cropped): bumper detections — admitted by shape OR
        by whole-robot corroboration — expanded to robot boxes, merged with
        whole-robot gap fills, person candidates vetoed.

        ``motion_grays``: optional (prev_gray, cur_gray) pair in this frame's
        pixel space, enabling the motion knobs. Motion is attributed before
        it is trusted: person and ball detections are zeroed from the diff,
        so a ref walking past the bump (or balls rolling under a misread)
        cannot back a candidate. ``blobs_allowed`` gates the diff-blob
        candidate source (early-match window; the caller knows the clock).

        ``zone_probe(box)->bool``: optional predicate in this frame's pixel
        space; when it (or ``motion_probe``) admits a sub-conf box, that box
        rides the SUBORDINATE (strong=False) motion tier. Used for the
        starting-zone seed prior (boxes whose ground contact projects into a
        legal opening starting band).

        ``corrob_floor``: when > 0, the detector runs down to this
        confidence floor (below ``det_conf_floor`` if lower) and detections
        in [corrob_floor, conf) that neither the motion nor zone probe
        admitted are captured separately as a corroborate-only band —
        presence evidence that can never seed/match/evict. Returned only
        when ``with_corrob_band`` is True (as a second return value); 0
        (the default) produces an empty band and leaves behavior unchanged.

        ``conf_out`` (payload only, never read here): when a dict, it is
        filled with {box tuple: detector confidence} for every bumper-derived
        robot box (the bumper YOLO box confidence) and every whole-robot box
        (the robot YOLO box confidence) this call produced. Returned boxes
        are those exact tuples, so callers look a candidate's confidence up
        by its box; a box with no entry (motion blob, or a union_extent box)
        has no detector confidence.

        Returns [(box_xyxy, color, strong)] in the input frame's pixel
        coords, in strict priority order: strong YOLO evidence first
        (bumpers at/above conf + whole-robot fills), then the motion tier
        (low-conf movers, diff blobs) deduped against it. ``strong=False``
        entries are fallback hints — callers must never let them displace a
        strong candidate from a seat. Field filtering and any coordinate
        scaling are the caller's concern (they differ between the
        prompt-seeding and re-prompt paths).
        """
        u_model, u_schema, u_imgsz = self._select_unified_detector(view_name)
        unified_bumpers = None
        unified_wholes = None
        if u_model is not None:
            want_probe = self.config.motion_gated_conf
            # Compute the lowest confidence needed across bumper + whole-robot
            # outputs so one forward pass serves both tiers. Include a 0.25
            # floor so spanning full-bumper boxes slightly below `conf` can
            # still coalesce two high-conf split bumper faces (without ever
            # promoting standalone sub-conf boxes).
            gated_hint = (
                (motion_grays is not None and want_probe)
                or zone_probe is not None
            )
            u_bumper_floor = (
                min(conf, self.config.det_conf_floor) if gated_hint else conf
            )
            if corrob_floor > 0:
                u_bumper_floor = min(u_bumper_floor, corrob_floor)
            u_min_conf = min(
                u_bumper_floor,
                0.25,
                ROBOT_FILL_CONF if ROBOT_FILL_ENABLED else u_bumper_floor,
            )
            u_res = _predict_det(u_model, frame, conf=u_min_conf, imgsz=u_imgsz)
            u_dets = sv.Detections.from_ultralytics(u_res)
            u_bump_raw, u_whole_raw, ball_boxes, _u_hubs = u_schema.split_unified(u_dets)
            # Coalesce split L-shaped bumper faces covered by one spanning bumper
            # BEFORE filtering to `u_bumper_floor`, so a spanning box inherits
            # max(child_conf) while standalone sub-floor boxes remain filtered.
            u_bump_coal = coalesce_spanning_bumpers(u_bump_raw)
            unified_bumpers = [
                d for d in u_bump_coal if d[2] >= u_bumper_floor
            ]
            whole_boxes = []
            unified_wholes = []
            low_conf_wholes = []
            if ROBOT_FILL_ENABLED:
                max_frac = (
                    ROBOT_FILL_MAX_BOX_FRAC_CLOSE
                    if self.config.det_frac_backstop == "uncalibrated"
                    else ROBOT_FILL_MAX_BOX_FRAC
                )
                whole_floor = (
                    min(ROBOT_FILL_CONF, self.config.det_conf_floor)
                    if gated_hint else ROBOT_FILL_CONF
                )
                bump_boxes_for_veto = [b for b, _col, _cf in unified_bumpers]
                for box, wconf in u_whole_raw:
                    if wconf < whole_floor:
                        continue
                    if box_exceeds_frac(box, frame.shape, max_frac):
                        continue
                    if is_fuel_ball_robot_fp(frame, box, ball_boxes, bump_boxes_for_veto):
                        continue
                    if wconf >= ROBOT_FILL_CONF:
                        whole_boxes.append(box)
                        unified_wholes.append((box, wconf))
                        if conf_out is not None:
                            conf_out[box] = max(wconf, conf_out.get(box, wconf))
                    else:
                        low_conf_wholes.append((box, wconf))
        else:
            low_conf_wholes = []
            if conf_out is None:
                whole_boxes, ball_boxes = self._detect_whole_robots(frame, with_balls=True)
            else:
                whole_boxes, ball_boxes = self._detect_whole_robots(
                    frame, with_balls=True, conf_out=conf_out)
        person_res = self.person_model(
            frame, classes=[0], conf=DET_CONF_THRESHOLD, verbose=False
        )[0]
        person_dets = sv.Detections.from_ultralytics(person_res)
        person_boxes = [
            tuple(person_dets.xyxy[i]) for i in range(len(person_dets))
        ]

        motion_probe = None
        motion_boxes = None
        want_probe = self.config.motion_gated_conf
        want_blobs = self.config.motion_seed_blobs and blobs_allowed
        if motion_grays is not None and (want_probe or want_blobs):
            prev_gray, cur_gray = motion_grays
            if (prev_gray is not None and cur_gray is not None
                    and prev_gray.shape == cur_gray.shape):
                exclude = list(person_boxes) + list(ball_boxes)
                diff = motion_diff(prev_gray, cur_gray, exclude)
                if want_probe:
                    def motion_probe(box, _d=diff,
                                     _t=self.config.motion_energy_thresh):
                        return diff_box_energy(_d, box) >= _t
                if want_blobs:
                    motion_boxes = motion_blob_boxes(
                        prev_gray, cur_gray, exclude_boxes=exclude)

        strong_bumpers = []
        motion_bumpers = []
        corrob_bumpers = []
        if unified_bumpers is not None or self.bumper_model is not None:
            # Motion-gated low-conf admission: with a motion probe available,
            # detect down to det_conf_floor; the sub-conf band survives only
            # where pixels actually moved — and only as the SUBORDINATE tier.
            gated = motion_probe is not None or zone_probe is not None
            run_conf = min(conf, self.config.det_conf_floor) if gated else conf
            if corrob_floor > 0:
                run_conf = min(run_conf, corrob_floor)
            if unified_bumpers is not None:
                robots = [d for d in unified_bumpers if d[2] >= run_conf]
            else:
                res = self.bumper_model(frame, conf=run_conf, verbose=False)[0]
                robots, _balls, _hubs = self.det_schema.split(
                    sv.Detections.from_ultralytics(res)
                )

            def _admit_probe(box, _m=motion_probe, _z=zone_probe):
                return bool((_m is not None and _m(box))
                            or (_z is not None and _z(box)))
            strong_dets, motion_dets = partition_low_conf_movers(
                robots, conf, _admit_probe if gated else None)

            def _expand(dets):
                out = []
                for box, color, _confidence in dets:
                    if not bumper_admissible(box, whole_boxes):
                        continue
                    robot_box = expand_bumper_to_robot(
                        box, frame.shape, ROBOT_BOX_FROM_BUMPER_FACTOR)
                    if conf_out is not None:
                        c = float(_confidence)
                        conf_out[robot_box] = max(c, conf_out.get(robot_box, c))
                    out.append((robot_box, color))
                return out

            if unified_wholes is not None:
                # Unified 5-class path: coalesce same-color bumper faces that sit
                # inside one covering whole-robot box into that single robot box
                # (exact robot extent, no split-face double tracks); expand any
                # remaining unanchored bumpers normally.
                anchored, rem_strong, whole_boxes = anchor_bumpers_to_whole_robots(
                    strong_dets, unified_wholes
                )
                anchored_pairs = []
                for abox, acol, acf in anchored:
                    if conf_out is not None:
                        conf_out[abox] = max(acf, conf_out.get(abox, acf))
                    anchored_pairs.append((abox, acol, acf))
                rem_expanded = []
                for box, color, bconf in rem_strong:
                    if not bumper_admissible(box, [wb for wb, _ in unified_wholes]):
                        continue
                    robot_box = expand_bumper_to_robot(
                        box, frame.shape, ROBOT_BOX_FROM_BUMPER_FACTOR)
                    if conf_out is not None:
                        c = float(bconf)
                        conf_out[robot_box] = max(c, conf_out.get(robot_box, c))
                    rem_expanded.append((robot_box, color, float(bconf)))
                combined_strong = sorted(
                    anchored_pairs + rem_expanded, key=lambda x: x[2], reverse=True
                )
                strong_bumpers = [(b, c) for b, c, _cf in combined_strong]
            else:
                strong_bumpers = _expand(strong_dets)
            motion_bumpers = _expand(motion_dets)
            corrob_dets = []
            if corrob_floor > 0:
                # Exclude detections already promoted to the strong/motion
                # tiers, keyed by box VALUE (not object identity):
                # partition_low_conf_movers rebuilds fresh tuples, so
                # id(d) never matches across strong_dets/motion_dets and
                # robots. The later dedupe_against(corrob_bumpers, ...)
                # still handles expanded-box overlap, but this keeps the
                # exclusion set doing real, direct work.
                _key = lambda d: tuple(round(float(v), 3) for v in d[0])
                taken = {_key(d) for d in strong_dets} | {_key(d) for d in motion_dets}
                corrob_dets = [d for d in robots
                               if _key(d) not in taken and d[2] >= corrob_floor]
            corrob_bumpers = _expand(corrob_dets)
            # Cross-class double-reads of one blurred bumper (per-class NMS)
            # must not inflate corrob-band presence-evidence count either;
            # mirror the strong-tier dedupe (dedupe_against(..., tiered)
            # below won't catch these since neither box is in `tiered`).
            corrob_bumpers = dedupe_seed_robots(corrob_bumpers, ROBOT_FILL_IOS)
        # Cross-class double-reads of one blurred bumper (per-class NMS)
        # must not seed duplicate objects.
        strong_bumpers = dedupe_seed_robots(strong_bumpers, ROBOT_FILL_IOS)
        # YOLO tier: strong bumpers + whole-robot fills (deduped so NMS-free
        # RT-DETR corner models cannot emit overlapping whole-robot boxes).
        merged = dedupe_seed_robots(
            merge_robot_detections(
                strong_bumpers, whole_boxes, ROBOT_FILL_IOS,
                union_extent=self.config.seed_union_extent),
            ROBOT_FILL_IOS,
        )
        tiered = [(box, color, True) for box, color in merged]
        # Motion tier (STRICTLY subordinate): low-conf movers, then diff
        # blobs — each deduped against everything the YOLO tier produced,
        # with the YOLO boxes INFLATED first: a hint adjacent to a tracked
        # robot is usually its own spillover (ejected balls, blur trail),
        # not a new robot (qm11: a second box seeded beside 3181 and two
        # slots fought over one robot). These are hints for when YOLO has
        # nothing for a slot, never competitors for a seat YOLO can fill.
        yolo_boxes = [box for box, _c in merged]
        motion_tier = dedupe_seed_robots(
            dedupe_against(motion_bumpers, yolo_boxes,
                           MOTION_TIER_DEDUP_IOS, inflate=MOTION_TIER_INFLATE),
            ROBOT_FILL_IOS)
        if low_conf_wholes and (motion_probe is not None or zone_probe is not None):
            admitted_wholes = []
            for wbox, wconf in sorted(low_conf_wholes, key=lambda x: x[1], reverse=True):
                try:
                    ok_m = motion_probe is not None and bool(motion_probe(wbox))
                except Exception:
                    ok_m = False
                try:
                    ok_z = zone_probe is not None and bool(zone_probe(wbox))
                except Exception:
                    ok_z = False
                if ok_m or ok_z:
                    if conf_out is not None:
                        conf_out[wbox] = max(wconf, conf_out.get(wbox, wconf))
                    admitted_wholes.append((wbox, "unknown"))
            if admitted_wholes:
                covered_w = yolo_boxes + [box for box, _c in motion_tier]
                motion_tier += dedupe_seed_robots(
                    dedupe_against(admitted_wholes, covered_w,
                                   MOTION_TIER_DEDUP_IOS, inflate=MOTION_TIER_INFLATE),
                    ROBOT_FILL_IOS)
        if motion_boxes:
            covered = yolo_boxes + [box for box, _c in motion_tier]
            motion_tier += dedupe_against(
                [(mb, "unknown") for mb in motion_boxes], covered,
                MOTION_TIER_DEDUP_IOS, inflate=MOTION_TIER_INFLATE)
        tiered += [(box, color, False) for box, color in motion_tier]
        # Corroborate-only band: sub-seed-confidence detections the motion/
        # zone probes did not already admit into `tiered`. Deduped against
        # the final tier list so a strong (or motion) candidate is never
        # shadowed by its own weaker corrob-band echo. These boxes skip the
        # pile/person vetoes below: they cast no seeds, and vetoing presence
        # evidence recreates the false-absence problem the band exists to
        # prevent.
        corrob_band = dedupe_against(
            corrob_bumpers, [box for box, _c, _s in tiered],
            MOTION_TIER_DEDUP_IOS, inflate=MOTION_TIER_INFLATE)
        # Ball-pile veto: the whole-robot class fires on dense ball piles;
        # a colorless candidate mostly covered by ball detections is not a
        # robot (bumper-colored candidates are exempt — robots carry balls).
        tiered = reject_ball_pile_candidates(
            tiered, ball_boxes, BALL_PILE_COVERAGE)
        result = reject_person_candidates(
            tiered, person_boxes, PERSON_ROBOT_REJECT_COVERAGE
        )
        if with_corrob_band:
            return result, corrob_band
        return result

    def _make_start_zone_probe(self, view, top_crop_px, elapsed_s):
        """zone_probe(box)->bool for _robot_seed_candidates: True when the
        box's ground contact projects inside a starting band, only while the
        opening window is open. Boxes are in the view's top-cropped space."""
        if (not self.config.start_zone_seed
                or elapsed_s > self.config.start_zone_window_s
                or view.calibration is None or self.field_model is None):
            return None
        zones = start_zones(
            (self.field_model.length_m, self.field_model.width_m),
            self.config.start_zone_depth_m)

        off = self.config.ground_center_offset_m

        def _probe(box):
            uv = ((box[0] + box[2]) / 2.0, box[3] + top_crop_px)
            xy = push_from_camera(
                view.calibration, view.calibration.image_to_field(uv), off)
            return xy is not None and point_in_zones(xy, zones)
        return _probe

    def make_frame_detect_fn(self, view, view_plan, export_scale, y_off):
        """Per-frame detector for the selective-mask-propagation path (Task 5).

        Sibling of ``make_detect_fn`` for ``track_selective``: instead of
        seeking/decoding the source video, it reads the ALREADY-EXPORTED view
        JPEG and runs the SAME detection cascade / field-filter / per-half
        roster cap, returning firm robot boxes in EXPORT coords — exactly the
        ``fn(local_idx, frame_path) -> [(box_xyxy_export, color, None,
        det_conf), ...]`` contract the image-space TBD tracker consumes (the
        3rd slot is the appearance embedding, filled later by the embed fn;
        ``det_conf`` is payload only).

        The cascade runs directly on the export-scale JPEG, so its boxes are
        already in export coords. They are unscaled to full-res view coords
        (``x / scale``, ``y / scale + y_off`` — the exact inverse of the export
        transform, matching evidence_build) ONLY to drive
        ``filter_field_robot_boxes`` and ``select_gap_fills``, which gate on
        full-res geometry/calibration; the ORIGINAL export boxes of the
        survivors are returned (index pairing preserved). The corroborate-only
        tier is dropped — TBD wants firm boxes, not presence hints — and the
        motion/zone subordinate tiers are off (the export JPEG carries no motion
        pair, and those probes are full-res-calibrated), so ``select_gap_fills``
        is structurally preserved but inert here.

        ``track_selective``'s Phase A swallows per-call exceptions silently
        (``dets = []``), so this closure carries its own first-error-only
        warning for observability.
        """
        err_state = {"warned": False}
        prev_state = {"idx": None, "gray": None}

        def detect_frame_fn(local_idx, frame_path):
            try:
                if local_idx is None or local_idx >= len(view_plan.source_frames):
                    return []
                source_frame = view_plan.source_frames[local_idx]
                img = cv2.imread(frame_path)
                if img is None:
                    return []
                # Payload: per-box detector confidence (never read by TBD).
                det_confs: dict = {}
                seed_kwargs = {"conf_out": det_confs}
                if not _is_main_cam(view):
                    seed_kwargs["view_name"] = view.name
                if getattr(self.config, "motion_gated_conf", False):
                    cur_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if (prev_state["idx"] is not None
                            and local_idx == prev_state["idx"] + 1
                            and prev_state["gray"] is not None
                            and prev_state["gray"].shape == cur_gray.shape):
                        seed_kwargs["motion_grays"] = (prev_state["gray"], cur_gray)
                    prev_state["idx"] = local_idx
                    prev_state["gray"] = cur_gray
                merged = self._robot_seed_candidates(img, **seed_kwargs)
                export_h, export_w = img.shape[:2]
                # Reconstruct the full-res (non-top-cropped) view frame shape the
                # field filter expects for its box-fraction backstop: export ->
                # top-cropped full-res is /scale, then the excluded top-crop rows
                # (y_off) are added back.
                cropped_full_h = int(round(export_h / export_scale))
                full_w = int(round(export_w / export_scale))
                full_h = cropped_full_h + y_off
                full_boxes = [
                    (b[0] / export_scale, b[1] / export_scale + y_off,
                     b[2] / export_scale, b[3] / export_scale + y_off)
                    for b, _c, _strong in merged
                ]
                keep = filter_field_robot_boxes(
                    full_boxes,
                    view.calibration,
                    self.field_dims,
                    frame_shape=(full_h, full_w, 3),
                    frac_backstop=self.config.det_frac_backstop,
                    ground_offset_m=self.config.ground_center_offset_m,
                )
                # Per-half roster cap, identical to make_detect_fn: strong
                # candidates always ride; the subordinate (motion) tier — empty
                # here — would share the per-alliance quota AFTER strongs.
                strong_halves = []
                motion_entries = []   # (candidate_idx, half)
                for idx in keep:
                    _box, _color, strong = merged[idx]
                    fb = full_boxes[idx]
                    uv = ((fb[0] + fb[2]) / 2.0, fb[3])
                    xy = push_from_camera(
                        view.calibration, view.calibration.image_to_field(uv),
                        self.config.ground_center_offset_m)
                    half = None
                    if xy is not None and self.field_model is not None:
                        half = self.field_model.alliance_side(xy)
                    if strong:
                        if half is not None:
                            strong_halves.append(half)
                    else:
                        motion_entries.append((idx, half))
                kept_motion = set(
                    motion_entries[i][0]
                    for i in select_gap_fills(
                        strong_halves,
                        [h for _i, h in motion_entries],
                        max_per_half=3,
                        by_territory=self.config.alliance_by_territory))
                survivors = [idx for idx in keep
                             if merged[idx][2] or idx in kept_motion]
                # EXPORT-coord boxes straight through to the TBD tracker, as
                # (box, color, emb=None, det_conf): det_conf is the YOLO box
                # confidence behind the box (None when it has none) — payload
                # only, carried onto the TBD evidence.
                out = [(tuple(merged[idx][0]), merged[idx][1], None,
                        det_confs.get(tuple(merged[idx][0])))
                       for idx in survivors]
                # Telemetry archive mirrors make_detect_fn: full-res boxes,
                # corrob_only False (no corrob band here).
                try:
                    self.detection_archive.record(
                        view.name, local_idx, source_frame,
                        [(full_boxes[idx], merged[idx][1], False)
                         for idx in survivors])
                except Exception:
                    pass  # telemetry must never break detection
                return out
            except Exception as e:
                # Phase A silences per-call errors; surface the first once.
                if not err_state["warned"]:
                    err_state["warned"] = True
                    print(f"  [selective] detect_fn error view={view.name} "
                          f"idx={local_idx}: {e}")
                return []

        return detect_frame_fn

    def make_embed_frame_fn(self):
        """Per-frame crop embedder for the selective TBD appearance term.

        Returns ``fn(local_idx, frame_path, boxes) -> [vec384|None, ...]``.
        Closes over ``self.robot_embedder`` (loaded with the tracker before
        Phase 2; released with the job's other GPU models). Every failure
        degrades to all-None embeddings for that frame -- the TBD cost then
        falls back to pure expanded-IoU, never aborting the view. First
        error only is logged (Phase A swallows exceptions silently).
        """
        err_state = {"warned": False}

        def embed_frame_fn(local_idx, frame_path, boxes):
            try:
                emb = self.robot_embedder
                if emb is None or not boxes:
                    return [None] * len(boxes)
                img = cv2.imread(frame_path)
                if img is None:
                    return [None] * len(boxes)
                return emb.embed_batch(img, boxes)
            except Exception as e:
                if not err_state["warned"]:
                    err_state["warned"] = True
                    print(f"  [selective] embed_frame_fn error "
                          f"(further errors suppressed): {e}")
                return [None] * len(boxes)

        return embed_frame_fn

    def _build_parallel_view_trackers(self, make_tracker, device: str) -> list:
        """sam3_parallel_views: build the EXTRA SAM3 trackers (one per
        additional concurrently-propagated view) after the primary tracker
        is resident. Returns [] — the sequential path — when the knob caps
        at one view, the device isn't CUDA, free VRAM can't hold another
        predictor + session (web/field/parallel_views.plan_parallel_views),
        or the first extra build fails. Runs on the model-load worker
        thread."""
        from web.field.parallel_views import plan_parallel_views

        n_views = len(getattr(self, "views", None) or [])
        free_bytes = None
        if device == "cuda":
            try:
                import torch
                free_bytes = int(torch.cuda.mem_get_info(0)[0])
            except Exception as e:
                print(f"  [SAM3] parallel views: VRAM probe failed ({e})")
        else:
            n_views = min(n_views, 1)  # never parallel off-GPU
        n, reason = plan_parallel_views(
            n_views, self.config.sam3_parallel_max, free_bytes,
            self.config.sam3_chunk_frames)
        if n < 2:
            print(f"  [SAM3] parallel views: falling back to sequential — {reason}")
            return []
        extras = []
        for _ in range(n - 1):
            try:
                extras.append(make_tracker())
            except Exception as e:
                print(f"  [SAM3] parallel views: extra predictor build failed "
                      f"({type(e).__name__}: {e}); keeping {len(extras) + 1}")
                break
        if not extras:
            print("  [SAM3] parallel views: falling back to sequential — "
                  "no extra predictor could be built")
            return []
        print(f"  [SAM3] parallel views: {len(extras) + 1} predictors resident "
              f"({reason})")
        return extras

    async def _run_view_tracking(self, mask_tracker, view, track_kwargs,
                                 frame_detect_fn, progress_cb, *,
                                 call_lock=None, cuda_stream=None):
        """Run one view's SAM propagation, honoring ``selective_mask_prop``.

        With the knob OFF this is byte-for-byte the historical
        ``await asyncio.to_thread(mask_tracker.track, **track_kwargs)`` call.
        With it ON, ``track_selective`` (per-frame TBD, SAM only inside
        ambiguous windows) runs in its place; ANY failure logs
        ``[selective] FALLBACK`` and falls through to the identical uniform
        ``track`` call, so a bad selective run can never lose a view. Timing
        accrues to ``timings['sam3_tracking']`` for whichever path produced the
        tracks, and the per-view ms/frame line is printed here.

        ``call_lock`` / ``cuda_stream`` are the sam3_parallel_views hooks
        (both None on the sequential path, which then runs exactly as
        above): the lock serialises the shared embedder model across
        concurrently-tracked views, and the stream becomes the worker
        thread's current CUDA stream for the whole propagation.
        """
        def _in_thread(fn, **kwargs):
            if cuda_stream is None:
                return asyncio.to_thread(fn, **kwargs)
            return asyncio.to_thread(call_on_cuda_stream, cuda_stream, fn, **kwargs)

        t0 = time.perf_counter()
        view_tracks = None
        if self.config.selective_mask_prop:
            try:
                cfg = self._selective_config()
                view_tracks = await _in_thread(
                    mask_tracker.track_selective,
                    frames_dir=track_kwargs["frames_dir"],
                    detect_frame_fn=frame_detect_fn,
                    cfg=cfg,
                    progress_cb=progress_cb,
                    should_stop=lambda: self._stopped,
                    embed_frame_fn=(serialized(self.make_embed_frame_fn(), call_lock)
                                    if self.config.selective_app_weight > 0.0
                                    else None),
                )
            except TrackStopped:
                # A user stop is NOT a selective failure: propagate it to the
                # per-view stop handler rather than falling back to a full
                # uniform propagation the user asked to abort.
                raise
            except Exception as e:
                print(f"  [selective] FALLBACK view={view.name}: {e}")
                view_tracks = None
            else:
                # Post-success bookkeeping runs OUTSIDE the try: track_selective
                # has already done the expensive SAM work, so a raise in the
                # stats print / color assignment must surface as a real error
                # rather than trip a spurious [selective] FALLBACK plus a wasted
                # full-uniform re-run of the whole view.
                stats = getattr(mask_tracker, "selective_stats", None) or {}
                frames = stats.get("frames", 0)
                sam_frames = stats.get("sam_frames", 0)
                pct = 100.0 * sam_frames / max(frames, 1)
                print(f"  [selective] view={view.name}: frames={frames} "
                      f"windows={stats.get('windows', 0)} "
                      f"sam_frames={sam_frames} ({pct:.0f}% of uniform) "
                      f"outcomes={stats.get('outcomes', {})} "
                      f"renames={stats.get('renames', 0)} "
                      f"skipped={stats.get('skipped', 0)} "
                      f"episodes={stats.get('episodes', 0)} "
                      f"dropped={stats.get('dropped_windows', 0)}"
                      + (f" trig={stats['triggers']}"
                         if stats.get("triggers") else "")
                      + (f" coast={stats['coast']}"
                         if stats.get("coast") is not None else "")
                      + (f" app={stats['app']}"
                         if stats.get("app") is not None else "")
                      + (f" seg={stats['segmented']}"
                         if stats.get("segmented") is not None else ""))
                # Selective mode never uses the prompt-seed identity space, so
                # REPLACE (not merge) the per-view color dict that was pre-seeded
                # with prompt-order {i+1: color} at ~app.py:6124. Merging only
                # non-None colors would leave a TBD oid whose color is None
                # sitting on a DIFFERENT physical robot's prompt-seed color at
                # the colliding integer key, and evidence_build (~app.py:7024,
                # ``.get(obj_id) or "unknown"``) would then read a confident-but-
                # wrong red/blue instead of "unknown". Keeping the tracker's None
                # values makes those oids read back as "unknown". A fresh dict is
                # assigned — NOT the object_metadata reference captured into
                # track_kwargs at ~app.py:6538 — so the uniform fallback path
                # stays byte-identical.
                obj_colors = getattr(
                    mask_tracker, "selective_obj_colors", None) or {}
                self.tracker_obj_color[view.name] = dict(obj_colors)
        if view_tracks is None:
            view_tracks = await _in_thread(
                mask_tracker.track, **track_kwargs)
        elapsed = time.perf_counter() - t0
        self.timings["sam3_tracking"] = self.timings.get("sam3_tracking", 0.0) + elapsed
        n = len(view_tracks)
        print(f"  [{self.tracker_tag}] View {view.name}: propagated {n} frames "
              f"in {elapsed:.2f}s ({elapsed / max(1, n) * 1000:.1f} ms/frame)")
        return view_tracks

    async def _track_views_parallel(self, track_one_view, trackers, export_pct: float):
        """sam3_parallel_views dispatcher: propagate the camera views
        concurrently, one predictor (+ CUDA stream) per in-flight view.

        ``track_one_view(view_idx, view, tracker, _par)`` is the precompute
        Phase 2 per-view coroutine. Output is merged exactly as the
        sequential loop would leave it: per-view diagnostics are recorded
        into child recorders and absorbed in view order, and the per-view
        result dicts (tracker_raw / tracker_obj_color / _view_mine_info) are
        re-keyed into view order. All started views are awaited before the
        first failure (in view order) re-raises; the extra predictors are
        released on every exit path.
        """
        import torch
        from web.field.parallel_views import (
            ParallelProgress, reorder_view_keys, run_views_concurrently)

        views = list(self.views)
        names = [v.name for v in views]
        trackers = list(trackers)[:max(1, len(views))]
        cuda = torch.cuda.is_available()
        use_streams = bool(self.config.sam3_parallel_streams) and cuda
        streams = [torch.cuda.Stream() if use_streams else None for _ in trackers]
        if cuda:
            # Weights/state built on the default stream must be complete
            # before other streams read them.
            torch.cuda.synchronize()
        lock = threading.RLock()
        progress = ParallelProgress(names, export_pct, 100.0 - export_pct)
        diags = {name: self.identity_diagnostics.spawn_child() for name in names}
        view_dicts = (self.tracker_raw, self.tracker_obj_color, self._view_mine_info)
        pre_keys = [list(d.keys()) for d in view_dicts]
        sum0 = self.timings.get("sam3_tracking", 0.0)
        print(f"  [{self.tracker_tag}] parallel views: {len(trackers)} concurrent "
              f"({len(views)} views, cuda_streams={use_streams})")

        def run_one(view_idx, view, worker):
            tracker, stream = worker
            return track_one_view(view_idx, view, tracker, SimpleNamespace(
                diag=diags[view.name], lock=lock, stream=stream,
                progress=progress))

        t0 = time.perf_counter()
        try:
            await run_views_concurrently(
                list(enumerate(views)), run_one, list(zip(trackers, streams)),
                before_start=self._raise_if_stopped)
        finally:
            for name in names:
                self.identity_diagnostics.absorb(diags[name])
            for d, keys in zip(view_dicts, pre_keys):
                reorder_view_keys(d, names, keys)
            self._sam3_extra_trackers = []
            trackers = streams = None
            wall = time.perf_counter() - t0
            self.timings["sam_views_wall"] = self.timings.get("sam_views_wall", 0.0) + wall
            views_sum = self.timings.get("sam3_tracking", 0.0) - sum0
            print(f"  [{self.tracker_tag}] parallel views: total SAM wall {wall:.2f}s "
                  f"(sum of per-view {views_sum:.2f}s, "
                  f"{views_sum / max(wall, 1e-6):.2f}x overlap)")

    def _start_analysis_prefetch(self, analysis_frames, device: str):
        """stream_analysis: start the SAM-independent loop-work prefetch on a
        worker thread (see web/analysis_prefetch.py) so it runs while the
        views propagate. Returns the prefetcher, or None — always None with
        the knob OFF, which leaves the loop on its unchanged inline path."""
        from web.analysis_prefetch import (
            AnalysisPrefetcher, ocr_frames_for, stream_analysis_plan)

        plan = stream_analysis_plan(
            enabled=bool(getattr(self.config, "stream_analysis", False)),
            use_mask_tracker=bool(self.use_mask_tracker),
            device=device,
            needs_vllm=self._needs_vllm_server(),
            vram_fit=bool(getattr(self, "sam3_max_gpu_frames", 0) > 0),
        )
        for note in plan.notes:
            print(f"  [stream] {note}")
        if not plan.active or not analysis_frames:
            return None

        frames = sorted(analysis_frames)
        video_path = str(self.video_path)

        def read_frames():
            # The loop's decode, verbatim: seek once to the first analysis
            # frame, read forward, keep the analysis frames.
            want = set(frames)
            cap_pf = cv2.VideoCapture(video_path)
            try:
                cap_pf.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
                fpos = frames[0]
                while fpos <= frames[-1]:
                    ok, fr = cap_pf.read()
                    if not ok:
                        break
                    if fpos in want:
                        yield fpos, fr
                    fpos += 1
            finally:
                cap_pf.release()

        setup_gpu = None
        if plan.gpu:
            def setup_gpu():
                # Private instances (same weights, same call kwargs as the
                # loop): the SAM thread's detect_fn is using the job's own
                # person_model concurrently.
                main_m = YOLO(str(MODEL_PATH))
                main_imgsz = getattr(self, "main_det_imgsz", None)
                person_m = YOLO(str(PROJECT_ROOT / "yolo26n.pt"))

                def main_det(overhead):
                    res = _predict_det(
                        main_m, overhead, conf=DET_CONF_THRESHOLD,
                        imgsz=main_imgsz,
                    )
                    return sv.Detections.from_ultralytics(res)

                def person_det(view_frame):
                    res = person_m(view_frame, classes=[0],
                                   conf=DET_CONF_THRESHOLD, verbose=False)[0]
                    d = sv.Detections.from_ultralytics(res)
                    return [tuple(d.xyxy[i]) for i in range(len(d))]
                return main_det, person_det

        pf = AnalysisPrefetcher(
            read_frames,
            overhead_height=self.overhead_height,
            views=([(v.name, v.extract, _view_active_until(v))
                    if _view_active_from(v) is None else
                    (v.name, v.extract, _view_active_until(v), _view_active_from(v))
                    for v in self.views]
                   if plan.gpu else []),
            ocr_frames=ocr_frames_for(frames, OCR_FRAME_INTERVAL),
            ocr_fn=self.ocr_score if plan.ocr else None,
            setup_gpu=setup_gpu,
            should_stop=lambda: self._stopped,
        )
        self._analysis_prefetch = pf
        self._analysis_prefetch_task = asyncio.create_task(
            asyncio.to_thread(pf.run))
        print(f"  [stream] analysis prefetch started over {len(frames)} frames "
              f"(ocr={plan.ocr}, gpu={plan.gpu})")
        return pf

    async def _finish_analysis_prefetch(self) -> None:
        """Stop the prefetch worker, wait for it, fold its stats into
        timings. No-op when stream_analysis never started one."""
        pf = getattr(self, "_analysis_prefetch", None)
        task = getattr(self, "_analysis_prefetch_task", None)
        if pf is None:
            return
        pf.cancel()
        if task is not None:
            try:
                await task
            except Exception as e:
                print(f"  [stream] prefetch task failed: {e}")
        self.timings.update(pf.stats())
        print(f"  [stream] prefetch {pf.frames_done} frames in {pf.wall_s:.1f}s; "
              f"hits={pf.hits} misses={pf.misses}")
        pf.clear()
        self._analysis_prefetch = None
        self._analysis_prefetch_task = None

    def _ray_zone_list(self, view):
        """Inflated user zones for the ray-beyond-contact seed gate, or None
        when it doesn't apply: high cameras (reliable ground contacts), pose-
        free calibrations (no camera center), or ZONE_RAY_GATE_CAM_Z_M=0."""
        if ZONE_RAY_GATE_CAM_Z_M <= 0 or not self.user_seed_zones:
            return None
        cc = getattr(view.calibration, "camera_center", None)
        if cc is None or float(cc[2]) > ZONE_RAY_GATE_CAM_Z_M:
            return None
        return self.user_seed_zones

    @staticmethod
    def _below_robot_tracking_top(view, box, frame_height: int) -> bool:
        if not ROBOT_TRACK_TOP_CROP_ENABLED:
            return True
        frac = (
            getattr(view.calibration, "robot_track_top_crop", 0.0) or 0.0
        )
        if frac <= 0.0:
            return True
        return float(box[3]) >= float(frame_height) * frac

    def _detect_view(self, view, composite_frame, precomputed_dets=None, frame_num=0):
        """Run YOLO + person detection on one camera view; returns
        (paired, person_boxes, person_boxes_all), where ``person_boxes`` are
        field-filtered for occlusion geometry and ``person_boxes_all`` retain
        near-wall people for negative filtering and backward evidence.

        precomputed_dets: an sv.Detections already run on this view's frame (the main
        loop computes robot/ball detections on the main overhead frame for hub/ball/
        annotation, so we reuse them here instead of re-running YOLO on the same crop)."""
        frame = view.extract(composite_frame)
        cal = view.calibration
        u_model, u_schema, u_imgsz = self._select_unified_detector(view.name)
        if precomputed_dets is not None:
            dets = precomputed_dets
        elif u_model is not None:
            results = _predict_det(
                u_model, frame, conf=DET_CONF_THRESHOLD, imgsz=u_imgsz
            )
            dets = sv.Detections.from_ultralytics(results)
        else:
            results = _predict_det(
                self.model, frame, conf=DET_CONF_THRESHOLD,
                imgsz=getattr(self, "main_det_imgsz", None),
            )
            dets = sv.Detections.from_ultralytics(results)
        person_results = self.person_model(
            frame, classes=[0], conf=DET_CONF_THRESHOLD, verbose=False
        )[0]
        pdets = sv.Detections.from_ultralytics(person_results)
        person_boxes_all = [tuple(pdets.xyxy[i]) for i in range(len(pdets))]
        if u_model is not None:
            robots, _u_wholes, _balls, _hubs = u_schema.split_unified(dets)
        elif self.bumper_model is not None:
            bumper_results = self.bumper_model(
                frame, conf=DET_CONF_THRESHOLD, verbose=False
            )[0]
            bumper_dets = sv.Detections.from_ultralytics(bumper_results)
            robots, _balls, _hubs = self.det_schema.split(bumper_dets)
        else:
            robots = [
                (
                    tuple(dets.xyxy[i]),
                    None,
                    (
                        float(dets.confidence[i])
                        if dets.confidence is not None
                        else 1.0
                    ),
                )
                for i in range(len(dets))
                if dets.class_id[i] == 1
            ]
        robots = reject_person_candidates(
            robots, person_boxes_all, PERSON_ROBOT_REJECT_COVERAGE
        )
        robot_boxes = []
        robot_colors = []
        for box, color, _confidence in robots:
            if self.bumper_model is not None and not plausible_bumper_box(box):
                continue
            if not self._below_robot_tracking_top(view, box, frame.shape[0]):
                continue
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            if any(
                mx <= cx <= mx + mw and my <= cy <= my + mh
                for (mx, my, mw, mh) in view.masks
            ):
                continue
            robot_boxes.append(np.asarray(box))
            robot_colors.append(color)
        rejected = []
        field_dets = to_field_detections(
            robot_boxes, cal, self.field_dims, colors=robot_colors,
            frame_shape=frame.shape,
            rejected_out=rejected,
            frac_backstop=self.config.det_frac_backstop,
            ground_offset_m=self.config.ground_center_offset_m,
        )
        # Corner-camera range falloff: attenuate (via det.score, which scales
        # the fusion weight) instead of hard-dropping, so center-field robots
        # keep corner coverage; only the far half (weight 0) is discarded.
        weighted = []
        for det in field_dets:
            w = corner_detection_weight(_cam_of(view), det.pos, self.field_dims)
            if w <= 0.0:
                continue
            det.score = w
            weighted.append(det)
        field_dets = weighted
        if rejected:
            self.hard_neg_logger.maybe_log(
                frame, [d.box for d in field_dets], rejected,
                view_name=view.name, frame_num=frame_num,
            )
        paired = []
        _mf_src = self._clef_mf_enabled()
        for d in field_dets:
            # Defer the JPEG encode: only the top-K candidates the VLM actually
            # dispatches get resolved (see read_fused_bumper_numbers). Bind loop
            # vars via default args to avoid late-binding capture bugs.
            def _enc(_f=frame, _b=d.box, _bm=self.bumper_model is not None):
                cb = self._bumper_crop_b64(_f, _b, enforce_floor=False, box_is_bumper=_bm)
                return cb[0] if cb is not None else None
            paired.append((d, _LazyCrop(
                _enc, src=(frame, d.box, self.bumper_model is not None)
                if _mf_src else None)))
        person_boxes = field_adjacent_persons(person_boxes_all, cal, self.field_dims)
        return paired, person_boxes, person_boxes_all

    def _remaining_rosters(self):
        """(remaining_all, remaining_blue, remaining_red) — match roster minus
        already-confirmed teams. Shared by the main and corner read paths."""
        confirmed = {r.team_number for r in self.robot_tracks.values()
                     if r.team_number_confirmed and r.team_number}
        return (
            [t for t in self.match_teams if t not in confirmed],
            [t for t in self.match_blue_teams if t not in confirmed],
            [t for t in self.match_red_teams if t not in confirmed],
        )

    # ---- team_reader="clef" (Cloudflare Workers AI decision models) ----

    def _get_clef_session(self):
        """This job's cloud-reader session (team_reader="clef": ClefSession from
        the clef_model knob; "jev": JevSession from jev_model /
        jev_tentative_min_p), built on first use. getattr defaults keep
        __new__-built test jobs and legacy configs working."""
        session = getattr(self, "_clef_session", None)
        if session is None:
            cfg = getattr(self, "config", None)
            if getattr(self, "team_reader", "local") == "jev":
                session = jev_reader.JevSession(
                    getattr(cfg, "jev_model", None) or jev_reader.DEFAULT_MODEL,
                    tentative_min_p=getattr(cfg, "jev_tentative_min_p", None))
                self._clef_session = session
                return session
            model = getattr(cfg, "clef_model", None)
            session = clef_reader.ClefSession(
                model or clef_reader.DEFAULT_MODEL,
                same_robot_min=getattr(cfg, "clef_mf_same_robot_min", None))
            session.multiframe = self._clef_mf_enabled()
            self._clef_session = session
        return session

    def _clef_read_kwargs(self, provider: str) -> dict:
        """Extra _vision_read_bumpers kwargs for a clef read: the FULL match
        roster (both alliances) and the job's session. Clef offers all six teams
        plus none/other escapes even when a caller passes roster-minus-confirmed
        lists, so a missing true team can't force a wrong roster pick. Empty for
        every other provider, so vllm/local/deepseek calls are byte-identical.
        team_reader="jev" takes the same kwargs (its JevSession rides in
        ``clef_session``)."""
        if provider not in _CLOUD_READERS:
            return {}
        return {
            "full_roster": {"red": list(getattr(self, "match_red_teams", None) or []),
                            "blue": list(getattr(self, "match_blue_teams", None) or [])},
            "clef_session": self._get_clef_session(),
        }

    def _needs_vllm_server(self) -> bool:
        """Start the vLLM server for the analysis phase only for vllm jobs; a
        clef job (or local/deepseek) never starts it."""
        return bool(getattr(getattr(self, "config", None), "vllm_phase_exclusive", False)
                    and getattr(self, "team_reader", "local") == "vllm")

    def _needs_vllm_ready(self) -> bool:
        """Bring up / verify the vLLM reader before the analysis loop: every
        vllm job, phase-exclusive or not.

        With vllm_phase_exclusive off (a resident reader on a big card, e.g.
        the RunPod pod) ensure_started is a no-op when the job's vlm_model is
        already serving and cold-starts it otherwise; without this the job
        would send its vlm_model payload to whatever model happens to be
        serving (or to nothing). _needs_vllm_server keeps its phase-exclusive
        meaning ("vLLM reclaims the card after tracking") for the stream
        prefetch plan, and the STOPs stay gated on the knob."""
        return getattr(self, "team_reader", "local") == "vllm"

    async def _maybe_warn_clef_unavailable(self) -> None:
        """Surface a latched Clef session (quota exhausted / bad credentials) to
        the UI once, like the vLLM-startup-failure path. Reads keep returning
        error entries with no HTTP; nothing falls back to a GPU model."""
        session = getattr(self, "_clef_session", None)
        if session is None or session.available or getattr(self, "_clef_warned", False):
            return
        self._clef_warned = True
        reason = session.disabled_reason or "unavailable"
        name = getattr(session, "name", "clef")
        status = getattr(self, "vlm_status", None)
        if isinstance(status, dict):
            status["last_error"] = f"{name}: {reason}"
        await self._warn_degraded(
            name,
            f"{getattr(session, 'label', 'Clef')} bumper reader disabled for this job "
            f"({reason}); team-number reads are skipped — no local-model fallback.",
        )

    # ---- read-trigger telemetry (always on) + per-slot read census ----

    def _request_immediate_read(self, ident, reason: str, renew: bool = False) -> None:
        """Raise an immediate-read request on ``ident`` and remember the
        escalation that queued it (the served read's ``trigger``). An
        unstamped re-raise (ambiguity re-arm, roster clear, contradiction)
        of a still-pending request keeps the original reason; ``renew`` (an
        escalation that stamps a new last_immediate_queue_time — a new
        request the in-flight read will not consume) replaces it."""
        reasons = getattr(self, "_immediate_reasons", None)
        if reasons is None:
            reasons = self._immediate_reasons = {}
        iid = getattr(ident, "identity_id", None)
        if renew or not getattr(ident, "needs_immediate_read", False) or iid not in reasons:
            reasons[iid] = reason
        ident.needs_immediate_read = True

    def _count_read_trigger(self, trigger: str, crop_time: Optional[float] = None,
                            dropped: bool = False) -> None:
        """One recorded vlm_read row, by trigger (+ the read-clock span the
        rows cover, for the census rate in the finalize line). ``dropped``:
        a read that returned for an identity evicted mid-flight (no row
        unless read_keep_evicted, which tallies the rows it keeps in
        _read_kept_evicted_counts; reads.total stays the live rows)."""
        attr = "_read_dropped_counts" if dropped else "_read_trigger_counts"
        counts = getattr(self, attr, None)
        if counts is None:
            counts = {}
            setattr(self, attr, counts)
        counts[trigger] = counts.get(trigger, 0) + 1
        if dropped:
            return
        if crop_time is not None:
            span = getattr(self, "_read_clock_span", None)
            self._read_clock_span = ((crop_time, crop_time) if span is None
                                     else (min(span[0], crop_time), max(span[1], crop_time)))

    def _read_trigger_suffix(self) -> str:
        """'; triggers: re_attachment=120, census=300, ...' (most frequent
        first) + the census rate when census reads were made; '' if none."""
        counts = getattr(self, "_read_trigger_counts", None) or {}
        dropped = sum((getattr(self, "_read_dropped_counts", None) or {}).values())
        if not counts and not dropped:
            return ""
        out = "; triggers: " + ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        span = getattr(self, "_read_clock_span", None)
        n_census = counts.get("census", 0)
        if n_census and span is not None and span[1] > span[0]:
            out += (f" (census {n_census / (span[1] - span[0]):.2f}/s over "
                    f"{span[1] - span[0]:.0f}s)")
        if dropped:
            out += f"; {dropped} dropped (identity evicted in flight)"
            kept = sum((getattr(self, "_read_kept_evicted_counts", None) or {}).values())
            if kept:
                out += f", {kept} kept as evidence rows (read_keep_evicted)"
        return out

    def _finalize_read_triggers(self) -> None:
        """Fold per-trigger vlm_read counts into timings (numeric
        ``reads.trigger.<name>`` + ``reads.total``) and a diagnostics gauge;
        print a ``[reads]`` line for non-clef readers (a clef job appends the
        same counts to its ``[clef]`` line). Idempotent; adds nothing when no
        read row was recorded."""
        if getattr(self, "_read_triggers_done", False):
            return
        self._read_triggers_done = True
        counts = dict(getattr(self, "_read_trigger_counts", None) or {})
        if not counts and not getattr(self, "_read_dropped_counts", None):
            return
        timings = getattr(self, "timings", None)
        if isinstance(timings, dict):
            for k, v in counts.items():
                timings[f"reads.trigger.{k}"] = v
            timings["reads.total"] = sum(counts.values())
            dropped = getattr(self, "_read_dropped_counts", None) or {}
            if dropped:
                timings["reads.dropped_evicted"] = sum(dropped.values())
            kept = getattr(self, "_read_kept_evicted_counts", None) or {}
            if kept:
                timings["reads.kept_evicted"] = sum(kept.values())
            span = getattr(self, "_read_clock_span", None)
            if counts.get("census") and span is not None and span[1] > span[0]:
                timings["reads.census_per_s"] = counts["census"] / (span[1] - span[0])
        diags = getattr(self, "identity_diagnostics", None)
        if diags is not None:
            try:
                diags.gauge("read_triggers", counts)
                dropped = getattr(self, "_read_dropped_counts", None)
                if dropped:
                    diags.gauge("read_dropped_evicted", dict(dropped))
                kept = getattr(self, "_read_kept_evicted_counts", None)
                if kept:
                    diags.gauge("read_kept_evicted", dict(kept))
            except Exception:
                pass
        if getattr(self, "_clef_session", None) is None:
            print(f"  [reads] {getattr(self, 'team_reader', 'local')}: "
                  f"{sum(counts.values())} reads{self._read_trigger_suffix()}")

    def _read_census_enabled(self) -> bool:
        """read_census knob (any team_reader). The first call with it on
        prints one line — a GPU-cost warning for the local/vLLM readers."""
        cfg = getattr(self, "config", None)
        on = bool(getattr(cfg, "read_census", False))
        if on and not getattr(self, "_census_warned", False):
            self._census_warned = True
            interval = float(getattr(cfg, "read_census_interval_s", 2.0))
            reader = getattr(self, "team_reader", "local")
            rate = f"~{6.0 / interval:.1f} bumper reads/s (6 slots / {interval:g} s)"
            if reader in _CLOUD_READERS:
                print(f"  [census] read_census ON: {rate} on "
                      f"{'Jev' if reader == 'jev' else 'Clef'}")
            else:
                print(f"  [census] WARNING read_census ON with team_reader={reader}: "
                      f"{rate} of local GPU VLM time")
        return on

    def _census_due(self, ident, current_match_time: float):
        """census_read_decision for a bound identity: its last attempt is the
        newer of its own and its slot's (a birth or rebind does not reset the
        slot's census clock); margin from the slot's named-read tally; the
        failure backoff only with read_census_honor_backoff."""
        slot = ident.active_slot
        last_slot = (getattr(self, "_slot_last_read_attempt", None) or {}).get(slot, -999.0)
        votes = (getattr(self, "_census_slot_votes", None) or {}).get(slot)
        return census_read_decision(
            current_match_time=current_match_time,
            last_attempt_time=max(ident.last_vlm_time, last_slot),
            backoff_until=ident.backoff_until,
            interval_sec=float(getattr(self.config, "read_census_interval_s", 2.0)),
            evidence_margin=slot_evidence_margin(votes),
            honor_backoff=bool(getattr(self.config, "read_census_honor_backoff", False)),
        )

    def _note_slot_read_attempt(self, slot_id, crop_time: float) -> None:
        if slot_id is None:
            return
        att = getattr(self, "_slot_last_read_attempt", None)
        if att is None:
            att = self._slot_last_read_attempt = {}
        att[slot_id] = max(att.get(slot_id, -999.0), crop_time)

    # --- bumper_color_read (web/field/bumper_colour.py) ---------------------
    def _bumper_colour_mode(self) -> str:
        cfg = getattr(self, "config", None)
        mode = getattr(cfg, "bumper_color_read", "off") if cfg is not None else "off"
        return mode if mode in ("override", "strict") else "off"

    def _bumper_colour_thresholds(self):
        """HSV windows for the read (job knobs bumper_color_*; blue window
        widened by default for teal / dark-navy bumpers, Nov 20 2026)."""
        from web.field.bumper_colour import thresholds_from_config
        return thresholds_from_config(getattr(self, "config", None))

    def _bumper_colour_main_view(self, frame_num: Optional[int] = None):
        """The main view (``frame_num`` given + main split by camera_segments: the
        main slice active at that frame, None in a gap)."""
        if frame_num is not None and getattr(self, "_main_sliced", False):
            return self._main_view_at(frame_num)
        return next((v for v in (getattr(self, "views", None) or [])
                     if v.name == "main"), None)

    def _build_bumper_colour_background(self, n_frames: int = 40, view=None,
                                        frame_range=None):
        """Blocking: decode ~n_frames main-view frames sampled evenly across the
        processed range (own VideoCapture, so the job's `cap` position is not
        disturbed) and build the static red/blue background mask. Returns
        (mask_or_None, n_decoded, seconds). ``view`` / ``frame_range``
        (camera_segments): one main slice over its own window."""
        from web.field.bumper_colour import build_background
        t0 = time.perf_counter()
        if view is None:
            view = self._bumper_colour_main_view()
        ranges = list(getattr(self, "processing_ranges", None) or [])
        if view is None or not ranges:
            return None, 0, time.perf_counter() - t0
        lo = min(int(r[0]) for r in ranges)
        hi = max(int(r[1]) for r in ranges)
        if frame_range is not None:
            lo, hi = max(lo, int(frame_range[0])), min(hi, int(frame_range[1]))
            if hi < lo:
                return None, 0, time.perf_counter() - t0
        idxs = sorted({int(round(v)) for v in np.linspace(lo, hi, n_frames)})
        x, y, w, h = view.crop
        frames = []
        cap_bg = cv2.VideoCapture(str(self.video_path))
        try:
            for f in idxs:
                cap_bg.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, im = cap_bg.read()
                if ok and im is not None:
                    frames.append(im[y:y + h, x:x + w].copy())
        finally:
            cap_bg.release()
        mask = build_background(frames, self._bumper_colour_thresholds())
        return mask, len(frames), time.perf_counter() - t0

    async def _setup_bumper_colour_read(self) -> None:
        """Once per job, before the early seed update: background mask + stats.
        A failure disables the read for this job (pipeline colours untouched)."""
        from web.field.bumper_colour import BumperColourStats
        self._bc_bg = None
        self._bc_bg_by_view = None
        self._bc_ready = False
        self._bc_stats = BumperColourStats()
        mode = self._bumper_colour_mode()
        if mode == "off":
            return
        view = self._bumper_colour_main_view()
        if view is None or view.calibration is None:
            await self._warn_degraded(
                "bumper_color_read",
                f"bumper_color_read={mode} needs a calibrated main view; read disabled.")
            return
        if getattr(self, "_main_sliced", False):
            # camera_segments split main: one background per main slice (the
            # static red/blue pixels move with the framing), picked by frame.
            await self._setup_bumper_colour_read_sliced(mode)
            return
        try:
            mask, n, secs = await asyncio.to_thread(
                self._build_bumper_colour_background)
        except Exception as e:
            await self._warn_degraded(
                "bumper_color_read",
                f"bumper colour background build failed ({e}); read disabled.")
            return
        if self.timings is not None:
            self.timings["bumper_colour.bg_build"] = round(secs, 2)
        if mask is None:
            await self._warn_degraded(
                "bumper_color_read",
                "bumper colour background: no frames decoded; read disabled.")
            return
        self._bc_bg = mask
        self._bc_ready = True
        print(f"  [bumper-colour] mode={mode}: background from {n} frames in "
              f"{secs:.1f}s ({int(mask.sum())} static red/blue px masked) "
              f"hsv={self._bumper_colour_thresholds()}")

    async def _setup_bumper_colour_read_sliced(self, mode: str) -> None:
        """camera_segments: ``_setup_bumper_colour_read`` with main split into
        slices — a background mask per main slice over its own window
        (``_bc_bg_by_view``). A slice whose build fails reads with no
        background mask (the read itself still runs)."""
        t0 = time.perf_counter()
        by_view, total = {}, 0
        for v in [v for v in self.views if _is_main_cam(v)]:
            frm, until = _view_active_from(v), _view_active_until(v)
            rng = (frm if frm is not None else 0,
                   (until - 1) if until is not None else 10 ** 12)
            try:
                mask, n, _secs = await asyncio.to_thread(
                    self._build_bumper_colour_background, 40, v, rng)
            except Exception as e:
                print(f"  [bumper-colour] {v.name}: background build failed ({e})")
                mask, n = None, 0
            by_view[v.name] = mask
            total += n
        secs = time.perf_counter() - t0
        if self.timings is not None:
            self.timings["bumper_colour.bg_build"] = round(secs, 2)
        if total == 0:
            await self._warn_degraded(
                "bumper_color_read",
                "bumper colour background: no frames decoded; read disabled.")
            return
        self._bc_bg_by_view = by_view
        self._bc_ready = True
        print(f"  [bumper-colour] mode={mode}: per-main-slice backgrounds "
              f"{ {k: (int(m.sum()) if m is not None else None) for k, m in by_view.items()} } "
              f"from {total} frames in {secs:.1f}s")

    def _apply_bumper_colour_read(self, detections, composite_frame,
                                  early: bool = False,
                                  frame_num: Optional[int] = None) -> None:
        """Re-read main-backed detections' colour from this frame's main view
        (mutates the FieldDetection objects in place, so the fused observation,
        tracker input, frame evidence and trace all see it). No-op when off.
        ``frame_num``: picks the main slice (and its background) when
        camera_segments split main; no main slice active -> no read."""
        if not getattr(self, "_bc_ready", False) or composite_frame is None:
            return
        from web.field.bumper_colour import DEFAULT_OFFSET_M, apply_bumper_colour
        view = self._bumper_colour_main_view(frame_num)
        if view is None:
            return
        by_view = getattr(self, "_bc_bg_by_view", None)
        bg = by_view.get(view.name) if by_view is not None else self._bc_bg
        x, y, w, h = view.crop
        main_bgr = composite_frame[y:y + h, x:x + w]   # view, no copy
        # pos is already pushed by ground_center_offset_m (main-backed fused
        # pos = main geometry), so only the remainder is applied here.
        offset = max(0.0, DEFAULT_OFFSET_M
                     - float(getattr(self.config, "ground_center_offset_m", 0.0) or 0.0))
        stats = self._bc_stats
        n_before = stats.c["reads"]
        apply_bumper_colour(self._bumper_colour_mode(), detections, main_bgr,
                            view.calibration, bg, offset, stats=stats,
                            th=self._bumper_colour_thresholds())
        if early:
            stats.c["early_reads"] += stats.c["reads"] - n_before

    def _finalize_bumper_colour_stats(self) -> None:
        """One summary line + flat timings keys for the bumper colour read."""
        stats = getattr(self, "_bc_stats", None)
        if (stats is None or not getattr(self, "_bc_ready", False)
                or getattr(self, "_bc_done", False)):
            return
        self._bc_done = True
        c = stats.as_dict()
        timings = getattr(self, "timings", None)
        if isinstance(timings, dict):
            for k, v in c.items():
                timings[f"bumper_colour.{k}"] = v
        n = max(1, c["reads"])
        print(f"  [bumper-colour] mode={self._bumper_colour_mode()} reads={c['reads']} "
              f"decided={c['red'] + c['blue']} ({(c['red'] + c['blue']) / n * 100:.0f}%: "
              f"red {c['red']} blue {c['blue']}) undecided={c['undecided']} | "
              f"agree={c['agree']} flipped={c['flipped']} "
              f"unknown->known={c['unknown_to_known']} cleared(strict)={c['cleared']}"
              f" | {self._loop_stage_s.get('loop.bumper_colour', 0.0):.1f}s in loop")

    def _finalize_clef_usage(self) -> None:
        """Fold Clef request/token/cost counters into timings + diagnostics and
        print one summary line (with the per-trigger read counts). Idempotent.
        For non-clef jobs only the read-trigger fold runs (its own line)."""
        self._finalize_read_triggers()
        session = getattr(self, "_clef_session", None)
        if session is None or getattr(self, "_clef_usage_done", False):
            return
        self._clef_usage_done = True
        st = session.stats()
        # "clef." / "jev." keys (and gauge) by the session's reader name.
        _n = getattr(session, "name", "clef")
        timings = getattr(self, "timings", None)
        if isinstance(timings, dict):
            # Numeric only: the end-of-job pass rounds every timings value to
            # 2 dp, so cost is kept in cents (full precision in the gauge).
            timings[f"{_n}.requests"] = st["requests"]
            timings[f"{_n}.input_tokens"] = st["input_tokens"]
            timings[f"{_n}.cost_cents"] = st["cost_usd"] * 100.0
            timings[f"{_n}.errors"] = st["errors"]
            timings[f"{_n}.quota_errors"] = st["quota_errors"]
            timings[f"{_n}.latency_p50_s"] = st["latency_p50_s"] or 0.0
            if self._clef_mf_enabled():
                timings["clef.mf_reads"] = st["mf_reads"]
                timings["clef.mf_images"] = st["mf_images"]
                timings["clef.inconsistent"] = st["inconsistent"]
                timings["clef.mf_single_fallbacks"] = (
                    getattr(self, "_mf_counts", None) or {}).get("single", 0)
        diags = getattr(self, "identity_diagnostics", None)
        if diags is not None:
            try:
                diags.gauge(f"{_n}_usage", st)
                buf = getattr(self, "_crop_buffer", None)
                if buf is not None:
                    diags.gauge("clef_mf_buffer", {
                        **buf.stats(), **(getattr(self, "_mf_counts", None) or {})})
            except Exception:
                pass
        print(f"  {session.summary_line()}{self._read_trigger_suffix()}")

    # ---- clef_multiframe: per-identity crop buffer + multi-image reads ----

    def _clef_mf_enabled(self) -> bool:
        """Multi-frame reads are on only for team_reader="clef" with the
        clef_multiframe knob; getattr defaults keep __new__-built test jobs off."""
        return (getattr(self, "team_reader", "local") == "clef"
                and bool(getattr(getattr(self, "config", None), "clef_multiframe", False)))

    def _get_crop_buffer(self) -> CropBuffer:
        buf = getattr(self, "_crop_buffer", None)
        if buf is None:
            cfg = self.config
            fps = getattr(self, "video_fps", 0) or 30.0
            # Hard per-identity cap: one window of processed frames x views,
            # +25% slack (a memory bound, not a selection rule).
            proc_fps = fps / max(1, int(getattr(self, "frame_skip", 1) or 1))
            n_views = max(1, len(getattr(self, "views", None) or ()) or 3)
            buf = CropBuffer(
                fps=fps,
                window_s=cfg.clef_mf_window_s,
                max_frames=cfg.clef_mf_frames,
                max_entries=max(32, int(math.ceil(
                    cfg.clef_mf_window_s * proc_fps * n_views * 1.25))),
                max_jump_m=cfg.vote_stale_max_m,
            )
            self._crop_buffer = buf
        return buf

    def _mf_flush(self, identity_id, reason: str) -> None:
        """Forget an identity's buffered crops (its physical object may have
        changed). No-op when the buffer was never built (knob off)."""
        buf = getattr(self, "_crop_buffer", None)
        if buf is not None and identity_id is not None:
            buf.flush(identity_id, reason)

    def _clef_mf_push(self, fused, frame_num, det_to_slot=None, binding_events=None) -> None:
        """Per processed frame (clef_multiframe): flush identities whose object
        may have changed, then buffer each bound identity's raw band crops.

        Runs after the identity registry, tracker and occlusion flags are
        settled for this frame and before the read is scheduled. Mirrors the
        read pass's slot_to_obs build (det_to_slot -> fused obs -> evidence)
        and its crop filters (all-camera bumper occlusion without a corner
        crop, vote_ray_gate), and additionally skips a main-camera crop whose
        main-view bumper is occluded.

        Flush triggers handled here (the snapshot is the previous push):
          * identity eviction (IdentityRegistry caps)            -> "evicted"
          * identity<->slot rebinding, incl. re-attachment         -> "rebind"
          * tracker binding events on the slot (slot_seeded, slot_expired,
            kinematic_reject, occlusion_rebind_held)               -> event name
          * fused-id evidence type != "continued" (merged,
            appearance_relinked, newly_created)                    -> "fused_<type>"
          * the slot measured by a different fused track id than last time
            (tracker.py's silent _id_to_slot rewire, or a slot_rebound of a
            different id)                                          -> "slot_track_change"
        "slot_rebound" itself is NOT a trigger: FieldTracker emits it on EVERY
        frame a known fused id sticky-rebinds to its own slot (the normal
        continuation), so flushing on it would empty the buffer every frame.
        A slot_rebound that changes the slot's id is caught by the id check.
          * an immediate-read trigger: needs_immediate_read rising, or a new
            last_immediate_queue_time stamp                        -> "immediate_read"
          * a field-position jump > vote_stale_max_m (inside CropBuffer.push) -> "jump"
        Elsewhere: co-occlusion resolution, a confirmed-lock contradiction,
        a roster clear, and a tracklet_inconsistent read flush explicitly.
        KNOWN GAP: SAM pre-pass re-anchor / cull events are not plumbed into
        the loop; a re-anchored mask that keeps its object id looks
        "continued" here. The in-request same_robot question is the backstop.
        """
        if not self._clef_mf_enabled():
            return
        buf = self._get_crop_buffer()
        ft = getattr(self, "field_tracker", None)
        if det_to_slot is None:
            det_to_slot = getattr(ft, "last_det_to_slot", None) or {}
        if binding_events is None:
            binding_events = getattr(ft, "binding_events", None) or []
        identities = self.identity_registry.identities
        st = getattr(self, "_mf_state", None)
        if st is None:
            st = self._mf_state = {"bind": {}, "slot_tid": {}, "flags": {}}
        prev_bind = st["bind"]
        cur_bind = {iid: ident.active_slot for iid, ident in identities.items()
                    if getattr(ident, "active_slot", None) is not None}

        buf.retain(identities.keys(), "evicted")

        def _owners(slot):
            return ({i for i, s_ in prev_bind.items() if s_ == slot}
                    | {i for i, s_ in cur_bind.items() if s_ == slot})

        for iid, slot in cur_bind.items():
            if prev_bind.get(iid) != slot:
                buf.flush(iid, "rebind")
        for ev in binding_events:
            kind = str(ev.get("event") or "binding_event")
            if kind == "slot_rebound":
                continue          # per-frame sticky continuation (see docstring)
            for iid in _owners(ev.get("slot_id")):
                buf.flush(iid, kind)
        slot_to_obs = {}
        for i, obs in enumerate(fused):
            slot = det_to_slot.get(i)
            if slot is None:
                continue
            slot_to_obs[slot] = obs
            ev_type = getattr(getattr(obs, "relink_evidence", None), "type", None)
            if ev_type is not None and ev_type != "continued":
                for iid in _owners(slot):
                    buf.flush(iid, f"fused_{ev_type}")
            tid = getattr(obs, "track_id", None)
            if tid is not None:
                last = st["slot_tid"].get(slot)
                if last is not None and last != tid:
                    for iid in _owners(slot):
                        buf.flush(iid, "slot_track_change")
                st["slot_tid"][slot] = tid
        flags = {}
        for iid, ident in identities.items():
            cur = (bool(getattr(ident, "needs_immediate_read", False)),
                   getattr(ident, "last_immediate_queue_time", None))
            prev = st["flags"].get(iid)
            if prev is not None and ((cur[0] and not prev[0]) or cur[1] != prev[1]):
                buf.flush(iid, "immediate_read")
            flags[iid] = cur
        st["flags"] = flags

        occ = getattr(self, "_occ", None) or {}
        # camera_segments: the main slice active this frame ("main~1" ...).
        _occ_by_cam = getattr(self, "_occ_by_cam", None) or {}
        main_occ = next((o for cam, o in _occ_by_cam.items() if _is_main_cam(cam)),
                        None) or {}
        cfg = self.config
        ray_gate = bool(getattr(cfg, "vote_ray_gate", False))
        centers = getattr(self, "_camera_centers_xy", None) or {}
        for iid, slot in cur_bind.items():
            obs = slot_to_obs.get(slot)
            if obs is None:
                continue
            evidence = obs.evidence
            if (occ.get(slot) or {}).get("bumper_occluded") and not any(
                    not _is_main_cam(cam) and crop for cam, crop, _w, _p in evidence):
                continue
            main_blocked = bool((main_occ.get(slot) or {}).get("bumper_occluded"))
            crops = []
            for cam, crop, _w, cam_pos in evidence:
                src = getattr(crop, "src", None)
                if not src or (_is_main_cam(cam) and main_blocked):
                    continue
                if ray_gate and cam_pos is not None:
                    center = centers.get(cam)
                    if center is not None:
                        miss = vote_ray_cross_m(center, cam_pos, obs.detection.pos)
                        if miss is not None and miss > cfg.vote_ray_cross_m:
                            continue
                cut = _band_crop_for_buffer(
                    src, bool(getattr(cfg, "bumper_deinterlace", False)))
                if cut is not None:
                    crops.append((cam, cut[0], cut[1]))
            if crops:
                buf.push(iid, frame_num, crops, pos=obs.detection.pos, slot=slot)
        # The buffer holds copies: stop the thunks pinning this frame's views
        # (the read pass keeps `fused` alive while a request is in flight).
        for obs in fused:
            for _cam, crop, _w, _p in obs.evidence:
                if isinstance(crop, _LazyCrop):
                    crop.src = None
        st["bind"] = cur_bind

    def _plan_clef_multiframe(self, chosen, crop_frame):
        """Per chosen read candidate, the multi-frame item (or None for a
        single-crop read). Returns (items, metas) or None when no candidate
        gets more than one image (the call then stays the single-crop call).

        items[i] is the candidate's own crop string, or [crop_b64, raw_crop,
        ...] (newest first; raw crops are encoded on the worker thread by
        _clef_mf_encode_plan). metas[i] is None or {"span_s", "frames":
        [{"frame", "cam"}...]}. The newest image is ALWAYS the candidate's own
        crop (so every single-crop consumer keeps getting exactly today's
        crop); the buffer must hold an entry of that identity at crop_frame on
        the same slot, else the read stays single-crop. Selected frames are
        marked sent so the next read of the identity uses fresh frames."""
        buf = getattr(self, "_crop_buffer", None)
        counts = getattr(self, "_mf_counts", None)
        if counts is None:
            counts = self._mf_counts = {"multi": 0, "single": 0}
        if buf is None:
            counts["single"] += len(chosen)
            return None
        fps = getattr(self, "video_fps", 0) or 30.0
        n = getattr(self.config, "clef_mf_frames", 4)
        items, metas, any_multi = [], [], False
        for cand in chosen:
            _p, _w, identity_id, slot_id, cam, crop_b64 = cand[:6]
            sel = buf.select(identity_id, crop_frame, newest_cam=cam, slot=slot_id, n=n)
            if len(sel) < 2:
                counts["single"] += 1
                items.append(crop_b64)
                metas.append(None)
                continue
            older = sel[1:]
            frames = ([{"frame": int(crop_frame), "cam": cam}]
                      + [{"frame": int(e.frame), "cam": e.cam} for e in older])
            items.append([crop_b64] + [e.crop for e in older])
            metas.append({"span_s": round((int(crop_frame) - older[-1].frame) / fps, 2),
                          "frames": frames})
            buf.mark_sent(identity_id, [f["frame"] for f in frames])
            counts["multi"] += 1
            any_multi = True
        return (items, metas) if any_multi else None

    def _on_tracklet_inconsistent(self, identity_id, slot_id, res, crop_frame) -> None:
        """A multi-frame read whose same_robot probability fell below
        clef_mf_same_robot_min: the read already counts as failed (team None,
        error set -> normal backoff). Raise the hijack alarm (diagnostic event
        + counter + log line) and drop the identity's buffered crops, which
        evidently mix objects."""
        frames = res.get("clef_frames")
        p_same = res.get("clef_same_robot")
        diags = getattr(self, "identity_diagnostics", None)
        if diags is not None:
            try:
                diags.increment("vlm.tracklet_inconsistent")
                diags.record(DiagnosticEvents.VLM_TRACKLET_INCONSISTENT,
                             identity_id=identity_id, slot_id=slot_id,
                             crop_frame=crop_frame, frames=frames, p_same_robot=p_same)
            except Exception:
                pass
        self._mf_flush(identity_id, "inconsistent")
        print(f"  Clef tracklet INCONSISTENT: identity {identity_id} "
              f"({self._slot_label(slot_id)}) "
              f"same_robot={p_same} frames={[f.get('frame') for f in frames or []]}")

    def _apply_bumper_read(self, slot_id, crop_b64, remaining, remaining_blue,
                           remaining_red, source_weight):
        """Read one bumper crop with the VLM and add a (confidence x source_weight)
        vote to the slot's team tally. source_weight > 1 for corner cameras."""
        robot = self._get_slot_track_if_exists(slot_id)
        if not robot:
            return
        alliance = getattr(robot, "alliance", "unknown")
        expected = alliance if alliance in ("blue", "red") else "unknown"
        provider = getattr(self, "team_reader", "local")
        try:
            res = _vision_read_bumpers(
                [crop_b64], getattr(self, "match_teams", None) or remaining, remaining_blue, remaining_red,
                expected_alliances=[expected],
                provider=provider,
                **self._clef_read_kwargs(provider),
            )[0]
        except TypeError:
            # Older tests monkeypatch the previous 4-arg helper shape.
            res = _vision_read_bumpers([crop_b64], remaining, remaining_blue, remaining_red)[0]
        team = res.get("team_number")
        if not team:
            return
        if surface_vote_multiplier(
                res.get("surface"),
                getattr(getattr(self, "config", None), "surface_gate", False)) == 0.0:
            print(f"  VLM vote dropped [printed-surface]: slot {slot_id} += {team}")
            return
        # Tentative (jev) reads vote p x source weight, below the 0.5 tier.
        weight = read_vote_base(res) * float(source_weight)
        weight *= prob_vote_multiplier(
            getattr(robot, "last_tracker_prob", None),
            getattr(getattr(self, "config", None), "vote_prob_weight", False))
        if robot.team_ocr_votes is None:
            robot.team_ocr_votes = {}
        robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0.0) + weight
        print(f"  Corner read: slot {slot_id} += {team} (w={weight:.1f}, "
              f"total={robot.team_ocr_votes[team]:.1f})")


    def _handle_confirmed_vlm_contradiction(self, robot, new_team: Optional[str],
                                            confidence: float, raw_read: Optional[str],
                                            source: str) -> None:
        """Unlock a confirmed label when a strong current VLM read contradicts it.

        A confirmed team is a state lock, not ground truth. If the current bumper
        crop reads a different roster team with high confidence, keep the vote and
        clear the lock so the normal one-to-one assignment can correct the HUD and
        scoring attribution on the next identity pass.

        NOTE: this override is intentionally NOT damped by ``vote_prob_weight``
        (the tracker_prob vote weighting applied to the additive vote paths).
        It is the escape hatch for a *wrong* confirmed lock — including one
        caused by a hijack — and tracker_prob runs lowest exactly during a
        hijack, so damping the unlock by it would trap a track in the bad lock
        it most needs to leave. Weighting reduces routine vote *accumulation*
        on shaky tracks; this high-bar (>=0.9, exact-roster) correction is a
        separate mechanism.
        """
        if not robot or not robot.team_number_confirmed or not robot.team_number:
            return
        if not new_team or new_team == robot.team_number:
            return
        raw_digits = "".join(ch for ch in str(raw_read or "") if ch.isdigit())
        # Treat exact roster reads as strong contradictions. Fuzzy/partial reads
        # still accumulate votes and can overturn through the margin audit.
        if confidence < VLM_DIRECT_CONTRADICTION_CONF or raw_digits != str(new_team):
            return

        old_team = robot.team_number
        self.diagnostic.record_overturn(
            frame=self._current_frame, robot_id=robot.robot_id,
            old_team=old_team, challenger_team=new_team,
            current_votes=float((robot.team_ocr_votes or {}).get(old_team, 0.0)),
            challenger_votes=float((robot.team_ocr_votes or {}).get(new_team, 0.0)),
        )
        print(f"  VLM contradiction [{source}]: {self._slot_label(robot.robot_id)} "
              f"was locked as {old_team}, current crop reads {raw_digits}->{new_team}; unlocking")
        if robot.team_ocr_votes is None:
            robot.team_ocr_votes = {}
        robot.team_ocr_votes.pop(old_team, None)
        robot.team_ocr_votes[new_team] = max(
            float(robot.team_ocr_votes.get(new_team, 0.0)),
            float(OCR_TEAM_CONFIRM_VOTES),
        )
        if robot.consecutive_tracker is None:
            robot.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
        robot.consecutive_tracker.unlock()
        robot.consecutive_tracker.update(new_team)
        robot.team_number = None
        robot.team_number_confirmed = False
        ident = self.identity_registry.identities.get(robot.robot_id)
        if ident:
            ident.team_number = None
            ident.is_confirmed = False
            ident.confidence = 0.4
            self._request_immediate_read(ident, IMMEDIATE_CONTRADICTION)
            self._mf_flush(ident.identity_id, "contradiction")

    def _capture_slot_crop(self, slot_id, crop_b64, quality, embedding, robot_crop_b64=None):
        """Keep the top-3 (by quality) crops per slot for post-match review.
        Defensive copy: the live track's appearance_embedding is rebound by the EMA
        each frame, so we snapshot a stable copy here to persist at finalize.

        `crop_b64` is the bumper-band crop (legibility-ranked); `robot_crop_b64`
        is the masked whole-robot image behind the embedding. The review UI / gallery
        prefer the whole-robot image, so it matches the appearance signature."""
        if not crop_b64:
            return
        emb = None if embedding is None else np.array(embedding, dtype=np.float32, copy=True)
        bucket = self._slot_crops.setdefault(slot_id, [])
        bucket.append({"quality": float(quality), "crop_b64": crop_b64,
                       "robot_crop_b64": robot_crop_b64, "embedding": emb})
        bucket.sort(key=lambda c: c["quality"], reverse=True)
        del bucket[3:]

    def _deposit_to_gallery(self, robot, legibility: float = 0.0, image_bytes=None) -> None:
        """Stage a confirmed robot appearance for future matches.

        The query gallery is a frozen snapshot of previous matches. Current-match
        deposits must never be added to it, or a robot can confirm itself.
        """
        if self.gallery is None or robot is None or not getattr(self, "use_mask_tracker", False):
            return
        color = robot.alliance if robot.alliance in ("red", "blue") else None
        if color is None or not robot.team_number or robot.appearance_embedding is None:
            return
        if not self.event_key or not self.match_key:
            return
        deposits = getattr(self, "_gallery_deposits", None)
        if deposits is None:
            deposits = AppearanceGallery(
                dedup_sim=self._gallery_dedup_sim(),
                max_exemplars=GALLERY_MAX_EXEMPLARS,
            )
            self._gallery_deposits = deposits
        if not deposits.add(
            robot.team_number,
            color,
            robot.appearance_embedding,
            legibility,
        ):
            return
        self._pending_gallery_rows.append({
            "event_key": self.event_key,
            "source_match_key": self.match_key,
            "team": robot.team_number,
            "alliance_color": color,
            "embedding": np.asarray(robot.appearance_embedding, dtype=np.float32).tobytes(),
            "legibility": legibility,
            "image": image_bytes,
            "verified": 0,
            "job_id": self.job_id,
            # Tag with the model that actually produced this vector, so a later
            # switch to a different embedder can't cosine-compare across spaces.
            "embed_model": (getattr(getattr(self, "robot_embedder", None), "model_name", None)
                            or self._embed_model_tag()),
        })

    def _record_frame_evidence(self, fused, frame_num, main_person_boxes):
        """Slice-1 whole-match evidence. No behavior change; consumed by the
        backward-confirmation classifier (slice 2+). All keys are fused track_ids.
        Position is the RAW fused measurement (det.pos): a coasting track is absent
        from `fused`, so still frames contribute no motion sample — intended."""
        for obs in fused:
            tid = obs.track_id
            if tid is None:
                continue
            det = obs.detection
            fxy = det.pos if det is not None else None
            box = det.box if det is not None else None
            color = det.color if det is not None else None
            overlapped = bool(box is not None and main_person_boxes and any(
                box_ios(tuple(box), tuple(pb)) >= PERSON_OVERLAP_IOS
                for pb in main_person_boxes))
            self._match_evidence.observe(tid, frame_num, fxy, overlapped_person=overlapped)
            if color in ("red", "blue"):
                self._match_evidence.confirm(tid, frame_num, bumper_color=True)
        self._binding_log.append({
            "frame_num": frame_num,
            "bindings": dict(self.field_tracker._id_to_slot),  # {track_id: slot_id}
        })

    def _track_id_for_slot(self, slot_id):
        # _id_to_slot is {track_id: slot_id}; invert. Returns None when the slot is
        # not currently bound to a fused track (confirmation then drops — acceptable
        # for slice 1; these sites normally run on frames where the slot IS bound).
        return next((tid for tid, s in self.field_tracker._id_to_slot.items()
                     if s == slot_id), None)

    def _fresh_embedding_slots(self, fused) -> set:
        """Slot ids whose fused observation carried a fresh appearance embedding
        THIS frame. FusedTrackRegistry.get_embedding is the persistent running
        EMA (non-None every frame once a track was ever embedded, even while
        coasting), so it cannot signal freshness; the registry only updates the
        EMA when the frame's detection has an embedding, and so do we."""
        if self.field_tracker is None:
            return set()
        slots = set()
        for obs in fused:
            if obs.track_id is None:
                continue
            slot = self.field_tracker._id_to_slot.get(obs.track_id)
            if (slot is not None and obs.detection is not None
                    and getattr(obs.detection, "embedding", None) is not None):
                slots.add(slot)
        return slots

    def apply_gallery_matches(self, ocr_crops: list) -> None:
        """Query the gallery for unconfirmed tracks, cast votes, and annotate any
        matching ocr_crops cards so the UI distinguishes appearance recovery."""
        if self.gallery is None or not getattr(self, "use_mask_tracker", False):
            return
        by_slot = {c["robot_id"]: c for c in ocr_crops}
        for slot_id, robot in self.robot_tracks.items():
            if robot.team_number_confirmed:
                continue
            conf_sim, conf_gap, sup_sim = self._gallery_vote_thresholds()
            verdict, team, sim = _apply_gallery_vote(
                robot, self.gallery, confirm_sim=conf_sim, confirm_gap=conf_gap,
                supplement_sim=sup_sim)
            if verdict == "none" or not team:
                continue
            card = by_slot.get(slot_id)
            if card is not None and not card.get("matched"):
                card["matched"] = team
                card["via"] = "gallery"
                card["gallery_sim"] = round(sim, 3)
            if robot.team_number_confirmed:
                # Mirror the OCR lock path: a confirmed identity is exclusive, so
                # release this team from any other track that was tentatively holding it.
                self._slot_source[slot_id] = "gallery"
                self._clear_team_from_other_robots(slot_id, robot.team_number)
                for event in self.scoring_events:
                    if event.robot_id == slot_id:
                        event.team_number = robot.team_number
                try:
                    tid = self._track_id_for_slot(slot_id)
                    if tid is not None:
                        self._match_evidence.confirm(tid, self._evidence_frame, appearance=True)
                except Exception:
                    pass
                print(f"  Gallery-confirmed: Robot {slot_id} = Team {robot.team_number} "
                      f"(appearance {sim:.2f})")

    async def read_fused_bumper_numbers(
        self, fused, requested_priorities: dict[int, float], det_to_slot=None,
        crop_frame=None, slot_identity=None, read_triggers=None,
    ) -> None:
        """Read team numbers from the per-camera bumper crops attached to fusion.

        Accepts requested_priorities: dict mapping identity_id -> priority.

        The VLM generate runs on a worker thread (CUDA releases the GIL) so the
        event loop keeps servicing websocket keepalives and pause/stop during a
        100-500ms read; all identity-state mutation stays on the loop.

        The loop now schedules this as a background task (asyncio.create_task),
        so the body starts running at the NEXT loop yield point — possibly after
        the field tracker has advanced to a newer frame. det_to_slot lets the
        caller pin the slot mapping to the scheduling frame (snapshotting
        field_tracker.last_det_to_slot). When None (direct/synchronous callers,
        incl. tests) it falls back to the live tracker attr.

        crop_frame / slot_identity pin the vlm_read diagnostic rows the same
        way: crop_frame is the frame `fused`'s crops were cut from and
        slot_identity the {slot_id: identity_id} binding at that frame, so
        identity_resolve.build_slot_evidence's exact (frame, robot_id) join
        against _identity_log credits the read to the crop's slot even when
        the slot was re-bound while the read was in flight. When None,
        crop_frame falls back to self._current_frame at call time and rows
        name the live slot owner (today's behaviour for direct callers).

        read_triggers ({identity_id: trigger}, snapshotted at scheduling)
        names why each read was attempted: the ``trigger`` field of its
        vlm_read row. Identities missing from it (direct callers) are
        recorded as "unspecified".

        The whole body is wrapped in the vlm.pass_async stage so the true
        read-pass wall cost stays visible in the profile without implying it
        blocks the loop.
        """
        with self._stage("vlm.pass_async"):
            await self._read_fused_bumper_numbers_impl(
                fused, requested_priorities, det_to_slot,
                crop_frame=crop_frame, slot_identity=slot_identity,
                read_triggers=read_triggers)

    def _record_evicted_read(self, robot, identity_id, slot_id, crop_b64,
                             source_weight, res, crop_frame, slot_identity,
                             trigger) -> bool:
        """read_keep_evicted: write the vlm_read row of a read whose identity
        was evicted (registry caps) while the read was in flight — the row
        the read would have written (crop frame, the crop slot's owner at
        that frame, team, alliance, confidence, vote_weight, surface,
        clef_probs, trigger), flagged ``evicted``. Evidence for the finalize
        slot resolvers only (identity_resolve.attribute_reads credits it to
        the slot that (crop_frame, robot_id) holds in _identity_log, which is
        append-only, so the identity need not be alive). Nothing live
        changes: no vote, no identity / backoff / immediate-request / census
        state, no crop capture, no gallery deposit, no UI read list.

        robot_id is the identity bound to the crop's slot when the pass was
        scheduled (``slot_identity``: the same registry state _identity_log
        logged for crop_frame); a direct caller (``slot_identity`` None) cut
        the crop at the live frame with ``identity_id`` on the slot. A
        scheduled crop whose slot had NO owner at crop_frame is not written:
        no identity held it at that frame, so any robot_id would be a guess
        (the read stays counted in reads.dropped_evicted only).

        vote_weight is the live path's: confidence tier x camera weight x the
        slot track's tracker-prob multiplier (``robot`` is the slot's current
        track, as in the live path; last_tracker_prob is per slot).
        Returns True when the row was written."""
        if slot_identity is not None:
            diag_robot_id = slot_identity.get(slot_id)
            if diag_robot_id is None:
                return False
        else:
            diag_robot_id = identity_id
        conf = float(res.get("confidence", 0.0))
        vote_weight = read_vote_base(res) * source_weight
        vote_weight *= prob_vote_multiplier(
            getattr(robot, "last_tracker_prob", None),
            getattr(getattr(self, "config", None), "vote_prob_weight", False))
        _mf_diag = _read_diag_extras(res)
        self.diagnostic.record_vlm_read(
            frame=crop_frame, robot_id=diag_robot_id,
            crop_b64=crop_b64,
            legibility=0.0,
            raw_read=res.get("raw_read"),
            matched_team=res.get("team_number"),
            alliance_read=res.get("alliance", "unknown"),
            confidence=conf,
            vote_weight=vote_weight,
            surface=res.get("surface", "unknown"),
            clef_probs=res.get("clef_probs"),
            trigger=trigger,
            evicted=True,
            subject=res.get("subject"),
            **_mf_diag,
        )
        kept = getattr(self, "_read_kept_evicted_counts", None)
        if kept is None:
            kept = self._read_kept_evicted_counts = {}
        kept[trigger] = kept.get(trigger, 0) + 1
        return True

    def _read_clock_sec(self, source_frame, processed_frame_num) -> float:
        """The main loop's read-scheduling clock for the frame being processed
        (see read_clock_sec; VLM_READ_CLOCK_FIX picks real vs legacy)."""
        return read_clock_sec(source_frame, processed_frame_num, self.video_fps,
                              fixed=VLM_READ_CLOCK_FIX)

    def _consume_immediate_request(self, ident, crop_time: float) -> None:
        """A read attempt for `ident` (crop cut at `crop_time`) has served its
        immediate-read request. Under VLM_READ_CLOCK_FIX only a request queued
        at or before the crop is consumed: an escalation stamped later (it
        fired while the pass was in flight) asked about a newer view and
        survives. Requests raised without a queue stamp (ambiguity re-arm,
        roster clear, contradiction) are consumed: the ambiguity trigger
        re-arms every frame anyway, and the others are raised by votes AFTER
        the consume step (see the read pass)."""
        if not VLM_READ_CLOCK_FIX:
            ident.needs_immediate_read = False
            return
        if getattr(ident, "last_immediate_queue_time", -999.0) <= crop_time + 1e-9:
            ident.needs_immediate_read = False

    def _collect_due_vlm_reads(self, current_match_time: float) -> dict:
        """{identity_id: priority} for every identity due a bumper read at
        `current_match_time` (the loop's read clock). Records the
        vlm_scheduled diagnostics and vlm_status counts as a side effect,
        and each due identity's read trigger in ``self._due_triggers``
        (snapshotted into the read pass by _schedule_vlm_pass).

        read_census (knob, default OFF): a bound identity not otherwise due
        becomes due with reason "census" once its slot's last read attempt is
        read_census_interval_s old (census_read_decision: skips the novelty
        gate, waits out the failure backoff only with
        read_census_honor_backoff; the occlusion gate above still applies). One
        that is due anyway keeps its own trigger and takes the higher of the
        two priorities, so the weakest-evidence slots win a contested pass."""
        unconfirmed_count = sum(
            1 for ident in self.identity_registry.identities.values() if not ident.is_confirmed
        )
        census = self._read_census_enabled()
        immediate_reasons = getattr(self, "_immediate_reasons", None) or {}

        due_priorities = {}
        due_triggers = {}
        for ident in self.identity_registry.identities.values():
            if ident.active_slot is None:
                continue
            # Occlusion gate: a bumper hidden in EVERY camera cannot
            # be read — at best a wasted call, at worst a garbage-crop
            # contradiction against a correct lock. The
            # needs_immediate_read flag is NOT cleared, so the read
            # fires on the first visible frame.
            if VLM_OCCLUSION_GATE and occlusion_blocks_read(
                    (self._occ or {}).get(ident.active_slot)):
                self.identity_diagnostics.increment(
                    "vlm_scheduled.occluded_skip")
                continue
            # Novelty inputs: a failed read of an unmoved robot is
            # the same unreadable view again (decide_vlm_read gates
            # it, bounded by novelty_skip_max_sec).
            last_failed = (ident.last_vlm_time > ident.last_success_time)
            moved = True
            slot_track = self._get_slot_track_if_exists(ident.active_slot)
            cur_pos = getattr(slot_track, "field_position", None)
            if ident.last_vlm_pos is not None and cur_pos is not None:
                moved = (
                    (cur_pos[0] - ident.last_vlm_pos[0]) ** 2
                    + (cur_pos[1] - ident.last_vlm_pos[1]) ** 2
                ) ** 0.5 >= self.confidence_config.novelty_min_move_m
            decision = decide_vlm_read(
                is_confirmed=ident.is_confirmed,
                confidence=ident.confidence,
                last_vlm_time=ident.last_vlm_time,
                last_success_time=ident.last_success_time,
                backoff_until=ident.backoff_until,
                needs_immediate_read=ident.needs_immediate_read,
                current_match_time=current_match_time,
                unconfirmed_count=unconfirmed_count,
                config=self.confidence_config,
                last_read_failed=last_failed,
                moved_since_read=moved,
            )
            priority = decision.priority
            if census:
                census_decision = self._census_due(ident, current_match_time)
                if census_decision.due:
                    if decision.due:
                        priority = max(priority, census_decision.priority)
                    else:
                        decision = census_decision
                        priority = decision.priority
            if decision.due:
                due_priorities[ident.identity_id] = priority
                due_triggers[ident.identity_id] = read_trigger(
                    decision.reason, immediate_reasons.get(ident.identity_id))
                self.identity_diagnostics.increment(
                    f"vlm_scheduled.{decision.reason}"
                )
                self.identity_diagnostics.record(
                    DiagnosticEvents.VLM_SCHEDULED,
                    identity_id=ident.identity_id,
                    reason_type=decision.reason,
                    priority=priority,
                    is_audit=decision.is_audit,
                )

        self._due_triggers = due_triggers
        self.vlm_status.update({
            "unconfirmed": unconfirmed_count,
            "due_count": len(due_priorities),
        })
        return due_priorities

    def _schedule_vlm_pass(self, fused, due_priorities, crop_frame=None) -> None:
        """Single-flight schedule of the background bumper-read pass.

        Only one pass runs at a time. If a pass is already in flight this is a
        no-op: the due identities stay due and the next frame re-checks — no
        queueing, no pileup on the vLLM server. A finished previous pass has
        its exception surfaced (logged) here so one failed read can't silently
        swallow errors, and never kills the loop.
        """
        _t = self._vlm_task
        if _t is not None and _t.done():
            exc = _t.exception()  # retrieve + surface the previous pass
            if exc:
                print(f"  VLM pass failed: {exc}")
        if _t is not None and not _t.done():
            return  # a pass is in flight — stay due, re-check next frame
        self._claude_vision_calls += 1
        # Pin the detection->slot mapping to THIS frame: the task body starts at
        # the next loop yield, by which point last_det_to_slot may describe a
        # newer frame whose indices don't line up with this `fused` snapshot.
        _det_to_slot = dict(self.field_tracker.last_det_to_slot)
        # Pin the diagnostic frame + slot->identity binding to THIS frame too:
        # the pass completes several identity re-bindings later, but its
        # vlm_read rows are joined on (frame, identity) against _identity_log
        # and must name the crop's frame and the identity that held the slot.
        crop_frame = self._current_frame if crop_frame is None else crop_frame
        _slot_identity = {
            ident.active_slot: iid
            for iid, ident in self.identity_registry.identities.items()
            if getattr(ident, "active_slot", None) is not None
        }
        # ...and each due identity's read trigger (the next frame's scheduler
        # pass overwrites _due_triggers while this pass is in flight).
        _due_triggers = getattr(self, "_due_triggers", None) or {}
        _read_triggers = {iid: _due_triggers[iid] for iid in due_priorities
                          if iid in _due_triggers}
        self._vlm_task = asyncio.create_task(
            self.read_fused_bumper_numbers(
                fused, due_priorities, det_to_slot=_det_to_slot,
                crop_frame=crop_frame, slot_identity=_slot_identity,
                read_triggers=_read_triggers))

    async def _drain_vlm_task(self) -> None:
        """Await any in-flight background VLM read so its votes land before
        final team assignment. A failed pass is logged, never raised — a dead
        read must not abort finalization. Awaits (does not cancel) so the last
        pass's identity mutations complete on the loop."""
        t = self._vlm_task
        if t is None:
            return
        try:
            if not t.done():
                await t
            else:
                exc = t.exception()
                if exc:
                    print(f"  VLM pass failed (drain): {exc}")
        except Exception as e:
            print(f"  VLM pass failed (drain): {e}")
        finally:
            self._vlm_task = None

    def _maybe_schedule_adjudication(self, now: float) -> None:
        """Observe-only equipment adjudication: ask the VLM whether long-static
        tracks are actually robots. Single-flight like the bumper pass; verdicts
        go to diagnostics ONLY — no eviction, no confidence change. Equipment
        hijacks are detector-corroborated, so this is the independent modality
        the culls lack; grade it from replays before wiring any action."""
        t = self._adjudicate_task
        if t is not None and t.done():
            exc = t.exception()
            if exc:
                print(f"  Adjudication pass failed: {exc}")
        if t is not None and not t.done():
            return
        cfg = self.config
        batch = []  # (identity_id, slot_id, crop_b64)
        for ident in self.identity_registry.get_active_identities():
            if (now - ident.last_adjudicate_time) < cfg.adjudicate_cooldown_sec:
                continue
            hist = self._ident_pos_history.get(ident.identity_id)
            if not hist or not track_is_static(
                    hist, now, cfg.adjudicate_static_sec, cfg.adjudicate_static_move_m):
                continue
            robot = self._get_slot_track_if_exists(ident.active_slot)
            crop = getattr(robot, "appearance_crop_b64", None) if robot else None
            if not crop:
                continue
            batch.append((ident.identity_id, ident.active_slot, crop))
        if not batch:
            return
        for identity_id, _slot, _crop in batch:
            ident = self.identity_registry.identities.get(identity_id)
            if ident:
                ident.last_adjudicate_time = now
        self._adjudicate_task = asyncio.create_task(self._run_adjudication(batch))

    async def _run_adjudication(self, batch) -> None:
        crops = [crop for (_i, _s, crop) in batch]
        if getattr(self, "team_reader", "local") in _CLOUD_READERS:
            # Clef / Jev job: no vLLM server exists, so ask the same decision
            # model (robot / equipment / person / unclear choice question).
            results = await asyncio.to_thread(
                _clef_classify_crops, crops, session=self._get_clef_session())
            await self._maybe_warn_clef_unavailable()
        else:
            results = await asyncio.to_thread(_vllm_classify_crops, crops)
        for (identity_id, slot_id, _crop), res in zip(batch, results):
            ident = self.identity_registry.identities.get(identity_id)
            if ident is None or res.get("error"):
                continue
            verdict = res.get("object", "unclear")
            if verdict == "robot":
                ident.equipment_streak = 0
            elif verdict in ("equipment", "person"):
                ident.equipment_streak += 1
            self.diagnostic.record_adjudication(
                frame=self._current_frame, robot_id=slot_id,
                verdict=verdict, streak=ident.equipment_streak)
            print(f"  VLM adjudicate: {self._slot_label(slot_id)} -> {verdict} "
                  f"(streak={ident.equipment_streak})")

    async def _read_fused_bumper_numbers_impl(
        self, fused, requested_priorities: dict[int, float], det_to_slot=None,
        crop_frame=None, slot_identity=None, read_triggers=None,
    ) -> None:
        # Direct/synchronous callers run up to the first await immediately, so
        # the live frame here IS the crop frame (today's behaviour).
        if crop_frame is None:
            crop_frame = self._current_frame
        if not self.match_teams:
            self.vlm_status.update({
                "provider": getattr(self, "team_reader", "local"),
                "last_frame": self._current_frame,
                "last_candidates": 0,
                "last_sent": 0,
                "last_results": [],
                "last_error": "no match roster",
            })
            self._ocr_crops_dirty = True
            return

        # Read stamps (last_vlm_time / last_success_time / backoff_until) are
        # on the scheduler's clock: the CROP frame's source seconds — the
        # frame the scheduler judged this identity due at. The live
        # _current_frame has moved on by the time this background body runs
        # (next loop yield), so stamping it made intervals depend on task
        # start latency. VLM_READ_CLOCK_FIX=0 restores the live-frame stamp.
        current_match_time = (
            crop_frame if VLM_READ_CLOCK_FIX else self._current_frame
        ) / (self.video_fps or 10.0)
        # read_census: per-slot attempt clock + named-read tally (knob only).
        census = self._read_census_enabled()
        read_triggers = read_triggers or {}
        # read_keep_evicted: a read whose identity is evicted in flight still
        # writes its vlm_read row (no vote) — see _record_evicted_read.
        keep_evicted = bool(getattr(getattr(self, "config", None),
                                    "read_keep_evicted", False))

        # Map slot_id -> obs. det_to_slot is the frame-indexed detection->slot
        # mapping; when the pass runs as a background task it MUST be the
        # snapshot captured at scheduling time (see caller) so indices into
        # this frame's `fused` don't mismatch a newer frame's live mapping.
        if det_to_slot is None:
            det_to_slot = self.field_tracker.last_det_to_slot
        slot_to_obs = {}
        for i, obs in enumerate(fused):
            slot_id = det_to_slot.get(i)
            if slot_id is not None:
                slot_to_obs[slot_id] = obs

        candidates = []  # (priority, source_weight, identity_id, slot_id, cam, crop_b64, crop_pos)
        identities_with_crops = set()

        for identity_id, priority in requested_priorities.items():
            ident = self.identity_registry.identities.get(identity_id)
            if ident is None or ident.active_slot is None:
                continue
            slot_id = ident.active_slot
            obs = slot_to_obs.get(slot_id)
            if obs is None:
                continue

            # Occlusion check. crop_b64 here may be a lazy _LazyCrop thunk (not yet
            # encoded); a thunk is truthy, so this preserves today's behavior where
            # the eager encode virtually never returned None (enforce_floor=False).
            # Truthiness means "a corner crop is available", not "resolves non-None".
            # NOTE: with the background-task schedule self._occ may be one frame
            # stale relative to `fused`. That is acceptable: these flags only gate
            # crop preference (which camera to trust), not read correctness.
            if self._occ.get(slot_id, {}).get("bumper_occluded") and not any(
                not _is_main_cam(cam) and crop_b64
                for cam, crop_b64, _w, _pos in obs.evidence
            ):
                continue

            has_any_crop = False
            for cam, crop_b64, source_weight, cam_pos in obs.evidence:
                if crop_b64 is None:
                    continue
                if self.config.vote_ray_gate and cam_pos is not None:
                    center = self._camera_centers_xy.get(cam)
                    if center is not None:
                        miss = vote_ray_cross_m(center, cam_pos, obs.detection.pos)
                        if miss is not None and miss > self.config.vote_ray_cross_m:
                            print(f"  VLM crop dropped [ray-miss]: slot {slot_id} "
                                  f"cam={cam} cross={miss:.2f}m")
                            continue
                has_any_crop = True
                candidates.append((
                    priority,
                    float(source_weight),
                    identity_id,
                    slot_id,
                    cam,
                    crop_b64,
                    (float(obs.detection.pos[0]), float(obs.detection.pos[1]))
                ))

            if has_any_crop:
                identities_with_crops.add(identity_id)
            else:
                # No crops found: backoff
                ident.last_vlm_time = current_match_time
                if census:
                    self._note_slot_read_attempt(slot_id, current_match_time)
                ident.vlm_fail_count += 1
                ident.backoff_until = current_match_time + read_backoff_sec(
                    self.confidence_config, ident.vlm_fail_count, capped=VLM_READ_CLOCK_FIX)
                print(f"  VLM backoff: Identity {identity_id} (slot {slot_id}) has no crops. Backoff until {ident.backoff_until:.2f}")

        # For any requested identity that didn't even have an active slot or obs
        for identity_id in requested_priorities:
            if identity_id not in identities_with_crops:
                ident = self.identity_registry.identities.get(identity_id)
                if ident and ident.identity_id not in identities_with_crops:
                    ident.last_vlm_time = current_match_time
                    if census:
                        self._note_slot_read_attempt(ident.active_slot, current_match_time)
                    ident.vlm_fail_count += 1
                    ident.backoff_until = current_match_time + read_backoff_sec(
                        self.confidence_config, ident.vlm_fail_count, capped=VLM_READ_CLOCK_FIX)
                    if VLM_READ_CLOCK_FIX:
                        # A no-crop attempt is a completed attempt (stamped and
                        # backed off above): left set, the priority-10 request
                        # would bypass that backoff and re-fire every frame,
                        # ratcheting vlm_fail_count once per frame.
                        self._consume_immediate_request(ident, current_match_time)
                    print(f"  VLM backoff: Identity {identity_id} not visible/active. Backoff until {ident.backoff_until:.2f}")

        if not candidates:
            print("  VLM skipped: no legible fused bumper crops this pass")
            self.vlm_status.update({
                "provider": getattr(self, "team_reader", "local"),
                "last_frame": self._current_frame,
                "last_candidates": 0,
                "last_sent": 0,
                "last_results": [],
                "last_error": "no fused bumper crops",
            })
            self._ocr_crops_dirty = True
            return

        # Sort by (priority, source_weight) descending
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        chosen = []
        chosen_identities = set()
        for candidate in candidates:
            identity_id = candidate[2]
            if identity_id in chosen_identities:
                continue
            chosen.append(candidate)
            chosen_identities.add(identity_id)
            if len(chosen) >= VLM_TOP_K:
                break

        # Resolve lazy crops for only the chosen candidates — this is the point
        # of _LazyCrop: at most VLM_TOP_K encodes per pass instead of one per
        # detection per frame. A None resolution (degenerate box) is dropped.
        resolved = []
        for cand in chosen:
            crop = _resolve_crop(cand[5])
            if crop:
                resolved.append(cand[:5] + (crop,) + cand[6:])
        chosen = resolved
        if not chosen:
            print("  VLM skipped: chosen crops resolved empty")
            self.vlm_status.update({
                "provider": getattr(self, "team_reader", "local"),
                "last_frame": self._current_frame,
                "last_candidates": len(candidates),
                "last_sent": 0,
                "last_results": [],
                "last_error": "chosen crops resolved empty",
            })
            self._ocr_crops_dirty = True
            return

        crops = [c[5] for c in chosen]
        expected = []
        for _priority, _w, identity_id, _slot_id, _cam, _crop_b64, *_extra in chosen:
            ident = self.identity_registry.identities.get(identity_id)
            alliance = getattr(ident, "alliance", "unknown")
            expected.append(alliance if alliance in ("blue", "red") else "unknown")

        provider = getattr(self, "team_reader", "local")
        # clef_multiframe: per chosen identity, the newest crop (this crop,
        # unchanged) plus fresh earlier crops of the same identity from the
        # crop buffer, as ONE request. None = every read stays single-crop
        # (and the call below is today's call byte-for-byte).
        mf_plan = None
        if provider == "clef" and self._clef_mf_enabled():
            try:
                mf_plan = self._plan_clef_multiframe(chosen, crop_frame)
            except Exception as e:
                print(f"  [clef-mf] multi-frame plan failed ({e!r}); single-crop reads")
                mf_plan = None
        self.vlm_status.update({
            "provider": provider,
            "calls": int(self.vlm_status.get("calls", 0)) + 1,
            "last_frame": self._current_frame,
            "last_candidates": len(candidates),
            "last_sent": len(chosen),
            "last_results": [],
            "last_error": None,
        })
        try:
            if mf_plan is None:
                results = await asyncio.to_thread(
                    _vision_read_bumpers,
                    crops, self.match_teams, self.match_blue_teams, self.match_red_teams,
                    expected_alliances=expected,
                    provider=provider,
                    **self._clef_read_kwargs(provider),
                )
            else:
                _mf_items, _mf_metas = mf_plan
                _mf_kw = self._clef_read_kwargs(provider)
                _mf_fps = getattr(self, "video_fps", 0) or 30.0

                def _mf_read():
                    # Encode the buffered earlier crops off the event loop.
                    items, metas = _clef_mf_encode_plan(_mf_items, _mf_metas, _mf_fps)
                    return _vision_read_bumpers(
                        items, self.match_teams, self.match_blue_teams, self.match_red_teams,
                        expected_alliances=expected,
                        provider=provider,
                        clef_item_meta=metas,
                        **_mf_kw,
                    )
                results = await asyncio.to_thread(_mf_read)
        except Exception as e:
            print(f"  VLM failed [{provider}]: {e}")
            self.vlm_status["last_error"] = str(e)
            return
        if provider in _CLOUD_READERS:
            await self._maybe_warn_clef_unavailable()

        ocr_crops = []
        status_results = []
        # Within-batch team dedupe: one physical robot photographed by two
        # crops (or its number cross-read from an adjacent crop) must not
        # vote the same team into two slots at once (qm11: one batch put
        # "2992" on B1 AND B3). The strongest read keeps the vote.
        _vote_ok = dedupe_batch_team_reads([
            (r.get("team_number"), float(r.get("confidence", 0.0)), c[1])
            for c, r in zip(chosen, results)
        ])
        if VLM_READ_CLOCK_FIX:
            # The attempt has completed: consume each read identity's
            # immediate request BEFORE any vote is applied, so requests the
            # votes themselves raise on other identities in this batch
            # (_clear_team_from_other_robots, a confirmed-lock contradiction)
            # are new and survive. A read without a usable team now falls
            # back to backoff + unconfirmed cadence instead of re-firing at
            # priority 10 on every frame. Unchanged: an ambiguous identity
            # keeps its request after a successful read until its
            # co-occlusion group resolves.
            for (_p, _w, identity_id, *_rest), res in zip(chosen, results):
                ident = self.identity_registry.identities.get(identity_id)
                if ident is None:
                    continue
                usable = (bool(res.get("team_number")) and not res.get("error")
                          and not is_tentative_read(res))
                if usable and getattr(ident, "is_ambiguous", False):
                    continue
                self._consume_immediate_request(ident, current_match_time)
        for _read_idx, ((_priority, source_weight, identity_id, slot_id, cam, crop_b64, *_extra), res) in enumerate(zip(chosen, results)):
            robot = self._get_or_create_slot_track(slot_id)
            ident = self.identity_registry.identities.get(identity_id)
            if not robot or not ident:
                # The identity was evicted (registry caps) while its read was
                # in flight: the paid read casts no vote and (unless
                # read_keep_evicted) leaves no vlm_read row. Counted either
                # way (telemetry only) so read supply lost to churn shows.
                self._count_read_trigger(
                    read_triggers.get(identity_id, TRIGGER_UNSPECIFIED), dropped=True)
                if ident is None and keep_evicted:
                    # read_keep_evicted: keep the row (still no vote) as
                    # evidence for the finalize slot resolvers.
                    self._record_evicted_read(
                        robot, identity_id, slot_id, crop_b64, source_weight, res,
                        crop_frame, slot_identity,
                        read_triggers.get(identity_id, TRIGGER_UNSPECIFIED))
                continue

            # Update VLM attempt time + position (novelty-gate reference)
            ident.last_vlm_time = current_match_time
            ident.last_vlm_pos = getattr(robot, "field_position", None)
            if census:
                self._note_slot_read_attempt(slot_id, current_match_time)

            team = res.get("team_number")
            conf = float(res.get("confidence", 0.0))
            self._capture_slot_crop(robot.robot_id, crop_b64, conf, robot.appearance_embedding,
                                    robot_crop_b64=robot.appearance_crop_b64)
            # Confidence tier (tentative jev reads: p, below 0.5) x camera.
            vote_weight = read_vote_base(res) * source_weight
            vote_weight *= prob_vote_multiplier(
                getattr(robot, "last_tracker_prob", None),
                getattr(getattr(self, "config", None), "vote_prob_weight", False))
            status_results.append({
                "slot": self._slot_label(slot_id),
                "source": cam,
                "raw_read": res.get("raw_read"),
                "team_number": team,
                "confidence": conf,
                "error": res.get("error"),
                "surface": res.get("surface", "unknown"),
            })
            ocr_crops.append({
                "robot_id": robot.robot_id,
                "slot": self._slot_label(slot_id),
                "alliance": res.get("alliance", "unknown"),
                "source": cam,
                "crop": crop_b64,
                "raw_read": res.get("raw_read"),
                "matched": team,
                "confidence": conf,
                "error": res.get("error"),
                "legibility": None,
                "via": "ocr",
                "surface": res.get("surface", "unknown"),
            })
            # The diagnostic row must name the frame the crop was cut from and
            # the identity bound to the crop's slot AT that frame:
            # build_slot_evidence joins (frame, robot_id) against _identity_log.
            # The live `robot` may belong to an identity re-bound onto this
            # slot while the read was in flight.
            diag_robot_id = (slot_identity.get(slot_id, robot.robot_id)
                             if slot_identity is not None else robot.robot_id)
            # Multi-frame clef reads only: which frames/cams went into the
            # request (newest first; the row's frame/crop are the newest) and
            # the same_robot probability; jev reads: jev_probs, tentative,
            # runner_up. Absent otherwise (rows unchanged).
            _mf_diag = _read_diag_extras(res)
            # Why this read was attempted (scheduler snapshot; always on).
            _trigger = read_triggers.get(identity_id, TRIGGER_UNSPECIFIED)
            self.diagnostic.record_vlm_read(
                frame=crop_frame, robot_id=diag_robot_id,
                crop_b64=crop_b64,
                legibility=0.0,
                raw_read=res.get("raw_read"),
                matched_team=team,
                alliance_read=res.get("alliance", "unknown"),
                confidence=conf,
                vote_weight=vote_weight,
                surface=res.get("surface", "unknown"),
                clef_probs=res.get("clef_probs"),
                trigger=_trigger,
                subject=res.get("subject"),
                **_mf_diag,
            )
            self._count_read_trigger(_trigger, current_match_time)
            if census and team:
                # Same evidence the whole-match per-slot resolve sums: every
                # named row's vote_weight on the crop's slot.
                _cv = getattr(self, "_census_slot_votes", None)
                if _cv is None:
                    _cv = self._census_slot_votes = {}
                _sv = _cv.setdefault(slot_id, {})
                _sv[team] = _sv.get(team, 0.0) + vote_weight
            if res.get("error") == clef_reader.INCONSISTENT_ERROR:
                self._on_tracklet_inconsistent(identity_id, slot_id, res, crop_frame)

            # Update success/backoff based on whether read succeeded. A
            # tentative read schedules like a failed one (backoff, no
            # has_vlm_read / agrees / contradicts): its digits were unreadable.
            if res.get("error") or not team or is_tentative_read(res):
                ident.vlm_fail_count += 1
                ident.backoff_until = current_match_time + read_backoff_sec(
                    self.confidence_config, ident.vlm_fail_count, capped=VLM_READ_CLOCK_FIX)
            else:
                previous_team = ident.team_number
                ident.last_success_time = current_match_time
                ident.vlm_fail_count = 0
                ident.backoff_until = -999.0
                ident.has_vlm_read = True
                ident.vlm_agrees = previous_team is not None and team == previous_team
                ident.vlm_contradicts = (
                    ident.is_confirmed
                    and previous_team is not None
                    and team != previous_team
                )
                if not ident.is_ambiguous and not VLM_READ_CLOCK_FIX:
                    # Legacy clear (fix ON: consumed before the vote loop).
                    ident.needs_immediate_read = False

            if (robot.team_number_confirmed and team == robot.team_number
                    and read_can_lock(res)):
                self._deposit_to_gallery(robot, legibility=conf,
                                         image_bytes=_thumbnail_bytes(robot.appearance_crop_b64 or crop_b64))
            if not team:
                continue
            if not _vote_ok[_read_idx]:
                print(f"  VLM vote dropped [batch-dup]: "
                      f"{self._slot_label(slot_id)} += {team} suppressed "
                      f"(stronger read of the same team in this batch)")
                continue
            if surface_vote_multiplier(
                    res.get("surface"),
                    getattr(getattr(self, "config", None), "surface_gate", False)) == 0.0:
                print(f"  VLM vote dropped [printed-surface]: "
                      f"{self._slot_label(slot_id)} += {team} "
                      f"(digits printed on structure, not a bumper)")
                continue
            # Zone-blind voting: a read taken while the track sits inside a
            # static-structure footprint is printed equipment text, not a
            # bumper (qm11: R2 read the OVERFLOW crate's "1477" at prob 1.0
            # from [11.3,2.1] — inside the bin zone — and it tied the one
            # real "4256" read so nothing ever locked).
            # robot.field_position is the track's LIVE position: with the
            # background-task schedule it may be ~0.1-0.3 match-seconds newer
            # than the crop this vote came from. That sub-metre drift is well
            # inside the inflate_zones(0.3) margin below, so the zone-blind
            # gate stays correct; no reconciliation needed.
            _pos = getattr(robot, "field_position", None)
            try:
                _pos = (float(_pos[0]), float(_pos[1]))
            except (TypeError, ValueError, IndexError):
                _pos = None
            # Small margin over the raw footprints: the SAM box reaches the
            # equipment (and the crop shows its printed text) slightly before
            # the track's ground contact enters the tight rect.
            _vote_zones = inflate_zones(
                getattr(self, "user_seed_zones_raw", None) or [], 0.3)
            if (getattr(getattr(self, "config", None), "zone_blind_votes", False)
                    and _pos is not None
                    and point_in_zones(_pos, _vote_zones)):
                print(f"  VLM vote dropped [static-zone]: "
                      f"{self._slot_label(slot_id)} += {team} at "
                      f"({_pos[0]:.1f},{_pos[1]:.1f})")
                continue
            # Stale-position gate: votes are applied by a background task, so
            # the slot's LIVE position (_pos) can have moved since the crop
            # this vote came from was captured. A move farther than a robot
            # can plausibly drive means the slot was re-bound between crop and
            # vote — the vote belongs to whatever now occupies the old spot,
            # not this identity.
            crop_pos = _extra[0] if _extra else None
            if (self.config.vote_ray_gate and crop_pos is not None
                    and _pos is not None):
                moved = ((_pos[0] - crop_pos[0]) ** 2
                         + (_pos[1] - crop_pos[1]) ** 2) ** 0.5
                if moved > self.config.vote_stale_max_m:
                    print(f"  VLM vote dropped [stale-pos]: "
                          f"{self._slot_label(slot_id)} += {team} moved "
                          f"{moved:.1f}m since crop")
                    continue
            if robot.team_ocr_votes is None:
                robot.team_ocr_votes = {}
            robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0.0) + vote_weight
            vote_total = robot.team_ocr_votes[team]
            if is_tentative_read(res):
                # Weak evidence only: the vote above counts, but a tentative
                # read never unlocks a confirmed label or advances (or resets)
                # the consecutive-lock run.
                print(f"  VLM read [{cam}] (tentative p={conf:.2f}): "
                      f"{self._slot_label(slot_id)} += {team} "
                      f"(w={vote_weight:.2f}, total={vote_total:.1f})")
                continue
            self._handle_confirmed_vlm_contradiction(
                robot, team, conf, res.get("raw_read"), cam
            )
            if robot.consecutive_tracker is None:
                robot.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
            locked_team, confirmed = robot.consecutive_tracker.update(team)
            if confirmed and locked_team and locked_team != robot.team_number:
                old_team = robot.team_number
                if old_team and robot.team_ocr_votes:
                    # Drop the overridden team's stale votes so a later un-confirm
                    # can't resurrect the wrong identity from leftover tallies.
                    robot.team_ocr_votes.pop(old_team, None)
                robot.team_number = locked_team
                robot.team_number_confirmed = True
                ident.team_number = locked_team
                ident.is_confirmed = True
                self._slot_source[identity_id] = "ocr"
                self._clear_team_from_other_robots(robot.robot_id, locked_team)
                for event in self.scoring_events:
                    if event.robot_id == identity_id:
                        event.team_number = locked_team
                verb = "overridden" if old_team else "confirmed"
                print(f"  Consecutive-lock {verb}: Robot {slot_id} = Team {locked_team} (was {old_team})")
                try:
                    tid = self._track_id_for_slot(slot_id)
                    if tid is not None:
                        self._match_evidence.confirm(tid, self._evidence_frame, team_read=True)
                except Exception:
                    pass
                self._deposit_to_gallery(robot, legibility=conf,
                                         image_bytes=_thumbnail_bytes(robot.appearance_crop_b64 or crop_b64))
            print(f"  VLM read [{cam}]: {self._slot_label(slot_id)} += {team} "
                  f"(w={vote_weight:.1f}, total={vote_total:.1f}"
                  + (f", at {_pos[0]:.2f},{_pos[1]:.2f}" if _pos is not None else ", at ?")
                  + ")")

        # Co-occlusion resolution. Reads identify the robot occupying each slot;
        # translate those team labels back to durable identities before changing
        # any binding.
        pass_reads = {}
        for (_priority, source_weight, identity_id, slot_id, cam, crop_b64, *_extra), res in zip(chosen, results):
            team_val = res.get("team_number")
            if team_val and read_can_lock(res):
                pass_reads[identity_id] = team_val

        for event in list(self.co_occlusion_tracker.get_active_events()):
            if event.status != "pending_vlm":
                continue
            event_reads = {id: pass_reads[id] for id in event.identity_ids if id in pass_reads}
            expected_teams = {
                ident.team_number: ident.identity_id
                for ident in (
                    self.identity_registry.identities.get(identity_id)
                    for identity_id in event.identity_ids
                )
                if ident is not None and ident.team_number
            }
            complete = len(event_reads) == len(event.identity_ids)
            unique = len(set(event_reads.values())) == len(event_reads)
            roster_valid = set(expected_teams).issubset(set(event_reads.values()))
            if not (complete and unique and roster_valid):
                self.identity_diagnostics.record(
                    DiagnosticEvents.OCCLUSION_GROUP_UNRESOLVED,
                    reason=(DiagnosticReasons.UNREADABLE_RESULT
                            if not complete else DiagnosticReasons.ALLIANCE_CONFLICT),
                    event_id=event.event_id,
                    reads=event_reads,
                )
                continue

            resolved_slots = {}
            resolved_teams = {}
            for observed_identity_id, team_num in event_reads.items():
                observed_ident = self.identity_registry.identities.get(observed_identity_id)
                if observed_ident is None or observed_ident.active_slot is None:
                    resolved_slots = {}
                    break
                target_identity_id = expected_teams.get(team_num, observed_identity_id)
                if target_identity_id in resolved_slots:
                    resolved_slots = {}
                    break
                resolved_slots[target_identity_id] = observed_ident.active_slot
                resolved_teams[target_identity_id] = team_num
            if len(resolved_slots) != len(event.identity_ids):
                continue

            for identity_id, slot_id in resolved_slots.items():
                ident_obj = self.identity_registry.identities[identity_id]
                # The occlusion may have swapped which robot each identity's
                # buffered crops show: start the multi-frame buffer over.
                self._mf_flush(identity_id, "co_occlusion")
                ident_obj.active_slot = slot_id
                ident_obj.is_ambiguous = False
                ident_obj.needs_immediate_read = False
                ident_obj.confidence = max(ident_obj.confidence, 0.85)
                if ident_obj.team_number is None:
                    ident_obj.team_number = resolved_teams[identity_id]
                    ident_obj.is_confirmed = True
                robot_track = self._get_or_create_identity_track(
                    identity_id, ident_obj.alliance
                )
                robot_track.team_number = ident_obj.team_number
                robot_track.team_number_confirmed = ident_obj.is_confirmed
                self._slot_source[slot_id] = "ocr"

            self._last_bindings.update(resolved_slots)
            self.co_occlusion_tracker.resolve_event(event.event_id, resolved_slots)
            self.identity_diagnostics.increment("occlusion_groups_resolved")
            self.identity_diagnostics.record(
                DiagnosticEvents.OCCLUSION_GROUP_RESOLVED,
                event_id=event.event_id,
                mapping=resolved_slots,
                reads=event_reads,
            )
            print(f"  Co-occlusion event {event.event_id} resolved: {resolved_slots}")

            remaining_deferred = []
            for attrib in self.deferred_attributions:
                if attrib["alliance"] != event.alliance:
                    remaining_deferred.append(attrib)
                    continue
                matched_ident_id = next(
                    (
                        identity_id
                        for identity_id, slot_id in resolved_slots.items()
                        if slot_id == attrib["slot_id"]
                    ),
                    None,
                )
                if matched_ident_id is None:
                    remaining_deferred.append(attrib)
                    continue
                ident_obj = self.identity_registry.identities[matched_ident_id]
                robot_track = self._get_or_create_identity_track(
                    matched_ident_id, ident_obj.alliance
                )
                robot_track.scores += 1
                self.scoring_events.append(ScoringEvent(
                    frame_num=attrib["frame_num"],
                    timestamp=attrib["timestamp"],
                    alliance=attrib["alliance"],
                    robot_id=matched_ident_id,
                    team_number=ident_obj.team_number,
                    confidence="high",
                    distance_to_hub=attrib["distance_to_hub"],
                ))
                self.identity_diagnostics.increment("scoring_backfilled")
                self.identity_diagnostics.record(
                    DiagnosticEvents.SCORING_BACKFILLED,
                    identity_id=matched_ident_id,
                    event_id=event.event_id,
                )
            self.deferred_attributions = remaining_deferred

        self.apply_gallery_matches(ocr_crops)
        self.last_ocr_crops = ocr_crops
        self._ocr_crops_dirty = True
        self.vlm_status["last_results"] = status_results
        errors = [r.get("error") for r in status_results if r.get("error")]
        if errors:
            self.vlm_status["last_error"] = errors[0]

    def vision_identify_robots(
        self, frame: np.ndarray, tracked_robots, boxes_are_bumpers: bool = False,
        crop_frame=None,
    ) -> None:
        """Time-tracking wrapper around the bumper-VLM read (accumulates into
        timings['bumper_vlm'], a sub-component of the analysis loop)."""
        _t = time.perf_counter()
        try:
            return self._vision_identify_robots_impl(
                frame,
                tracked_robots,
                boxes_are_bumpers=boxes_are_bumpers,
                crop_frame=crop_frame,
            )
        finally:
            t = getattr(self, "timings", None)
            if t is not None:
                t["bumper_vlm"] = t.get("bumper_vlm", 0.0) + (time.perf_counter() - _t)

    def _vision_identify_robots_impl(
        self,
        frame: np.ndarray,
        tracked_robots,
        boxes_are_bumpers: bool = False,
        crop_frame=None,
        trigger: str = TRIGGER_EARLY_OCR,
    ) -> None:
        """Use Qwen-VL to read bumper numbers on a legibility-ranked subset of
        the field. Confirmed robots are included at a reduced cadence so a wrong
        identity can be overturned by the audit (assign_teams_from_votes +
        audit_overturn_confirmations). tracked_robots: list of (canonical_id, box).
        crop_frame is the frame `frame` was cut from (det-gate lookup and
        diagnostics); defaults to self._current_frame. ``trigger`` names the
        reads in their vlm_read rows (the only caller is the early-OCR pass
        at the auto start)."""
        if crop_frame is None:
            crop_frame = self._current_frame
        if not self.match_teams:
            return

        # Roster minus already-confirmed teams (the OCR matcher still sees the
        # full per-alliance lists; confirmed teams are pre-removed to bias reads).
        confirmed_teams = {r.team_number for r in self.robot_tracks.values()
                           if r.team_number_confirmed and r.team_number}
        remaining_teams = [t for t in self.match_teams if t not in confirmed_teams]
        if not remaining_teams:
            return  # everything confirmed
        remaining_blue = [t for t in self.match_blue_teams if t not in confirmed_teams]
        remaining_red = [t for t in self.match_red_teams if t not in confirmed_teams]

        # Build candidate crops. Confirmed robots only on re-read passes.
        is_reread_pass = True
        candidates = []  # list of (score, canonical_id, box, crop_b64)
        for canonical_id, box in tracked_robots:
            robot = self._get_or_create_slot_track(canonical_id)
            if not robot:
                continue
            if robot.team_number_confirmed and not is_reread_pass:
                continue  # skip confirmed unless this is a re-read pass
            if self._occ.get(canonical_id, {}).get("bumper_occluded"):
                continue  # bumper hidden by hub/person/robot — don't read it
            if (getattr(self.config, "det_gated_vlm_reads", False)
                    and getattr(self, "detection_archive", None) is not None):
                _gap = int(self.config.det_gate_max_age_s
                           * (self.video_fps or 10.0))
                try:
                    _ok = self.detection_archive.corroborates(
                        self._main_view_name_at(crop_frame), crop_frame, box,
                        max_gap_frames=_gap)
                except Exception:
                    # Mirror detection_archive.record()'s "telemetry must
                    # never break detection" contract: a gate failure must
                    # fail open, exactly like no-coverage (None), not skip
                    # or crash the identify pass.
                    _ok = None
                    self.identity_diagnostics.increment(
                        "vlm_read.det_gate_error")
                if _ok is False:  # None = no coverage -> fail open
                    self.identity_diagnostics.increment(
                        "vlm_read.det_gate_skip")
                    continue

            cb = self._bumper_crop_b64(
                frame,
                box,
                robot_id=canonical_id,
                box_is_bumper=boxes_are_bumpers,
                crop_frame=crop_frame,
            )
            if cb is None:
                continue  # empty crop or below legibility floor (diagnostic recorded)
            crop_b64, score = cb
            candidates.append((score, canonical_id, box, crop_b64))

        if not candidates:
            return

        # Send the top-K legible crops to Qwen.
        candidates.sort(key=lambda c: c[0], reverse=True)
        chosen = candidates[:VLM_TOP_K]

        results = []
        ocr_crops = []
        for score, canonical_id, box, crop_b64 in chosen:
            expected = "unknown"
            robot = self._get_or_create_slot_track(canonical_id)
            if robot and robot.alliance in ("blue", "red"):
                expected = robot.alliance
            _provider = getattr(self, "team_reader", "local")
            res = _vision_read_bumpers(
                [crop_b64], self.match_teams, self.match_blue_teams, self.match_red_teams,
                expected_alliances=[expected],
                provider=_provider,
                **self._clef_read_kwargs(_provider),
            )[0]
            results.append((canonical_id, box, res))
            ocr_crops.append({
                "robot_id": robot.robot_id,
                "slot": self._slot_label(canonical_id),
                "alliance": res.get("alliance", "unknown"),
                "source": "main",
                "crop": crop_b64,
                "raw_read": res.get("raw_read"),
                "matched": res.get("team_number"),
                "confidence": float(res.get("confidence", 0.0)),
                "error": res.get("error"),
                "legibility": round(score, 4),
                "surface": res.get("surface", "unknown"),
            })
            self.diagnostic.record_vlm_read(
                frame=crop_frame, robot_id=robot.robot_id,
                crop_b64=crop_b64,
                legibility=float(score),
                raw_read=res.get("raw_read"),
                matched_team=res.get("team_number"),
                alliance_read=res.get("alliance", "unknown"),
                confidence=float(res.get("confidence", 0.0)),
                vote_weight=read_vote_base(res),
                surface=res.get("surface", "unknown"),
                clef_probs=res.get("clef_probs"),
                trigger=trigger,
                subject=res.get("subject"),
                **_read_diag_extras(res),
            )
            self._count_read_trigger(
                trigger, crop_frame / (getattr(self, "video_fps", None) or 10.0))
        self.last_ocr_crops = ocr_crops
        self._ocr_crops_dirty = True

        for canonical_id, box, result in results:
            team = result.get("team_number")
            if not team:
                continue
            robot = self._get_or_create_slot_track(canonical_id)
            if not robot:
                continue
            if surface_vote_multiplier(
                    result.get("surface"),
                    getattr(getattr(self, "config", None), "surface_gate", False)) == 0.0:
                print(f"  VLM vote dropped [printed-surface]: "
                      f"{self._slot_label(canonical_id)} += {team}")
                continue
            conf = result.get("confidence", 0.0)
            weight = read_vote_base(result)
            weight *= prob_vote_multiplier(
                getattr(robot, "last_tracker_prob", None),
                getattr(getattr(self, "config", None), "vote_prob_weight", False))
            if robot.team_ocr_votes is None:
                robot.team_ocr_votes = {}
            robot.team_ocr_votes[team] = robot.team_ocr_votes.get(team, 0.0) + weight
            if is_tentative_read(result):
                # Weak evidence: vote only, never a lock/unlock (see above).
                print(f"  Vision read (tentative p={float(conf):.2f}): Robot {canonical_id} "
                      f"+= {team} (w={weight:.2f})")
                continue
            self._handle_confirmed_vlm_contradiction(
                robot, team, float(conf), result.get("raw_read"), "main"
            )
            if robot.consecutive_tracker is None:
                robot.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
            locked_team, confirmed = robot.consecutive_tracker.update(team)
            if confirmed and locked_team and locked_team != robot.team_number:
                old_team = robot.team_number
                if old_team and robot.team_ocr_votes:
                    robot.team_ocr_votes.pop(old_team, None)
                robot.team_number = locked_team
                robot.team_number_confirmed = True
                self._clear_team_from_other_robots(robot.robot_id, locked_team)
                for event in self.scoring_events:
                    if event.robot_id == robot.robot_id:
                        event.team_number = locked_team
                verb = "overridden" if old_team else "confirmed"
                print(f"  Consecutive-lock {verb} (vision): Robot {canonical_id} = Team {locked_team} (was {old_team})")
            tag = "RE-READ" if robot.team_number_confirmed else "read"
            print(f"  Vision {tag}: Robot {canonical_id} += {team} "
                  f"(w={weight}, total={robot.team_ocr_votes[team]:.1f})")

    def _enforce_alliance_caps_by_color(self) -> None:
        """Ensure no alliance holds more than 3 robots. If one does, move the robots
        with the weakest color evidence to the other alliance (which has room, since
        total robots are capped at 6). Confirmed robots are kept (strongest evidence)."""
        for alliance, other in (("red", "blue"), ("blue", "red")):
            members = [r for r in self.robot_tracks.values() if r.alliance == alliance]
            if len(members) <= MAX_ROBOTS_PER_ALLIANCE:
                continue

            def color_margin(r):
                m = (r.red_votes - r.blue_votes) if alliance == "red" else (r.blue_votes - r.red_votes)
                return (1_000_000 if r.team_number_confirmed else 0) + m  # never move confirmed

            members.sort(key=color_margin)  # weakest evidence first
            for r in members[:len(members) - MAX_ROBOTS_PER_ALLIANCE]:
                print(f"  Alliance rebalance: Robot {r.robot_id} {alliance} -> {other} "
                      f"(weakest color evidence; B{r.blue_votes}/R{r.red_votes})")
                r.alliance = other
                r.team_number = None          # its old-alliance team no longer applies
                r.team_number_confirmed = False

    def _assign_alliances_by_embedding(self) -> None:
        """Split robots into the two alliances by clustering their appearance
        embeddings into 2 groups (a tiny cosine 2-means), then label the clusters
        red/blue. More robust than per-frame bumper-color detection because red vs
        blue bumpers form a strong, stable appearance split (the basketball-style
        team-clustering trick, supervised by the known roster). Only UNCONFIRMED
        robots are (re)assigned; confirmed robots keep their team-derived alliance
        and act as cluster anchors. Falls back to color-cap enforcement if there
        aren't enough embeddings to cluster yet."""
        robots = [r for r in self.robot_tracks.values() if r.appearance_embedding is not None]
        # A 2-way split is only meaningful with enough robots; with just 1-3 a cluster
        # could separate same-alliance robots (and arbitrarily label them). Below the
        # threshold, fall back to each robot's aggregate color-vote majority (stable
        # over the match, unlike per-frame HSV).
        if len(robots) < 4:
            for r in robots:
                if r.team_number_confirmed:
                    continue
                if r.red_votes > r.blue_votes:
                    r.alliance = "red"
                elif r.blue_votes > r.red_votes:
                    r.alliance = "blue"
            self._enforce_alliance_caps_by_color()
            return

        embs = np.stack([np.asarray(r.appearance_embedding, dtype=np.float64) for r in robots])
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)

        # 2-means with farthest-pair seeding (few points -> converges in a couple steps)
        sims = embs @ embs.T
        i0, j0 = np.unravel_index(int(np.argmin(sims)), sims.shape)
        c0, c1 = embs[i0].copy(), embs[j0].copy()
        labels = np.zeros(len(robots), dtype=int)
        for step in range(10):
            new = (embs @ c1 > embs @ c0).astype(int)
            if step > 0 and np.array_equal(new, labels):
                break
            labels = new
            m0, m1 = embs[labels == 0], embs[labels == 1]
            if len(m0):
                c0 = m0.mean(0); c0 /= np.linalg.norm(c0) + 1e-9
            if len(m1):
                c1 = m1.mean(0); c1 /= np.linalg.norm(c1) + 1e-9

        # Label the two clusters red/blue. Confirmed robots anchor strongly (their
        # team's alliance); unconfirmed contribute their accumulated color-vote margin.
        def cluster_score(k: int) -> float:
            s = 0.0
            for r, l in zip(robots, labels):
                if l != k:
                    continue
                if r.team_number_confirmed and r.team_number:
                    s += 100.0 if r.team_number in self.match_red_teams else -100.0
                else:
                    s += float(r.red_votes - r.blue_votes)
            return s

        cluster_alliance = ({0: "red", 1: "blue"} if cluster_score(0) >= cluster_score(1)
                            else {0: "blue", 1: "red"})
        for r, l in zip(robots, labels):
            if not r.team_number_confirmed:
                r.alliance = cluster_alliance[l]

        self._enforce_alliance_caps_by_color()

    def assign_teams_from_votes(self) -> None:
        """Assign teams from accumulated VLM read votes using an alliance-masked
        Hungarian, plus process-of-elimination for the last unread robot on an
        alliance. Alliance is roster-authoritative when a team is set and
        bumper-color-derived otherwise. Re-runs each interval; early misreads get
        outvoted over time.
        """
        if not self.match_teams:
            return

        # Only identities still alive in the registry take part: robot_tracks
        # is never pruned, and a dead identity's stale votes / confirmed team
        # stole teams from the robot actually on the field (qm11 80a1cd4c:
        # all 395 assignment rows named 8 identities, none alive at the end).
        live = live_robot_tracks(self.robot_tracks,
                                 getattr(self, "identity_registry", None))

        locked_teams = {r.team_number for r in live.values()
                        if r.team_number_confirmed and r.team_number}
        locked_robots = {r.robot_id for r in live.values()
                         if r.team_number_confirmed}

        # Per-robot alliance for the constraint is the field-tracker SLOT alliance
        # (bumper color), set every frame by the loop sync — authoritative in SP2.
        # Team assignment is masked to the slot's alliance; it never flips it.
        alliance_of_robot = {
            r.robot_id: (r.alliance if r.alliance in ("red", "blue") else "unknown")
            for r in live.values()
        }

        votes = {r.robot_id: dict(r.team_ocr_votes or {})
                 for r in live.values()}

        assignment = reid.assign_teams_alliance_masked(
            votes, alliance_of_robot,
            self.match_blue_teams, self.match_red_teams,
            locked_teams, locked_robots,
        )

        # Apply Hungarian assignments.
        for rid, team in assignment.items():
            r = self.robot_tracks[rid]
            if r.team_number_confirmed:
                continue
            if team is None:
                r.team_number = None
                continue
            v = (r.team_ocr_votes or {}).get(team, 0.0)
            total = sum((r.team_ocr_votes or {}).values()) or 1.0
            r.team_number = team
            r.team_number_confirmed = False
            self.diagnostic.record_assignment(
                frame=self._current_frame, robot_id=rid, team=team,
                alliance=r.alliance, confirmed=r.team_number_confirmed,
                votes_for_assigned=float(v), votes_total=float(total),
                top_team_share=float(v / total) if total else 0.0,
            )
            for event in self.scoring_events:
                if event.robot_id == rid:
                    event.team_number = team

        # Process-of-elimination: last roster team + last unidentified bumper-colored
        # robot → assign and auto-confirm. Subject to overturn by the audit (Task 6).
        team_of_robot = {rid: r.team_number for rid, r in live.items()}
        eliminated = reid.eliminate_last_team(
            alliance_of_robot, team_of_robot,
            self.match_blue_teams, self.match_red_teams,
        )
        for rid, team in eliminated.items():
            r = self.robot_tracks[rid]
            if r.team_number_confirmed:
                continue
            r.team_number = team
            r.team_number_confirmed = True
            if r.consecutive_tracker is None:
                r.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
            r.consecutive_tracker.locked_value = team
            r.consecutive_tracker.confirmed = True
            self._clear_team_from_other_robots(rid, team)
            self.diagnostic.record_elimination(
                frame=self._current_frame, robot_id=rid, team=team, alliance=r.alliance,
            )
            for event in self.scoring_events:
                if event.robot_id == rid:
                    event.team_number = team

    def _emit_diagnostic_snapshot(self, frame: int) -> None:
        """Build a snapshot dict from current state and hand to the recorder.

        `frame` is a SOURCE video frame number (not a processed-frame index),
        matching last_seen_frame / last_embedding_frame and every other
        diagnostic row.

        Reads embedding-freshness fields defensively via getattr — those fields
        are populated by the re-ID instrumentation in Task 6; before that lands,
        the snapshot still works with sensible defaults.
        """
        robots_state = []
        for r in self.robot_tracks.values():
            last_embed = getattr(r, "last_embedding_frame", None)
            embedding_info = {
                # None when no embedding ever recorded for this canonical.
                "age_frames": (frame - last_embed) if last_embed is not None else None,
                "last_match_similarity": getattr(r, "last_reid_similarity", None),
                "last_match_gap": getattr(r, "last_reid_gap", None),
            }
            # Use `is None` not `or` — frame 0 is a real frame number. Fall back
            # to `frame`, not positions_history[-1][0]: that is a processed
            # index and there is no reliable processed->source mapping.
            last_seen = getattr(r, "last_seen_frame", None)
            if last_seen is None:
                last_seen = frame
            robots_state.append({
                "robot_id": r.robot_id,
                "alliance": r.alliance,
                "team": r.team_number,
                "confirmed": bool(r.team_number_confirmed),
                "votes": dict(r.team_ocr_votes or {}),
                "red_votes": int(r.red_votes),
                "blue_votes": int(r.blue_votes),
                "last_seen_frame": int(last_seen),
                "embedding": embedding_info,
            })
        identified = {
            "red": [r.team_number for r in self.robot_tracks.values()
                    if r.team_number and r.alliance == "red"],
            "blue": [r.team_number for r in self.robot_tracks.values()
                     if r.team_number and r.alliance == "blue"],
        }
        roster = {"red": list(self.match_red_teams), "blue": list(self.match_blue_teams)}
        self.diagnostic.record_snapshot(
            frame=frame, robots_state=robots_state,
            roster=roster, identified=identified,
        )

    def _recent_events_data(self) -> list:
        """Display rows for the last 10 scoring events."""
        events_data = []
        for event in self.scoring_events[-10:]:
            robot = self.robot_tracks.get(event.robot_id)
            ident = self.identity_registry.identities.get(event.robot_id)
            slot_id = ident.active_slot if ident else None
            slot_label = self._slot_label(slot_id) if slot_id is not None else f"Robot {event.robot_id}"
            events_data.append({
                "frame": event.frame_num,
                "timestamp": event.timestamp,
                "alliance": event.alliance,
                "robot_id": event.robot_id,
                "slot": slot_label,
                "team_number": event.team_number,
                "team_candidate": (robot.team_number if robot else None),
                "robot_label": (
                    event.team_number
                    or (robot.team_number if robot and robot.team_number else None)
                    or slot_label
                ),
                "confidence": event.confidence
            })
        return events_data

    def _frame_stream_due(self, now: float) -> bool:
        """Rate-cap live-view frame sends to FRAME_STREAM_INTERVAL_SEC."""
        last = getattr(self, "_last_frame_stream_time", None)
        if last is not None and (now - last) < self.config.frame_stream_interval_sec:
            return False
        self._last_frame_stream_time = now
        return True

    # Websocket send channels. Each kind gets a bounded queue drained by a
    # background sender so a slow client never back-pressures inference:
    #   frame  — latest-only; the newest frame supersedes any unsent one
    #   status — latest-only; progress is latest-wins
    #   diag   — bounded backlog, sheds oldest under pressure; the JSONL file
    #            is the canonical record, the websocket copy is best-effort
    # Terminal messages (complete / error / final status) bypass the queues
    # via _send_ws after _stop_ws_senders has drained them.
    _WS_QUEUE_DEPTH = {"frame": 1, "status": 1, "diag": 64}

    @property
    def _frame_send_queue(self):
        return getattr(self, "_ws_queues", {}).get("frame")

    @property
    def _frame_sender_task(self):
        return getattr(self, "_ws_sender_tasks", {}).get("frame")

    def _ws_queue(self, kind: str) -> asyncio.Queue:
        queues = getattr(self, "_ws_queues", None)
        if queues is None:
            queues = self._ws_queues = {}
            self._ws_sender_tasks = {}
            self._ws_drop_counts = {}
        queue = queues.get(kind)
        if queue is None:
            queue = queues[kind] = asyncio.Queue(maxsize=self._WS_QUEUE_DEPTH[kind])
        task = self._ws_sender_tasks.get(kind)
        if task is None or task.done():
            self._ws_sender_tasks[kind] = asyncio.get_running_loop().create_task(
                self._ws_sender_loop(queue)
            )
        return queue

    def _note_status(self, payload) -> None:
        """Remember a status payload's progress/message for /api/job/active.

        Runs before any send or shedding, so the last value is kept even with
        no websocket attached (a swarm driver that dropped, a closed tab).
        A payload without a key leaves the previous value in place."""
        if not isinstance(payload, dict) or payload.get("type") != "status":
            return
        progress = payload.get("progress")
        if isinstance(progress, (int, float)) and not isinstance(progress, bool):
            self.last_progress = float(progress)
        message = payload.get("message")
        if message:
            self.last_message = str(message)

    def _enqueue_ws(self, kind: str, payload) -> None:
        """Queue a payload for its kind's sender without ever blocking the
        inference loop; when the queue is full the oldest payload is shed."""
        self._note_status(payload)
        queue = self._ws_queue(kind)
        while True:
            try:
                queue.put_nowait(payload)
                return
            except asyncio.QueueFull:
                try:
                    dropped = queue.get_nowait()
                except asyncio.QueueEmpty:
                    continue
                self._ws_drop_counts[kind] = self._ws_drop_counts.get(kind, 0) + 1
                # A dropped frame's unsent VLM crops ride along on the
                # replacement so a slow client still sees every crops batch.
                if (kind == "frame" and payload is not None and dropped is not None
                        and dropped.get("ocr_crops") is not None
                        and payload.get("ocr_crops") is None):
                    payload["ocr_crops"] = dropped["ocr_crops"]

    def _enqueue_frame_payload(self, payload) -> None:
        self._enqueue_ws("frame", payload)

    async def _ws_sender_loop(self, queue: asyncio.Queue) -> None:
        while True:
            payload = await queue.get()
            if payload is None:  # stop sentinel
                return
            await self._send_ws(payload)

    async def _stop_ws_senders(self, drain: bool = True) -> None:
        """Stop every sender task. With drain=True pending payloads are sent
        first (call before the `complete` message so ordering holds); with
        drain=False the tasks are cancelled immediately."""
        tasks = getattr(self, "_ws_sender_tasks", None)
        if not tasks:
            return
        queues = self._ws_queues
        self._ws_sender_tasks = {}
        pending = {k: t for k, t in tasks.items() if t is not None and not t.done()}
        for kind, task in pending.items():
            if drain:
                # Hand off the stop sentinel WITHOUT ever blocking completion
                # forever: an unbounded put() on these maxsize-1 queues wedged
                # a finished job for 60+ minutes when its sender was stuck
                # inside a stalled send. Fast path first; a full queue means
                # the sender is mid-send (or not yet scheduled), so give it
                # one bounded-send window (bounded _send_ws frees the slot
                # within WS_SEND_TIMEOUT) — the sentinel still lands BEHIND
                # any pending payload, preserving drain-before-complete
                # ordering for healthy senders — then give up and cancel.
                try:
                    queues[kind].put_nowait(None)
                except asyncio.QueueFull:
                    try:
                        await asyncio.wait_for(
                            queues[kind].put(None),
                            timeout=WS_SEND_TIMEOUT + WS_STOP_GRACE)
                    except asyncio.TimeoutError:
                        task.cancel()
            else:
                task.cancel()
        for task in pending.values():
            try:
                # Bounded for the same reason: at most one in-flight send
                # resolves at WS_SEND_TIMEOUT (detaching the socket, so the
                # rest of the backlog short-circuits); a task still alive
                # past that is wedged — cancel it rather than hang the job.
                await asyncio.wait_for(task, timeout=WS_SEND_TIMEOUT + WS_STOP_GRACE)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass
        diag_drops = getattr(self, "_ws_drop_counts", {}).get("diag", 0)
        if diag_drops:
            print(f"  [ws] shed {diag_drops} diagnostic record(s) under "
                  f"backpressure (JSONL on disk is complete)")

    async def _stop_frame_sender(self, drain: bool = True) -> None:
        await self._stop_ws_senders(drain=drain)

    async def _warn_degraded(self, component: str, message: str) -> None:
        """Surface a quality-degrading failure (tracker fallback, gallery disabled,
        evidence loss) to the client. One websocket message per component;
        repeats only bump the count so a per-frame failure can't spam."""
        warnings = getattr(self, "degradation_warnings", None)
        if warnings is None:
            warnings = self.degradation_warnings = []
        existing = next((w for w in warnings if w["component"] == component), None)
        if existing is not None:
            existing["count"] += 1
            return
        warnings.append({"component": component, "message": message, "count": 1})
        print(f"  [DEGRADED] {component}: {message}")
        self._append_to_closed_job_log(f"[DEGRADED] {component}: {message}")
        await self._send_ws({
            "type": "degradation_warning",
            "component": component,
            "message": message,
        })

    def _append_to_closed_job_log(self, text: str) -> None:
        """The post-job stages (window labels, floor-fuel save, replay save)
        run after _close_log_file, so their prints reach only the server's
        stdout. A degradation warning still belongs in the match log, where a
        finished job is reviewed: append it there. No-op while the log is open
        (print already mirrors into it) or when no log was opened."""
        if getattr(self, "_log_file", None) is not None:
            return
        path = getattr(self, "_log_path", None)
        if not path:
            return
        try:
            stamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"[{stamp}] (post-job) {text}\n")
        except Exception:
            pass

    async def _send_ws(self, payload: dict) -> bool:
        """Serialize websocket writes and isolate transport failures from inference."""
        self._note_status(payload)
        websocket = self.websocket
        if websocket is None:
            return False
        try:
            async with self._websocket_send_lock:
                if self.websocket is not websocket:
                    return False
                # Bounded: uvicorn's send can await forever on a stalled
                # transport (even after the client disconnects), wedging any
                # sender under the send lock. wait_for CANCELS the underlying
                # send on timeout, which also releases the send lock for the
                # other senders; the socket is treated as failed below.
                await asyncio.wait_for(
                    websocket.send_json(payload), timeout=WS_SEND_TIMEOUT)
            return True
        except asyncio.TimeoutError:
            # Same treatment as a transport failure: a send that can't finish
            # within the bound is a dead/stalled socket, not a slow client
            # (queue shedding already absorbs slow-client backpressure).
            if self.websocket is websocket:
                self.websocket = None
            print(f"  WebSocket send timed out after {WS_SEND_TIMEOUT}s; "
                  f"detaching socket")
            return False
        except (WebSocketDisconnect, RuntimeError, ConnectionError):
            if self.websocket is websocket:
                self.websocket = None
            return False
        except Exception as e:
            if self.websocket is websocket:
                self.websocket = None
            print(f"  WebSocket send failed: {type(e).__name__}: {e}")
            return False

    async def _diagnostic_ws_send(self, record: dict) -> None:
        """Push one diagnostic record over the existing websocket. Best-effort:
        the JSONL file is the canonical record, so records ride the bounded
        diag queue and shed oldest if a slow client falls behind."""
        msg_type = ("diagnostic_snapshot"
                   if record.get("type") == "snapshot"
                   else "diagnostic_event")
        self._enqueue_ws("diag", {"type": msg_type, "record": record})

    def audit_overturn_confirmations(self) -> None:
        """Let a wrong locked identity self-correct. For each confirmed robot,
        if a different roster team's accumulated VLM votes exceed the current
        label's by `OVERTURN_VOTE_MARGIN`, unlock the robot — the next
        `assign_teams_from_votes` will re-assign it from the now-broader pool."""
        for r in self.robot_tracks.values():
            if not r.team_number_confirmed or not r.team_number:
                continue
            new_team = reid.audit_overturn(
                current_team=r.team_number,
                votes=r.team_ocr_votes or {},
                margin=OVERTURN_VOTE_MARGIN,
            )
            if new_team is None:
                continue
            self.diagnostic.record_overturn(
                frame=self._current_frame, robot_id=r.robot_id,
                old_team=r.team_number, challenger_team=new_team,
                current_votes=float((r.team_ocr_votes or {}).get(r.team_number, 0.0)),
                challenger_votes=float((r.team_ocr_votes or {}).get(new_team, 0.0)),
            )
            r.team_number_confirmed = False

    def assign_identities_now(self) -> None:
        """Periodic one-to-one assignment of unlocked tracks to reference teams.

        OCR/Qwen-confirmed tracks (and their teams) are locked out. The Hungarian
        match fills the rest with a uniqueness guarantee; results accumulate as
        votes and confirm once stable.
        """
        if not self._reference_embeddings:
            return
        track_embeds = {r.robot_id: r.appearance_embedding for r in self.robot_tracks.values()}
        alliance_of_track = {r.robot_id: r.alliance for r in self.robot_tracks.values()}
        alliance_of_team = {t: "blue" for t in self.match_blue_teams}
        alliance_of_team.update({t: "red" for t in self.match_red_teams})
        locked_tracks = {r.robot_id for r in self.robot_tracks.values() if r.team_number_confirmed}
        locked_teams = {r.team_number for r in self.robot_tracks.values()
                        if r.team_number_confirmed and r.team_number}

        assignment = reid.assign_identities(
            track_embeds, self._reference_embeddings,
            alliance_of_track, alliance_of_team,
            locked_tracks, locked_teams, ASSIGN_MAX_COST,
        )

        for robot_id, team in assignment.items():
            if team is None:
                continue
            robot = self.robot_tracks.get(robot_id)
            if robot is None or robot.team_number_confirmed:
                continue
            if robot.appearance_votes is None:
                robot.appearance_votes = {}
            robot.appearance_votes[team] = robot.appearance_votes.get(team, 0) + 1
            top = max(robot.appearance_votes, key=robot.appearance_votes.get)
            if robot.appearance_votes[top] >= APPEARANCE_CONFIRM_VOTES:
                robot.team_number = top
                robot.team_number_confirmed = True
                # Alliance stays the field-tracker slot (bumper) alliance (SP2).
                for event in self.scoring_events:
                    if event.robot_id == robot_id:
                        event.team_number = top

    def _clear_team_from_other_robots(self, confirmed_robot_id: int, team: str) -> None:
        """When a team is confirmed on one robot, clear it from all other robots.
        Removes tentative team_number assignments and purges the team from
        OCR/appearance vote dicts so no other robot can claim it."""
        for r in self.robot_tracks.values():
            if r.robot_id == confirmed_robot_id:
                continue
            # Clear this team from any other robot (tentative OR confirmed)
            # A team can only physically be on one robot
            if r.team_number == team:
                print(f"  Cleared team {team} from robot {r.robot_id} "
                      f"(confirmed={r.team_number_confirmed}, now confirmed on robot {confirmed_robot_id})")
                r.team_number = None
                r.team_number_confirmed = False
            # Purge from vote dicts so it can't accumulate votes elsewhere
            if r.team_ocr_votes and team in r.team_ocr_votes:
                del r.team_ocr_votes[team]
            if r.appearance_votes and team in r.appearance_votes:
                del r.appearance_votes[team]
            ident = self.identity_registry.identities.get(r.robot_id)
            if ident is not None and ident.team_number == team:
                ident.team_number = None
                ident.is_confirmed = False
                ident.confidence = min(ident.confidence, 0.4)
                self._request_immediate_read(ident, IMMEDIATE_ROSTER_CLEAR)
                self._mf_flush(ident.identity_id, "roster_clear")

    def ocr_score(self, overhead_frame: np.ndarray, alliance: str) -> Optional[int]:
        """OCR a single alliance score from the overhead crop of the scoreboard.
        Regions are in overhead crop coordinate space (drawn by user on overhead crop).
        Returns the raw OCR value if it's a valid number (0-999).
        Caller is responsible for calibration logic."""
        if overhead_frame is None or overhead_frame.size == 0:
            return None
        fh, fw = overhead_frame.shape[:2]
        region_key = f"{alliance}_center"
        if region_key not in self.ocr_regions:
            return None
        x, y, w, h = self.ocr_regions[region_key]
        if x + w > fw or y + h > fh or w <= 0 or h <= 0:
            return None
        roi = overhead_frame[y:y+h, x:x+w]
        if roi.size == 0:
            return None
        
        # Preprocess
        roi_resized = cv2.resize(roi, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
        _, roi_thresh = cv2.threshold(roi_gray, 150, 255, cv2.THRESH_BINARY)
        
        text = pytesseract.image_to_string(roi_thresh, config=OCR_CONFIG).strip()
        
        if text and text.isdigit():
            score = int(text)
            # Basic sanity: FRC scores don't exceed a few hundred
            if 0 <= score <= 999:
                return score
        
        return None

    def read_match_clock(self, overhead_frame: np.ndarray) -> Optional[int]:
        """Read the configured match-clock ROI from an overhead-crop frame.

        Called from the clock-scan OCR thread pool: it only reads
        ``self.ocr_regions`` (fixed before the scan starts) and each
        pytesseract call runs in its own subprocess on its own temp file."""
        return read_match_clock_roi(overhead_frame, self.ocr_regions.get("match_clock"))

    def _clock_scan_cache_path(self, sample_step: int) -> Path:
        """Cache key = video CONTENT fingerprint, not filename: every job
        re-uploads the same bytes under a fresh uuid name, so the name is
        useless as a key while size+head-hash is stable and cheap."""
        return clock_scan_cache_path(self.video_path, sample_step, self.overhead_height)

    def _scan_match_clock(self) -> List[Tuple[int, Optional[int]]]:
        """Sparse-decode the source video and OCR the clock every half second.

        Results are cached per video content: the scan is deterministic given
        the same bytes and sampling params, and at ~60s per scan it dominated
        repeat-analysis (A/B) turnaround."""
        sample_step = max(1, int(round(self.video_fps * MATCH_CLOCK_SAMPLE_SECONDS)))
        cache_path = self._clock_scan_cache_path(sample_step)
        try:
            cached = json.loads(cache_path.read_text())
            print(f"  Clock scan: cache hit ({cache_path.name})")
            return [(int(i), None if v is None else int(v)) for i, v in cached]
        except (OSError, ValueError):
            pass
        samples = scan_clock_samples(
            self.video_path, self.total_frames, sample_step,
            self.overhead_height, self.read_match_clock,
        )
        try:
            cache_path.write_text(json.dumps(samples))
        except OSError:
            pass
        return samples

    def _detect_auto_start_indicator(self, auto_period: dict) -> Tuple[int, str]:
        """``(true_start_frame, start_method)`` for the auto period.

        The auto ``start_frame`` is the last sample still reading 0:20, which
        trails the real start by 0.65-1.72 s. The scoreboard's start arrows
        (2026) mark the real start to the frame; without them (2025, or an
        ambiguous window) fall back to ``start_frame`` minus the measured
        median lag. Never raises: a failure here must not fail the job."""
        fps = self.video_fps if self.video_fps and self.video_fps > 0 else 30.0
        start = int(auto_period["start_frame"])
        first = int(auto_period.get("clock_first_frame", 0))
        lo = max(first, start - int(round(3.0 * fps)))
        hi = min(max(0, self.total_frames - 1), start + int(round(1.0 * fps)))
        try:
            onset = detect_start_indicator_onset(self.video_path, lo, hi)
        except Exception as e:  # noqa: BLE001 - optional refinement only
            print(f"  [timer] auto start indicator detection failed: {e}")
            onset = None
        # The arrows can only light at or before the clock's first tick
        # (start_frame + one 0.5 s sample); a later onset is something else.
        if onset is not None and lo <= onset <= start + int(round(0.5 * fps)):
            return int(onset), "indicator"
        return (
            max(first, start - int(round(MATCH_CLOCK_AUTO_START_OFFSET_SECONDS * fps))),
            "clock_offset",
        )

    def update_hub_positions(self, detections: sv.Detections) -> None:
        """Update hub positions and bounding boxes from hub_opening detections.
        If event_hub_positions are set, use them for alliance assignment (static).
        Otherwise fall back to midpoint-based initial assignment."""
        # Hub detections intentionally come from the existing 3-class model.
        hub_mask = detections.class_id == 2
        if not np.any(hub_mask):
            return
        
        hub_boxes = detections.xyxy[hub_mask]
        
        for box in hub_boxes:
            x_center = (box[0] + box[2]) / 2
            y_center = (box[1] + box[3]) / 2
            
            found = False
            for hub in self.hubs:
                if abs(hub.x - x_center) < 100:
                    # Smooth with EMA
                    a = 0.3
                    hub.x = hub.x * (1 - a) + x_center * a
                    hub.y = hub.y * (1 - a) + y_center * a
                    hub.x1 = hub.x1 * (1 - a) + float(box[0]) * a
                    hub.y1 = hub.y1 * (1 - a) + float(box[1]) * a
                    hub.x2 = hub.x2 * (1 - a) + float(box[2]) * a
                    hub.y2 = hub.y2 * (1 - a) + float(box[3]) * a
                    found = True
                    break
            
            if not found and len(self.hubs) < 2:
                # Determine alliance from saved hub positions or fallback to midpoint
                alliance = self._assign_hub_alliance(x_center, y_center)
                self.hubs.append(DetectedHub(
                    x=x_center, y=y_center, alliance=alliance,
                    x1=float(box[0]), y1=float(box[1]),
                    x2=float(box[2]), y2=float(box[3])
                ))
        
        if len(self.hubs) == 2:
            self.hubs.sort(key=lambda h: h.x)

    def _assign_hub_alliance(self, x: float, y: float) -> str:
        """Assign alliance to a detected hub based on saved positions or midpoint."""
        if event_hub_positions:
            # Use saved hub positions — assign to closest saved position
            sx = self.video_width / 1920.0
            blue_pos = event_hub_positions.get('blue')
            red_pos = event_hub_positions.get('red')
            if blue_pos and red_pos:
                # Scale saved positions to current video resolution
                blue_x = blue_pos[0] * sx
                red_x = red_pos[0] * sx
                dist_blue = abs(x - blue_x)
                dist_red = abs(x - red_x)
                return "blue" if dist_blue < dist_red else "red"
        # Fallback: left = red, right = blue
        midpoint = self.video_width / 2
        return "red" if x < midpoint else "blue"

    def _team_hud_label(self, robot, fallback: str) -> tuple[str, bool]:
        """Return a display label and whether the team is confirmed.

        VLM/OCR votes may exist before the interval assignment step promotes a
        team into `robot.team_number`; show those leading votes so the HUD makes
        active team-number reads visible immediately.
        """
        if robot is None:
            return f"{fallback} no #", False
        if robot.team_number and robot.team_number_confirmed:
            # A confirmed team is the current best identity, never a permanent
            # lock — a sustained contradicting read will still override it. Drop
            # the old "(100%)" so the HUD never implies certainty; the absence of
            # a trailing "?" already distinguishes confirmed from a leading guess.
            # (cv2 Hershey fonts are ASCII-only, so no unicode marker here.)
            return f"{robot.team_number} S{robot.scores}", True

        best_team = robot.team_number
        best_vote = 0.0
        if robot.team_ocr_votes:
            # Cross-slot claim arbitration: a tentative "TEAM?" renders only
            # on the robot with the highest accumulated vote for that team —
            # votes gathered across batches otherwise put the same guess on
            # two slots at once (qm11: B1 and B3 both showed "2992?").
            winners = tentative_claim_winners({
                rid: getattr(r, "team_ocr_votes", None) or {}
                for rid, r in live_robot_tracks(
                    self.robot_tracks,
                    getattr(self, "identity_registry", None)).items()
            })
            owned_team, owned_vote = best_owned_team(
                robot.team_ocr_votes, robot.robot_id, winners)
            if owned_team:
                best_team, best_vote = owned_team, owned_vote
            elif best_team and winners.get(best_team) not in (None, robot.robot_id):
                # its assigned team_number is also claimed elsewhere — show no #
                best_team = None
        if best_team:
            if best_vote:
                conf = min(99, int(best_vote / OCR_TEAM_CONFIRM_VOTES * 100))
            else:
                conf = 50
            return f"{best_team}? ({conf}%) S{robot.scores}", False
        return f"{fallback} no # S{robot.scores}", False

    def _nearest_track_for_detection(self, det, track_outs, max_dist_m: float = 0.85):
        best = None
        best_d = max_dist_m
        dp = np.array(det.pos, float)
        for t in track_outs:
            if t.state == "empty":
                continue
            d = float(np.linalg.norm(dp - np.array(t.pos, float)))
            if d <= best_d:
                best = t
                best_d = d
        return best

    def _draw_bumper_hud(self, img: np.ndarray, box, alliance: str, label: str,
                         slot_id: Optional[int] = None, cal=None, field_pos=None,
                         vel=None, mask: Optional[np.ndarray] = None) -> None:
        """Draw bumper-specific evidence over a camera view (hud_draw.draw_robot
        with the live flags)."""
        hud_draw.draw_robot(img, box, alliance, label, _live_hud_flags(), slot_id=slot_id,
                            cal=cal, field_pos=field_pos, vel=vel, mask=mask)

    def _draw_projected_robot_plane(self, img: np.ndarray, cal, field_pos, vel, color, box=None) -> None:
        """Bumper-ground strip + motion arrow (hud_draw.draw_projected_robot_plane)."""
        hud_draw.draw_projected_robot_plane(img, cal, field_pos, vel, color,
                                            _live_hud_flags(), box)

    def _camera_panel(self, view, composite_frame, paired, track_outs=None, max_width=720,
                      record: Optional[list] = None, moving: bool = False) -> np.ndarray:
        """One corner-camera panel with live labels. ``record`` (a list, or
        None) receives the draw-list entry of every detection drawn."""
        track_outs = track_outs or []
        entries = []
        for det, _crop_b64 in paired:
            t = self._nearest_track_for_detection(det, track_outs)
            robot = self._get_or_create_slot_track(t.slot_id) if t is not None else None
            fallback = f"{det.color} bumper" if det.color != "unknown" else "bumper?"
            label, _confirmed = self._team_hud_label(robot, fallback)
            alliance = robot.alliance if robot is not None else det.color
            entries.append({
                "box": det.box, "alliance": alliance, "label": label,
                "slot_id": t.slot_id if t is not None else None,
                "cal": view.calibration,
                "field_pos": t.pos if t is not None else det.pos,
                "vel": t.vel if t is not None else None,
                "score": robot.scores if robot is not None else None,
            })
        if record is not None:
            record.extend({
                "slot": self._slot_label(e["slot_id"]) if e["slot_id"] is not None else None,
                "alliance": e["alliance"] if e["alliance"] in ("red", "blue") else None,
                "box": [float(v) for v in e["box"][:4]],
                "score": int(e["score"]) if e["score"] is not None else None,
                "live_text": e["label"]} for e in entries)
        panel = view.extract(composite_frame)
        if moving:      # camera_segments: this camera is between steady segments
            hud_draw.draw_note(panel, CAMERA_MOVING_NOTE)
        # A camera_segments slice ("corner_left~1") is titled by its camera.
        return hud_draw.camera_panel(_cam_of(view), panel, entries,
                                     _live_hud_flags(), max_width=max_width)

    def _camera_in_gap(self, camera: str, frame_num: int) -> bool:
        """camera_segments: ``camera`` is moving (between steady segments) at
        ``frame_num`` (``_camera_gaps`` [f0, f1] inclusive)."""
        for f0, f1 in (getattr(self, "_camera_gaps", None) or {}).get(camera, ()):
            if f0 <= frame_num <= f1:
                return True
        return False

    def _maybe_draw_field_wireframe(self, frame, frame_num: Optional[int] = None) -> None:
        """When the field_wireframe_overlay knob is on, draw the reprojected field
        (perimeter, grid, hubs, bumps, towers, trenches) onto the main-view frame.
        ``frame`` is crop-local (origin at the main crop's top-left), matching what
        cal.field_to_image projects to. Best-effort: a poorly-conditioned calibration
        can make projection blow up, so a draw failure must never sink inference."""
        if not getattr(self.config, "field_wireframe_overlay", False):
            return
        # camera_segments: the main slice active at this frame (self.calib off).
        cal = self._main_calib_at(frame_num) if frame_num is not None else self.calib
        if cal is None or self.field_model is None:
            return
        try:
            _draw_field_overlay(frame, cal, self.field_model)
        except Exception as e:
            print(f"  [wireframe] overlay draw skipped: {e}")

    def _compose_hud_frame(self, annotated_frame, radar_img, camera_panels) -> np.ndarray:
        """Stack a larger field/corner-camera dashboard below the main view."""
        return hud_draw.compose(annotated_frame, radar_img, camera_panels)

    def _live_main_mask(self, slot_id, frame_num, fused, view_shape) -> Optional[np.ndarray]:
        """The slot's SAM mask in main-view pixels this frame, or None."""
        local_idx = self.tracker_source_to_local.get(frame_num)
        registry_track_id = next(
            (track_id for track_id, mapped_slot in self.field_tracker._id_to_slot.items()
             if mapped_slot == slot_id),
            None,
        )
        if registry_track_id is None:
            return None
        obs = next((item for item in fused if item.track_id == registry_track_id), None)
        if obs is None:
            return None
        mask = None
        for camera, det_id in obs.members:
            # camera_segments: a main slice ("main~1") has its own local index space.
            if not _is_main_cam(camera) or camera not in self.tracker_raw:
                continue
            cam_idx = (local_idx if camera == "main" else
                       self.tracker_view_source_to_local.get(camera, {}).get(frame_num))
            entry = self.tracker_raw[camera].get(cam_idx, {}).get(det_id)
            if entry is not None:
                mask2d = entry.get("mask")
                if mask2d is not None:
                    main_view = next((view for view in self.views if view.name == camera), None)
                    top_offset_px = 0
                    if main_view is not None:
                        top_crop_frac = (
                            getattr(main_view.calibration, "robot_track_top_crop", 0.0) or 0.0
                        ) if ROBOT_TRACK_TOP_CROP_ENABLED else 0.0
                        top_offset_px = int(view_shape[0] * top_crop_frac)
                    mask = _restore_mask_to_view(mask2d, view_shape, top_offset_px)
            break
        return mask

    def _live_hud(self, overhead_frame, frame, detections, tracked_robot_boxes, track_outs,
                  per_camera, fused, frame_num, draw_line: Optional[dict] = None) -> np.ndarray:
        """The live HUD frame: main view (wireframe, hub/ball boxes, robots,
        coasting ghosts, hubs, OCR regions) + field map + corner panels, all
        through web/hud_draw.py with live labels and the live flags.

        ``draw_line`` (hud_post_render): a dict filled with what was drawn
        this frame, the draw-list line of spec section 3 (without ``"i"``)."""
        flags = _live_hud_flags()
        rec = draw_line
        if rec is not None:
            rec.update(frame_num=int(frame_num), main_thumb=hud_draw.main_thumb(overhead_frame),
                       main=[], corners={}, hubs=[], hub_boxes=[], radar=[])
            if flags.ball_boxes:
                rec["ball_boxes"] = []
        annotated_frame = overhead_frame.copy()
        # Optional verification pass: lay the reprojected field wireframe down
        # first so robot/ball/hub HUD draws on top of it (and it's baked into
        # both the live stream and the recorded replay).
        self._maybe_draw_field_wireframe(annotated_frame, frame_num)
        if self._camera_in_gap("main", frame_num):
            hud_draw.draw_note(annotated_frame, CAMERA_MOVING_NOTE)
        main_cal = self._main_calib_at(frame_num)
        track_by_slot = {t.slot_id: t for t in track_outs}

        # Ball / hub detection boxes. Robots come from the tracker slots below.
        # Per-ball boxes are visual noise (hundreds per frame): only with the flag.
        conf = getattr(detections, "confidence", None)
        for i in range(len(detections)):
            class_id = detections.class_id[i]
            if class_id == 1 or (class_id == 0 and not flags.ball_boxes):
                continue
            box = detections.xyxy[i]
            if class_id == 0:
                hud_draw.draw_ball_box(annotated_frame, box)
            else:
                hud_draw.draw_hub_box(annotated_frame, box)
            if rec is not None:
                rec["ball_boxes" if class_id == 0 else "hub_boxes"].append(
                    [float(v) for v in box[:4]]
                    + [float(conf[i]) if conf is not None else None])

        # Robots are drawn from visible tracker slots. Their boxes and
        # alliance colors originate from the bumper-model path.
        for slot_id, box in tracked_robot_boxes:
            robot = self._get_slot_track_if_exists(slot_id)
            if robot is None:
                continue
            label, _confirmed = self._team_hud_label(robot, self._slot_label(slot_id))
            track = track_by_slot.get(slot_id)
            mask = (self._live_main_mask(slot_id, frame_num, fused, overhead_frame.shape)
                    if self.use_mask_tracker else None)
            hud_draw.draw_robot(
                annotated_frame, box, robot.alliance, label, flags, slot_id=slot_id,
                cal=main_cal, field_pos=(track.pos if track else robot.field_position),
                vel=track.vel if track else None, mask=mask)
            if rec is not None:
                rec["main"].append({
                    "slot": self._slot_label(slot_id), "slot_id": int(slot_id),
                    "alliance": robot.alliance, "box": [float(v) for v in box[:4]],
                    "ghost": False, "score": int(robot.scores),
                    "mask_poly": hud_draw.mask_poly(mask)})

        # Coasting tracks: position alive, mask gone. Without a ghost
        # they are indistinguishable from never-seen robots in the
        # camera view (they only show on the field map).
        if flags.coasting_ghost:
            drawn_slots = {sid for sid, _ in tracked_robot_boxes}
            for slot_id, gbox in select_coasting_ghosts(track_outs):
                if slot_id in drawn_slots:
                    continue
                robot = self._get_slot_track_if_exists(slot_id)
                if robot is None:
                    continue
                label, _ = self._team_hud_label(robot, self._slot_label(slot_id))
                hud_draw.draw_ghost(annotated_frame, gbox, robot.alliance, label)
                if rec is not None:
                    rec["main"].append({
                        "slot": self._slot_label(slot_id), "slot_id": int(slot_id),
                        "alliance": robot.alliance, "box": [float(v) for v in gbox[:4]],
                        "ghost": True, "score": int(robot.scores), "mask_poly": None})

        for hub in self.hubs:
            hud_draw.draw_hub(annotated_frame, hub.x, hub.y, hub.alliance)
            if rec is not None:
                rec["hubs"].append({"alliance": hub.alliance, "x": float(hub.x),
                                    "y": float(hub.y)})

        # OCR score regions, so the user can verify placement.
        hud_draw.draw_ocr_regions(annotated_frame, self.ocr_regions)

        # Radar + corner camera HUD panels live in a dashboard below the video.
        radar_tracks = []
        radar_seen_slots = set()
        for t in track_outs:
            if t.state == "empty":
                continue
            radar_seen_slots.add(t.slot_id)
            trail = self._radar_trails.setdefault(t.slot_id, deque(maxlen=16))
            trail.append(t.pos)
            slot_track = self._get_slot_track_if_exists(t.slot_id)
            team = slot_track.team_number if slot_track is not None else None
            radar_tracks.append(RadarTrack(
                pos=t.pos, alliance=t.alliance,
                team=team or self._slot_label(t.slot_id),
                slot_id=t.slot_id, state=t.state,
                corner_only=t.corner_only, trail=tuple(trail)))
            if rec is not None:
                rec["radar"].append({
                    "slot": self._slot_label(t.slot_id), "alliance": t.alliance,
                    "pos": [float(t.pos[0]), float(t.pos[1])], "state": t.state,
                    "corner_only": bool(t.corner_only),
                    "trail": [[float(p[0]), float(p[1])] for p in trail],
                    # blind_zone_coast: coasting held in a camera blind zone.
                    **({"blind": True}
                       if (t.state == "coasting" and getattr(self, "_blind_zones", None)
                           and (self._occ or {}).get(t.slot_id, {}).get("blind"))
                       else {})})
        # A slot that vanished re-seeds its trail from scratch.
        for sid in list(self._radar_trails):
            if sid not in radar_seen_slots:
                del self._radar_trails[sid]
        _ff_payload = (
            self._floor_fuel_tracker.radar_payload()
            if getattr(self, "_floor_fuel_tracker", None) is not None
            else None
        )
        _ff_launches = (
            self._fuel_launch_detector.active_radar_actions()
            if getattr(self, "_fuel_launch_detector", None) is not None
            else None
        )
        radar_img = self.radar.render(
            radar_tracks,
            floor_fuel=_ff_payload,
            pieces=(_ff_payload.get("pieces") if _ff_payload else None),
            launches=_ff_launches,
        )
        # One panel per physical corner camera (camera_segments: the slice active
        # at this frame), recorded under the camera's name.
        camera_panels = [
            self._camera_panel(v, frame, per_camera.get(v.name, []), track_outs,
                               record=(rec["corners"].setdefault(_cam_of(v), [])
                                       if rec is not None else None),
                               moving=self._camera_in_gap(_cam_of(v), frame_num))
            for v in self._panel_views(frame_num)
        ]
        return hud_draw.compose(annotated_frame, radar_img, camera_panels)

    def _init_floor_fuel(self) -> None:
        """Initialize the hybrid 2026 floor-fuel density + piece + launch + 60Hz ball tracker."""
        self._floor_fuel_tracker = None
        self._floor_fuel_frames = []
        self._floor_fuel_persons = {}
        self._floor_fuel_persons_t = -1e9
        self._fuel_launch_detector = None
        self._fuel_launch_timeline = []
        self._fuel_launch_video_timeline = []
        self._airborne_ball_tracker = None
        self._fuel_score_timeline = []
        self._match13_xp = {}
        self._high_hz_ring = deque(maxlen=15)
        self._high_hz_was_active = False
        self._floor_fuel_perf = {}
        self._live_solo_pts = {}
        self._live_solo_s = {}
        if not bool(getattr(self.config, "floor_fuel_track", True)):
            return
        if self.field_model is None or not getattr(self, "views", None):
            return
        try:
            from web.field.season import season_for_event
            if season_for_event(self.event_key).year != 2026:
                return
            from web.field.airborne_ball_tracker import AirborneBallTracker, AirborneTrackerConfig
            from web.field.floor_fuel import FloorFuelConfig, FloorFuelTracker, ViewSpec
            from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector
            from web import match13
            from web.scouting import field_rules
            rules = field_rules.auto_rules(2026)
            az = rules.alliance_zone_x if rules else self.field_model.length_m / 3.0
            specs = []
            for v in self.views:
                cal = v.calibration
                if cal is None:
                    continue
                masks = list(getattr(v, "masks", ()) or ())
                if v.name == "main":
                    mw, mh = cal.image_size
                    # Mask only animated center clock/score digits + corner counters (keep hopper sky clear!)
                    masks.extend([
                        (int(round(mw * 0.35)), 0, int(round(mw * 0.30)), int(round(mh * 0.18))),
                        (0, 0, int(round(mw * 0.14)), int(round(mh * 0.14))),
                        (int(round(mw * 0.86)), 0, int(round(mw * 0.14)), int(round(mh * 0.14))),
                    ])
                specs.append(ViewSpec(
                    name=v.name, cal=cal, crop=getattr(v, "crop", None),
                    masks=masks, is_corner=(v.name != "main"),
                ))
            if not specs:
                return
            dims = (self.field_model.length_m, self.field_model.width_m)
            self._floor_fuel_tracker = FloorFuelTracker(
                dims, specs,
                config=FloorFuelConfig(
                    yolo_piece_weights="models/fuel_yolo26s.pt",
                    yolo_piece_rect=bool(getattr(self.config, "floor_fuel_yolo_rect", False))),
                prisms=self.hub_prisms,
                alliance_zone_x=az,
            )
            self._fuel_launch_detector = FuelLaunchDetector(
                dims, specs, cfg=FuelLaunchConfig(), prisms=self.hub_prisms,
                alliance_zone_x=az,
            )
            self._airborne_ball_tracker = AirborneBallTracker(
                dims, specs,
                cfg=AirborneTrackerConfig(
                    main_only_high_hz=not bool(getattr(self.config, "airborne_corner_views", True)),
                    stream_floor=bool(getattr(self.config, "airborne_stream_floor", False)),
                    pass_gate=bool(getattr(self.config, "airborne_pass_gate", True)),
                    hidden_shooter=bool(getattr(self.config, "airborne_hidden_shooter", False)),
                    zone_visitor_rule=bool(getattr(self.config, "airborne_zone_visitor", True))),
                prisms=self.hub_prisms,
                alliance_zone_x=az,
                video_fps=(float(self.video_fps) if getattr(self, "video_fps", 0) else None),
            )
            self._high_hz_ring = deque(maxlen=self._airborne_ball_tracker.lookback_frames)
            # Seconds per part inside the trackers (tracker.* / launch.* keys),
            # folded into the loop profile as loop.floor_fuel/<key>.
            self._floor_fuel_perf = {}
            self._floor_fuel_tracker.set_perf(self._floor_fuel_perf)
            self._fuel_launch_detector.perf = self._floor_fuel_perf
            try:
                self._match13_xp = match13.get_match_team_xp(
                    self.event_key or "", self.match_key, allow_network=True,
                )
            except Exception:
                self._match13_xp = {}
            print(
                f"  [floor-fuel] hybrid + launch + airborne tracker (max {self._airborne_ball_tracker.effective_hz:.0f}Hz) active on {[s.name for s in specs]}"
                + (f" (Match13 xP loaded: {len(self._match13_xp)} teams)" if self._match13_xp else "")
            )
        except Exception as e:
            self._floor_fuel_tracker = None
            self._fuel_launch_detector = None
            self._airborne_ball_tracker = None
            print(f"  [floor-fuel] disabled ({e})")

    def _step_airborne_high_hz(self, frame_num: int, frame: np.ndarray) -> None:
        """Feed one raw video frame into the adaptive high-Hz airborne ball tracker."""
        ab = getattr(self, "_airborne_ball_tracker", None)
        tr = getattr(self, "_floor_fuel_tracker", None)
        if ab is None or tr is None or frame is None:
            return
        try:
            t_s = float(frame_num) / float(self.video_fps or 30.0)
            if not ab.is_high_hz_active(t_s):
                return
            if ab.cfg.main_only_high_hz and "main" in ab.views:
                v_main = next((v for v in self.views if v.name == "main"), None)
                view_frames = {"main": v_main.extract(frame)} if v_main is not None else {}
            else:
                view_frames = {
                    v.name: v.extract(frame)
                    for v in self.views
                    if v.name in ab.views
                }
            if view_frames:
                ab.step_raw_frame(t_s, view_frames)
        except Exception:
            pass

    def _attribute_ocr_delta(self, alliance: str, delta: int, frame_num: int,
                             processed_frame_num: int, timestamp: float) -> bool:
        """Attribute an OCR-confirmed score delta using active shooters, 60 Hz ball
        counts/fire rates, solo calibration, and Match13 teleop xP ratios.

        Returns True when attributed cleanly; False to fall back to legacy path.
        """
        if delta <= 0 or not getattr(self, "_fuel_launch_video_timeline", None):
            return False
        try:
            from web.field.score_attribution import attribute_live_increment
            t_clock = float(timestamp)
            period = "teleop"
            periods = getattr(self, "match_periods", None)
            if periods:
                from web.scouting.clock import MatchClock
                clk = MatchClock(periods).at(frame_num)
                if clk is not None:
                    period = str(clk[0] or "teleop").lower()
            solo_rates = {
                rk: max(0.8, min(22.0, self._live_solo_pts[rk] / self._live_solo_s[rk]))
                for rk in self._live_solo_pts
                if self._live_solo_s.get(rk, 0.0) >= 1.5 and self._live_solo_pts[rk] >= 4.0
            }
            weights, method = attribute_live_increment(
                alliance, t_clock, delta,
                self._fuel_launch_video_timeline,
                ball_tracker=getattr(self, "_airborne_ball_tracker", None),
                solo_rates=solo_rates,
                match13_xp=getattr(self, "_match13_xp", None),
                period=period,
            )
            if not weights:
                return False
            # Update live solo calibration when a single robot is shooting
            if method == "solo" and len(weights) == 1:
                rk_only = next(iter(weights))
                self._live_solo_pts[rk_only] = self._live_solo_pts.get(rk_only, 0.0) + float(delta)
                self._live_solo_s[rk_only] = self._live_solo_s.get(rk_only, 0.0) + 0.5
            # Map robot keys (team number or slot label) to RobotTrack objects
            key_to_robot = {}
            for r in self.robot_tracks.values():
                if r.team_number:
                    key_to_robot[str(r.team_number)] = r
                ident = self.identity_registry.identities.get(r.robot_id)
                if ident and ident.active_slot is not None:
                    key_to_robot[self._slot_label(ident.active_slot)] = r
            matched = [(rk, w, key_to_robot[rk]) for rk, w in weights.items() if rk in key_to_robot]
            if not matched:
                return False
            w_sum = sum(w for _, w, _ in matched)
            if w_sum <= 0.0:
                return False
            # Largest-remainder integer allocation summing exactly to delta
            exact = [(r, delta * (w / w_sum)) for _, w, r in matched]
            alloc = [[r, int(math.floor(val)), val - math.floor(val)] for r, val in exact]
            rem = delta - sum(x[1] for x in alloc)
            alloc.sort(key=lambda x: -x[2])
            for i in range(rem):
                alloc[i % len(alloc)][1] += 1
            conf = "high" if method in ("solo", "fire_rate_direct", "fire_rate_solo_cal") else "medium"
            for r, pts, _frac in alloc:
                if pts <= 0:
                    continue
                r.scores += pts
                for _ in range(pts):
                    self.scoring_events.append(ScoringEvent(
                        frame_num=processed_frame_num, timestamp=timestamp, alliance=alliance,
                        robot_id=r.robot_id, team_number=r.team_number,
                        confidence=conf, distance_to_hub=0.0,
                    ))
                    self._mirror_event_to_replay()
            summary_str = ", ".join(
                f"{r.team_number or r.robot_id}:+{pts}" for r, pts, _ in alloc if pts > 0
            )
            print(f"  LAUNCH/60Hz attribution [{alliance}] ({method}): {summary_str}")
            return True
        except Exception:
            return False

    def _step_floor_fuel(self, frame_num: int, frame: np.ndarray,
                         tracked_robot_boxes, per_camera, track_outs,
                         prev_frame: Optional[np.ndarray] = None,
                         prev2_frame: Optional[np.ndarray] = None) -> None:
        """Feed one decoded broadcast frame into the hybrid floor-fuel tracker.

        ``prev_frame`` / ``prev2_frame`` are source frames fi-1 / fi-2 for the
        launch detector's frame difference (fi-2 replaces a fi-1 that is a copy)."""
        tr = getattr(self, "_floor_fuel_tracker", None)
        if tr is None or frame is None:
            return
        try:
            t_s = float(frame_num) / float(self.video_fps or 30.0)
            view_frames = {}
            # part timers ("[profile] floor_fuel parts"); through the class so a
            # duck-typed job (tests) is timed like a real one
            def stage(name):
                return InferenceJob._stage(self, name)

            def stage_add(name, seconds):
                InferenceJob._stage_add(self, name, seconds)
            with stage("loop.floor_fuel/views"):
                for v in self.views:
                    if v.name in tr.view_maps:
                        view_frames[v.name] = v.extract(frame)
            if not view_frames:
                return

            rboxes = {name: [] for name in view_frames}
            if "main" in rboxes:
                for _sid, box in (tracked_robot_boxes or ()):
                    if box is not None and len(box) >= 4:
                        rboxes["main"].append(box[:4])
            for vname, paired in (per_camera or {}).items():
                if vname in rboxes and vname != "main":
                    for det, _crop in (paired or ()):
                        if getattr(det, "box", None) is not None:
                            rboxes[vname].append(det.box[:4])

            # Refresh foreground person masks across ALL views every 0.5 s
            # (prevents yellow-shirted staff from leaking via main OR corner cams)
            if getattr(self, "person_model", None) is not None and (t_s - self._floor_fuel_persons_t) >= 0.45:
                with stage("loop.floor_fuel/person_det"):
                    names = list(view_frames.keys())
                    imgs = [view_frames[n] for n in names]
                    res_list = self.person_model(imgs, classes=[0], conf=0.30, verbose=False)
                    pboxes = {}
                    for n, r in zip(names, res_list or ()):
                        pboxes[n] = (
                            r.boxes.xyxy.cpu().numpy().tolist()
                            if r is not None and r.boxes is not None else []
                        )
                    self._floor_fuel_persons = pboxes
                    self._floor_fuel_persons_t = t_s

            rpos = [
                (float(t.pos[0]), float(t.pos[1]))
                for t in (track_outs or ())
                if getattr(t, "state", "") == "visible" and getattr(t, "pos", None) is not None
            ]

            t_match = period = remaining = None
            periods = getattr(self, "match_periods", None)
            if periods:
                from web.scouting.clock import MatchClock
                clk = MatchClock(periods).at(frame_num)
                if clk is not None:
                    period, t_match, remaining = clk

            # Step oriented inter-field shooting/passing detector on the same crops
            ldet = getattr(self, "_fuel_launch_detector", None)
            active_launches = []
            if ldet is not None:
                _t_ff = time.perf_counter()
                roster_al = {
                    **{str(t): "blue" for t in (getattr(self, "match_blue_teams", None) or ())},
                    **{str(t): "red" for t in (getattr(self, "match_red_teams", None) or ())},
                }
                track_by_sid = {t.slot_id: t for t in (track_outs or ()) if t.pos is not None}
                robots_by_view = {name: [] for name in view_frames}
                if "main" in robots_by_view:
                    seen_main_sids = set()
                    for sid, box in (tracked_robot_boxes or ()):
                        t_obj = track_by_sid.get(sid)
                        if box is None or len(box) < 4 or t_obj is None:
                            continue
                        seen_main_sids.add(sid)
                        st_obj = self._get_slot_track_if_exists(sid)
                        team = self._get_display_team_number(st_obj) if st_obj is not None else None
                        t_str = str(team) if team and team != "AMBIGUOUS" else None
                        al = roster_al.get(t_str) if t_str else None
                        robots_by_view["main"].append({
                            "key": str(t_str or self._slot_label(sid)),
                            "alliance": str(al or t_obj.alliance or "blue"),
                            "x": float(t_obj.pos[0]), "y": float(t_obj.pos[1]),
                            "box": box[:4],
                        })
                    # Include occluded/coasting tracks with box=None so FuelLaunchDetector projects fallback boxes
                    for sid, t_obj in track_by_sid.items():
                        if sid in seen_main_sids or getattr(t_obj, "state", "") == "empty":
                            continue
                        st_obj = self._get_slot_track_if_exists(sid)
                        team = self._get_display_team_number(st_obj) if st_obj is not None else None
                        t_str = str(team) if team and team != "AMBIGUOUS" else None
                        al = roster_al.get(t_str) if t_str else None
                        robots_by_view["main"].append({
                            "key": str(t_str or self._slot_label(sid)),
                            "alliance": str(al or t_obj.alliance or "blue"),
                            "x": float(t_obj.pos[0]), "y": float(t_obj.pos[1]),
                            "box": None,
                        })
                for vname, paired in (per_camera or {}).items():
                    if vname in robots_by_view and vname != "main":
                        for det, _crop in (paired or ()):
                            if getattr(det, "box", None) is None:
                                continue
                            t_obj = self._nearest_track_for_detection(det, track_outs)
                            if t_obj is None or t_obj.pos is None:
                                continue
                            st_obj = self._get_slot_track_if_exists(t_obj.slot_id)
                            team = self._get_display_team_number(st_obj) if st_obj is not None else None
                            t_str = str(team) if team and team != "AMBIGUOUS" else None
                            al = roster_al.get(t_str) if t_str else None
                            robots_by_view[vname].append({
                                "key": str(t_str or self._slot_label(t_obj.slot_id)),
                                "alliance": str(al or t_obj.alliance or "blue"),
                                "x": float(t_obj.pos[0]), "y": float(t_obj.pos[1]),
                                "box": det.box[:4],
                            })
                stage_add("loop.floor_fuel/robot_lists", time.perf_counter() - _t_ff)
                _t_ff = time.perf_counter()
                # Per view, fi-1 or (when fi-1 repeats fi's camera image, as in
                # progressive 30p-in-60p broadcasts) fi-2; see pick_motion_prev.
                prev_vf = None
                if prev_frame is not None:
                    from web.field.fuel_launch import pick_motion_prev
                    prev_vf = {}
                    for v in self.views:
                        if v.name not in view_frames:
                            continue
                        mp = pick_motion_prev(
                            view_frames[v.name], v.extract(prev_frame),
                            # fi-2's view is cut out only if fi-1 turns out a copy
                            (lambda v=v: v.extract(prev2_frame)) if prev2_frame is not None else None,
                        )
                        if mp is not None:
                            prev_vf[v.name] = mp
                    prev_vf = prev_vf or None
                stage_add("loop.floor_fuel/motion_prev", time.perf_counter() - _t_ff)
                with stage("loop.floor_fuel/launch"):
                    launch_states = ldet.update(
                        t_s, view_frames, robots_by_view,
                        person_boxes=self._floor_fuel_persons,
                        all_robot_boxes=rboxes,
                        prev_view_frames=prev_vf,
                        prev_dt_s=1.0 / float(self.video_fps or 30.0),
                    )
                self._fuel_launch_timeline.append(
                    (float(t_match) if t_match is not None else t_s, launch_states)
                )
                self._fuel_launch_video_timeline.append((float(t_s), launch_states))
                self._fuel_score_timeline.append(
                    (float(t_s), dict(self.alliance_scores), period, remaining)
                )
                active_launches = ldet.active_radar_actions()

                # Adaptive high-Hz airborne ball tracking (capped to video FPS): wake up & replay lookback ring on burst start
                ab = getattr(self, "_airborne_ball_tracker", None)
                _t_ff = time.perf_counter()
                if ab is not None:
                    now_active = ab.update_launch_state(
                        t_s, launch_states, robots_by_view,
                        person_boxes=self._floor_fuel_persons,
                        all_robot_boxes=rboxes,
                    )
                    if now_active and not self._high_hz_was_active and self._high_hz_ring:
                        vid_fps = float(self.video_fps or 30.0)
                        for b_fn, b_frame in list(self._high_hz_ring):
                            b_vf = {v.name: v.extract(b_frame) for v in self.views if v.name in ab.views}
                            if b_vf:
                                ab.step_raw_frame(float(b_fn) / vid_fps, b_vf)
                        self._high_hz_ring.clear()
                    if now_active:
                        ab.step_raw_frame(
                            t_s, view_frames,
                            robots_by_view=robots_by_view,
                            person_boxes=self._floor_fuel_persons,
                            all_robot_boxes=rboxes,
                        )
                    self._high_hz_was_active = now_active
                stage_add("loop.floor_fuel/airborne", time.perf_counter() - _t_ff)

            with stage("loop.floor_fuel/tracker"):
                snap = tr.update(
                    frame_num=frame_num, t_s=t_s, view_frames=view_frames,
                    robot_boxes=rboxes, person_boxes=self._floor_fuel_persons,
                    robot_positions_m=rpos, t_match=t_match, period=period,
                    remaining=remaining,
                )
            if snap is not None:
                snap["launches"] = active_launches
                self._floor_fuel_frames.append(snap)
        except Exception as e:
            # This step is sync: the analysis loop turns these into a
            # degradation warning whose count is the frames that failed.
            # Text only, never the exception: its traceback would pin the
            # frame's tensors, the worst thing to hold during a CUDA OOM.
            pending = getattr(self, "_floor_fuel_err_pending", None) or []
            pending.append((frame_num, f"{type(e).__name__}: {e}"))
            self._floor_fuel_err_pending = pending
            if not getattr(self, "_floor_fuel_err_logged", False):
                self._floor_fuel_err_logged = True
                print(f"  [floor-fuel] step error (further errors suppressed): {e}")

    async def _flush_floor_fuel_warnings(self) -> None:
        """Raise _step_floor_fuel's pending errors as the floor_fuel
        degradation warning: the first failure names the frame, each later
        one bumps the warning's count."""
        pending = getattr(self, "_floor_fuel_err_pending", None)
        if not pending:
            return
        self._floor_fuel_err_pending = None
        for frame_num, why in pending:
            msg = (f"floor-fuel step failed at frame {frame_num} ({_clip_reason(why)}); "
                   f"failed frames are missing from the floor-fuel results")
            if _is_gpu_oom(why):
                msg += ("; the GPU ran out of memory: close GPU-heavy apps "
                        "(browser, games) and re-run this match")
            await self._warn_degraded("floor_fuel", msg)

    def _final_fuel_labels(self, replay_frames):
        """FinalLabels over the finalized replay rows (fuel_final_labels knob),
        or None: off, no rows, or a failure (live keys are kept)."""
        if not replay_frames or not bool(getattr(self.config, "fuel_final_labels", True)):
            return None
        try:
            from web.field.final_label_remap import FinalLabels
            from web import hud_labels
            roster = hud_labels.roster_alliance_map(
                getattr(self, "match_blue_teams", None) or (),
                getattr(self, "match_red_teams", None) or ())
            return FinalLabels(replay_frames, float(self.video_fps or 30.0), roster)
        except Exception as e:
            print(f"  [floor-fuel] final labels skipped: {e}")
            return None

    def _apply_output_center_push(self, rec, summary: dict) -> None:
        """output_center_push_m: push the finalized replay positions (rec.frames
        in place, summary autonomous_paths as a copy) from the near bumper edge
        to the robot centre, away from the main camera active at each frame
        (camera_segments-aware; frames in a main gap stay raw). Records what
        was applied in summary[output_push.SUMMARY_KEY]."""
        target = float(getattr(self.config, "output_center_push_m", 0.0) or 0.0)
        if target <= 0.0:
            return
        from web.field import output_push

        def _cam_xy(fn):
            cal = self._main_calib_at(fn)
            cc = getattr(cal, "camera_center", None) if cal is not None else None
            return None if cc is None else (float(cc[0]), float(cc[1]))

        record, paths = output_push.apply_output_push(
            rec.frames, summary.get("autonomous_paths"), _cam_xy, target,
            float(getattr(self.config, "ground_center_offset_m", 0.0) or 0.0))
        if record is None:
            print(f"[output-push] nothing applied (target {target:.2f} m: "
                  "no posed main calibration, or ground_center_offset_m >= target)")
            return
        summary["autonomous_paths"] = paths
        summary[output_push.SUMMARY_KEY] = record
        print(f"[output-push] pushed {record['n_positions']} positions "
              f"{record['m']:.3f} m away from the main camera "
              f"({len(record['segments'])} calibration segment(s))")

    def _save_robot_height_sidecar(self, out_dir: Path, status: str, frames) -> None:
        """robot_height_sidecar knob: write data/robot_height/{event}/{match}.json
        from this replay's draw log (the tracker's tight whole-robot boxes) for
        the archetype metric's image height. Runs after meta.json + draw.jsonl.gz
        are closed. Skipped (one log line) without a complete status, event /
        match keys, calibration version or tight boxes; never raises."""
        try:
            if not bool(getattr(self.config, "robot_height_sidecar", True)):
                return
            if status != "complete" or not self.event_key or not self.match_key:
                return
            from web.scouting import robot_height
            p, msg = robot_height.write_from_draw(
                self.event_key, self.match_key, out_dir, frames,
                getattr(self, "_calib_version_id", None), replay_id=self.job_id)
            print(f"[robot-height] {'saved ' + str(p) + ': ' if p else 'skipped: '}{msg}")
        except Exception as e:
            print(f"[robot-height] sidecar failed (job unaffected): {e}")

    def _save_floor_fuel(self, out_dir: Path, summary: dict, replay_frames=None) -> None:
        tr = getattr(self, "_floor_fuel_tracker", None)
        frames = getattr(self, "_floor_fuel_frames", None)
        if tr is None or not frames:
            return
        try:
            from web.field.floor_fuel import save_floor_fuel
            from web.field.fuel_launch import extract_volleys
            from web.field.score_attribution import attribute_match_points, enrich_volleys_with_balls
            season = getattr(self.field_model, "season", "") or "2026-rebuilt-welded"
            doc = tr.build_document(
                frames, season=season,
                meta={"replay_id": self.job_id, "event_key": self.event_key,
                      "match_key": self.match_key},
            )
            final_labels = self._final_fuel_labels(replay_frames)
            ab = getattr(self, "_airborne_ball_tracker", None)
            ball_summary = None
            ball_events = ()
            air_samples = ()
            if ab is not None:
                ab.flush()
                ball_summary = ab.summary(relabel=final_labels.resolve if final_labels else None)
                ball_events = ab.events
                air_samples = ab.air_samples
                doc["ball_tracking"] = ball_summary

            # Two-pass actual-score point attribution (solo -> 60Hz fire rate -> solo cal -> Match13 xP)
            attribution = None
            v_tl = getattr(self, "_fuel_launch_video_timeline", ())
            s_tl = getattr(self, "_fuel_score_timeline", ())
            m_tl = getattr(self, "_fuel_launch_timeline", ())
            if final_labels is not None and v_tl and len(m_tl) == len(v_tl):
                from web.field.final_label_remap import remap_launch_timeline
                vts = [float(t) for t, _ in v_tl]
                v_tl, n_moved = remap_launch_timeline(v_tl, vts, final_labels)
                m_tl, _ = remap_launch_timeline(m_tl, vts, final_labels)
                doc["launch_final_labels"] = {"states_relabelled": n_moved}
            if v_tl and s_tl:
                attribution = attribute_match_points(
                    v_tl, s_tl,
                    ball_events=ball_events,
                    air_samples=air_samples,
                    match13_xp=getattr(self, "_match13_xp", None),
                    alliances={
                        "blue": list(getattr(self, "match_blue_teams", None) or ()),
                        "red": list(getattr(self, "match_red_teams", None) or ()),
                    },
                )
                doc["point_attribution"] = attribution

            volleys = extract_volleys(m_tl)
            if ball_events or attribution:
                # Match-time volleys enriched with ball counts & attributed points
                t_off = 0.0
                if v_tl and m_tl:
                    t_off = float(v_tl[0][0]) - float(m_tl[0][0])
                shifted_events = [
                    {**ev.to_dict(), "t_launch": ev.t_launch - t_off, "t_end": ev.t_end - t_off}
                    for ev in ball_events
                ]
                shifted_attr = None
                if attribution:
                    shifted_attr = {
                        **attribution,
                        "events": [
                            {**ae, "t": float(ae["t"]) - t_off}
                            for ae in attribution.get("events", ())
                        ],
                    }
                volleys = enrich_volleys_with_balls(volleys, shifted_events, shifted_attr)
            doc["volleys"] = volleys

            p = save_floor_fuel(Path(out_dir) / "floor_fuel.json.gz", doc)
            summary["floor_fuel_snapshots"] = len(frames)
            summary["fuel_volleys"] = len(volleys)
            if ball_summary is not None:
                summary["airborne_high_hz_steps"] = ball_summary["high_hz_steps"]
                summary["airborne_hub_balls"] = ball_summary["hub_balls_by_alliance"]
            if attribution is not None:
                summary["point_attribution"] = attribution["alliance_totals"]
            print(
                f"[floor-fuel] saved {len(frames)} snapshots + {len(volleys)} volleys"
                + (f" + {ball_summary['total_events']} 60Hz balls ({ball_summary['high_hz_steps']} steps)" if ball_summary else "")
                + f" -> {p} ({p.stat().st_size / 1024:.1f} KB)"
            )
        except Exception as e:
            print(f"[floor-fuel] save failed: {e}")

    def detect_hub_alliance(self, frame: np.ndarray) -> None:
        """Detect hub alliance colors from the surrounding field area.
        Looks at the ramp/floor color around each hub to determine alliance."""
        if len(self.hubs) < 2:
            return
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        for hub in self.hubs:
            # Sample area around hub (slightly expanded)
            x1 = max(0, int(hub.x1) - 30)
            y1 = max(0, int(hub.y1) - 30)
            x2 = min(frame.shape[1], int(hub.x2) + 30)
            y2 = min(frame.shape[0], int(hub.y2) + 30)
            
            region = hsv[y1:y2, x1:x2]
            if region.size == 0:
                continue
            
            red_mask1 = cv2.inRange(region, np.array([0, 60, 60]), np.array([10, 255, 255]))
            red_mask2 = cv2.inRange(region, np.array([160, 60, 60]), np.array([180, 255, 255]))
            red_pixels = cv2.countNonZero(red_mask1 | red_mask2)
            
            blue_mask = cv2.inRange(region, np.array([100, 60, 60]), np.array([130, 255, 255]))
            blue_pixels = cv2.countNonZero(blue_mask)
            
            if red_pixels > blue_pixels * 1.5:
                hub.alliance = "red"
            elif blue_pixels > red_pixels * 1.5:
                hub.alliance = "blue"
            # Otherwise keep existing assignment

    def update_ball_trajectories(self, detections: sv.Detections, frame_num: int) -> None:
        """Track ball positions across frames using nearest-neighbor linking.
        
        Each detected ball is matched to the closest existing trajectory.
        Unmatched detections start new trajectories.
        Trajectories that haven't been seen for BALL_MAX_MISSING frames are marked dead.
        """
        # Fuel detections intentionally come from the existing 3-class model.
        ball_mask = detections.class_id == 0
        if not np.any(ball_mask):
            # No balls detected — increment missing counter on all active trajectories
            for traj in self.ball_trajectories:
                if traj.alive:
                    traj.frames_missing += 1
                    if traj.frames_missing > self.BALL_MAX_MISSING:
                        traj.alive = False
            return
        
        ball_boxes = detections.xyxy[ball_mask]
        ball_centers = []
        for box in ball_boxes:
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            ball_centers.append((float(cx), float(cy), box))
        
        # Match each detection to the closest active trajectory
        matched_trajs = set()
        matched_dets = set()
        
        # Build cost matrix: distance from each detection to each active trajectory's last position
        active_trajs = [(i, t) for i, t in enumerate(self.ball_trajectories) if t.alive]
        
        if active_trajs:
            for det_idx, (cx, cy, box) in enumerate(ball_centers):
                best_dist = self.BALL_LINK_DISTANCE
                best_traj_idx = -1
                
                for traj_list_idx, (global_idx, traj) in enumerate(active_trajs):
                    if global_idx in matched_trajs:
                        continue
                    last_pos = traj.positions[-1]
                    dist = np.sqrt((cx - last_pos[1])**2 + (cy - last_pos[2])**2)
                    if dist < best_dist:
                        best_dist = dist
                        best_traj_idx = global_idx
                
                if best_traj_idx >= 0:
                    # Extend existing trajectory
                    self.ball_trajectories[best_traj_idx].positions.append((frame_num, cx, cy))
                    self.ball_trajectories[best_traj_idx].frames_missing = 0
                    matched_trajs.add(best_traj_idx)
                    matched_dets.add(det_idx)
        
        # Unmatched detections → new trajectories
        for det_idx, (cx, cy, box) in enumerate(ball_centers):
            if det_idx not in matched_dets:
                new_traj = BallTrajectory(
                    ball_id=self.next_ball_id,
                    positions=[(frame_num, cx, cy)]
                )
                self.ball_trajectories.append(new_traj)
                self.next_ball_id += 1
        
        # Mark dead trajectories — but only those that existed before this frame
        # (don't penalize freshly created trajectories)
        matched_ball_ids = {self.ball_trajectories[i].ball_id for i in matched_trajs} if matched_trajs else set()
        for traj in self.ball_trajectories:
            if traj.alive and len(traj.positions) > 1 and traj.ball_id not in matched_ball_ids:
                # Only increment missing if this trajectory existed before this frame
                # (trajectories with exactly 1 position were just created)
                traj.frames_missing += 1
                if traj.frames_missing > self.BALL_MAX_MISSING:
                    traj.alive = False
        
        # Check if any trajectories entered a hub
        # Requirements to score:
        #   1. At least 2 positions (must be tracked across frames, not a single detection)
        #   2. Must have moved at least MIN_SCORING_DISPLACEMENT px from first to last position
        #      (eliminates stationary ground balls near hubs)
        #   3. Must have minimum trajectory speed and move toward the center from alliance side
        #   3. Per-hub cooldown: no two scores at nearly the same location within SCORE_LOCATION_COOLDOWN frames
        MIN_SCORING_DISPLACEMENT = 8.0  # px — stationary balls move < 3-4px from jitter
        MIN_SPEED = 3.0  # px/frame — slow drifts are not shots
        SCORE_LOCATION_COOLDOWN = 10  # frames before same spot can score again
        SCORE_LOCATION_RADIUS = 25.0  # px — how close is "same location"
        MAX_SCORES_PER_FRAME_PER_ALLIANCE = 2  # cap runaway scoring
        
        # Track scores this frame to enforce per-frame cap
        scores_this_frame = {"blue": 0, "red": 0}
        
        # Initialize spatial cooldown tracking if not present
        if not hasattr(self, '_score_location_cooldown'):
            self._score_location_cooldown = []  # list of (frame, x, y, alliance)
        
        # Determine field midpoint from detected hubs when available.
        if len(self.hubs) >= 2:
            field_midpoint_x = (min(h.x for h in self.hubs) + max(h.x for h in self.hubs)) / 2.0
        else:
            field_midpoint_x = self.video_width / 2.0
        
        for traj in self.ball_trajectories:
            if traj.scored or len(traj.positions) < 2:
                continue
            
            # Check displacement: ball must have actually moved
            first_frame, first_x, first_y = traj.positions[0]
            last_frame, last_x, last_y = traj.positions[-1]
            frame_span = max(1, last_frame - first_frame)
            dx = last_x - first_x
            dy = last_y - first_y
            speed = np.sqrt(dx**2 + dy**2) / frame_span
            displacement = np.sqrt((last_x - first_x)**2 + (last_y - first_y)**2)
            if displacement < MIN_SCORING_DISPLACEMENT:
                continue
            if speed < MIN_SPEED:
                continue
            
            for hub in self.hubs:
                if hub.x2 == 0:
                    continue
                
                # Directional gate: shot must come from alliance side toward center hub opening.
                # Left-side hub expects +dx (left -> right), right-side hub expects -dx.
                if hub.x < field_midpoint_x:
                    if dx <= 0:
                        continue
                else:
                    if dx >= 0:
                        continue
                    
                # Per-frame cap
                if scores_this_frame.get(hub.alliance, 0) >= MAX_SCORES_PER_FRAME_PER_ALLIANCE:
                    continue
                
                # Check if ball center is within hub bbox (with margin)
                margin = 15.0
                if (last_x > hub.x1 - margin and last_x < hub.x2 + margin and
                    last_y > hub.y1 - margin and last_y < hub.y2 + margin):
                    
                    # Spatial cooldown: skip if a recent score happened at nearly the same spot
                    too_close = False
                    for (sc_frame, sc_x, sc_y, sc_alliance) in self._score_location_cooldown:
                        if sc_alliance == hub.alliance and (last_frame - sc_frame) < SCORE_LOCATION_COOLDOWN:
                            loc_dist = np.sqrt((last_x - sc_x)**2 + (last_y - sc_y)**2)
                            if loc_dist < SCORE_LOCATION_RADIUS:
                                too_close = True
                                break
                    if too_close:
                        traj.scored = True  # Mark scored to prevent re-checking
                        traj.alive = False
                        break
                    # Ball entered hub — trace trajectory back to find shooter
                    traj.scored = True
                    traj.scored_alliance = hub.alliance
                    traj.alive = False
                    
                    # Find the robot closest to the ball's ORIGIN (earliest position)
                    shooter = self._find_shooter_from_trajectory(traj, hub.alliance)
                    traj.shooter_robot_id = shooter
                    
                    self._ball_score_cooldown[hub.alliance] = last_frame
                    
                    # Record spatial cooldown for this scoring location
                    self._score_location_cooldown.append((last_frame, last_x, last_y, hub.alliance))
                    # Prune old entries
                    self._score_location_cooldown = [
                        e for e in self._score_location_cooldown 
                        if (last_frame - e[0]) < SCORE_LOCATION_COOLDOWN * 2
                    ]
                    scores_this_frame[hub.alliance] = scores_this_frame.get(hub.alliance, 0) + 1
                    shooter_name = None
                    if shooter is not None and shooter in self.robot_tracks:
                        shooter_name = self.robot_tracks[shooter].team_number or shooter
                    print(
                        f"  TRAJECTORY SCORE CANDIDATE: Ball {traj.ball_id} -> {hub.alliance} "
                        f"(shooter={shooter_name if shooter_name is not None else 'unknown'}, "
                        f"traj={len(traj.positions)} frames, speed={speed:.2f}px/frame, dx={dx:.1f})"
                    )
                    
                    self.scored_balls.append(traj)
                    break
        
        # Cleanup: remove very old dead trajectories (keep last 100)
        if len(self.ball_trajectories) > 200:
            self.ball_trajectories = [t for t in self.ball_trajectories if t.alive] + \
                                     [t for t in self.ball_trajectories if not t.alive][-100:]
    
    def _find_shooter_from_trajectory(self, traj: BallTrajectory, hub_alliance: str) -> Optional[int]:
        """Trace a ball's trajectory backward to find which robot shot it.
        
        Strategy:
        1. Look at the ball's earliest positions (origin)
        2. Find the robot closest to that origin point AT THAT TIME
        3. Prefer robots of the same alliance as the hub
        """
        if len(traj.positions) < 1:
            return None
        
        # Use the earliest 1-2 positions as the "origin zone"
        origin_positions = traj.positions[:min(2, len(traj.positions))]
        origin_x = np.mean([p[1] for p in origin_positions])
        origin_y = np.mean([p[2] for p in origin_positions])
        origin_frame = origin_positions[0][0]
        
        # Find robots and their positions near the origin time
        best_robot = None
        best_dist = float('inf')
        
        for robot in self.robot_tracks.values():
            # Find robot's position closest to the ball's origin frame
            robot_pos = robot.last_position
            
            if robot.positions_history:
                # positions_history stores (frame_num, x, y) — find closest frame
                closest_pos = None
                closest_frame_diff = float('inf')
                for pos in robot.positions_history:
                    frame_diff = abs(pos[0] - origin_frame)
                    if frame_diff < closest_frame_diff:
                        closest_frame_diff = frame_diff
                        closest_pos = (pos[1], pos[2])
                if closest_pos:
                    robot_pos = closest_pos
            
            dist = np.sqrt((robot_pos[0] - origin_x)**2 + (robot_pos[1] - origin_y)**2)
            
            # Prefer same-alliance robots (give them a distance bonus)
            effective_dist = dist
            if robot.alliance == hub_alliance:
                effective_dist *= 0.6  # Same alliance gets ~1.7x preference
            
            if effective_dist < best_dist:
                best_dist = effective_dist
                best_robot = robot.robot_id
        
        return best_robot

    def ball_overlaps_hub(self, ball_box: np.ndarray, hub: DetectedHub, margin: float = 10.0) -> bool:
        """Check if a ball bounding box overlaps with a hub bounding box (with margin)."""
        # Expand hub box by margin to catch balls entering the zone
        hx1 = hub.x1 - margin
        hy1 = hub.y1 - margin
        hx2 = hub.x2 + margin
        hy2 = hub.y2 + margin
        bx1, by1, bx2, by2 = ball_box[0], ball_box[1], ball_box[2], ball_box[3]
        return bx1 < hx2 and bx2 > hx1 and by1 < hy2 and by2 > hy1

    def detect_ball_in_hub_scores(self, detections: sv.Detections, frame_num: int) -> List[Tuple[str, float, float]]:
        """Detect balls overlapping with hub bounding boxes. 
        Returns list of (alliance, ball_cx, ball_cy) for new scoring events.
        Uses a cooldown to avoid counting the same ball multiple times."""
        
        ball_mask = detections.class_id == 0
        if not np.any(ball_mask):
            return []
        
        ball_boxes = detections.xyxy[ball_mask]
        scores = []
        
        for ball_box in ball_boxes:
            ball_cx = (ball_box[0] + ball_box[2]) / 2
            ball_cy = (ball_box[1] + ball_box[3]) / 2
            
            for hub in self.hubs:
                if hub.x2 == 0:  # Hub bbox not yet established
                    continue
                if self.ball_overlaps_hub(ball_box, hub, margin=15.0):
                    # Cooldown: don't count same alliance more than once every 10 processed frames
                    last_frame = self._ball_score_cooldown.get(hub.alliance, -999)
                    if frame_num - last_frame >= 10:
                        scores.append((hub.alliance, float(ball_cx), float(ball_cy)))
                        self._ball_score_cooldown[hub.alliance] = frame_num
        
        return scores
    
    def _alliance_full(self, alliance: str, exclude_robot_id: int) -> bool:
        """True if `alliance` already holds the max robots (excluding the given one).

        Used to keep alliance (re)assignment from ever exceeding 3 robots per
        alliance — the physical limit on an FRC field.
        """
        count = sum(1 for r in self.robot_tracks.values()
                    if r.alliance == alliance and r.robot_id != exclude_robot_id)
        return count >= MAX_ROBOTS_PER_ALLIANCE

    def get_canonical_robot_id(self, bytetrack_id: int, position: Tuple[float, float],
                               alliance: str, det_embed: Optional[np.ndarray],
                               claimed: set) -> Optional[int]:
        """Get or create the canonical robot ID for a ByteTrack ID.

        Enforces one canonical track per physical robot PER FRAME: a canonical
        already in `claimed` cannot be (re)used this frame. Cached ByteTrack
        mappings are re-validated by appearance so a ByteTrack ID-swap doesn't
        silently feed a different robot into the same track. Returns None when no
        canonical can be issued (caps full and all tracks claimed) — caller skips
        the detection.
        """
        cached = self.bytetrack_to_canonical.get(bytetrack_id)
        if cached is not None and cached in self.robot_tracks:
            track = self.robot_tracks[cached]
            appearance_ok = (
                det_embed is None or track.appearance_embedding is None
                or cosine_similarity(det_embed, track.appearance_embedding)
                >= self._emb_thr().app_floor
            )
            if appearance_ok and cached not in claimed:
                claimed.add(cached)
                track.last_seen_frame = self._current_frame
                return cached
            # Stale (appearance diverged) or contested (already claimed): drop the
            # mapping and re-resolve from scratch below.
            del self.bytetrack_to_canonical[bytetrack_id]

        tracks = [
            reid.TrackView(robot_id=r.robot_id, alliance=r.alliance,
                           position=r.last_position, embedding=r.appearance_embedding)
            for r in self.robot_tracks.values()
        ]
        action, rid = reid.choose_canonical_match(
            det_pos=position, det_embed=det_embed, det_alliance=alliance,
            tracks=tracks, app_floor=self._emb_thr().app_floor, pos_gate=POS_GATE_PX,
            w_pos=W_POS, w_app=W_APP,
            cap_per_alliance=MAX_ROBOTS_PER_ALLIANCE, cap_total=MAX_ROBOTS_TOTAL,
            claimed=claimed,
        )
        # Derive appearance similarities locally (choose_canonical_match does not
        # expose them). Top/second-best are over tracks with an embedding; the
        # "winning" similarity for the match record is the similarity vs the
        # chosen canonical when available, else the global top.
        candidate_sims: Dict[int, float] = {}
        if det_embed is not None:
            for t in tracks:
                if t.embedding is not None:
                    candidate_sims[t.robot_id] = float(cosine_similarity(det_embed, t.embedding))
        sorted_sims = sorted(candidate_sims.values(), reverse=True)
        global_top = sorted_sims[0] if sorted_sims else 0.0
        second_similarity = sorted_sims[1] if len(sorted_sims) >= 2 else None

        if action == "drop":
            # Caps full AND every track already claimed this frame. No candidate
            # remains to record as "would_have_matched"; leave it None.
            # TODO: if reid.choose_canonical_match gains new drop reasons,
            # widen its return tuple and thread the reason out instead of hardcoding.
            self.diagnostic.record_reid_drop(
                frame=self._current_frame, track_id=bytetrack_id,
                reason="caps_full_all_claimed",
                would_have_matched=None,
                similarity=None,
            )
            return None
        if action in ("merge", "assign"):
            self.bytetrack_to_canonical[bytetrack_id] = rid
            claimed.add(rid)
            top_similarity = candidate_sims.get(rid, global_top)
            track = self.robot_tracks.get(rid)
            if track is not None:
                track.last_embedding_frame = self._current_frame
                track.last_seen_frame = self._current_frame
                track.last_reid_similarity = float(top_similarity)
                track.last_reid_gap = (
                    float(top_similarity - second_similarity)
                    if second_similarity is not None else None
                )
            self.diagnostic.record_reid_match(
                frame=self._current_frame, track_id=bytetrack_id,
                canonical_id=rid,
                similarity=float(top_similarity),
                second_best=float(second_similarity) if second_similarity is not None else None,
            )
            return rid
        # action == "create"
        canonical_id = self.next_canonical_id
        self.next_canonical_id += 1
        # last_embedding_frame is set ONLY when an embedding actually exists;
        # otherwise leave it at the default None so age_frames reports
        # "never embedded" rather than "embedded at frame 0".
        new_track = RobotTrack(
            robot_id=canonical_id, alliance=alliance, team_number=None,
            last_position=position, positions_history=deque(maxlen=self._scale_frames(30)),
            appearance_embedding=det_embed,
            last_seen_frame=self._current_frame,
        )
        if det_embed is not None:
            new_track.last_embedding_frame = self._current_frame
        self.robot_tracks[canonical_id] = new_track
        self.bytetrack_to_canonical[bytetrack_id] = canonical_id
        claimed.add(canonical_id)
        return canonical_id

    @staticmethod
    def _slot_alliance(slot_id: int) -> str:
        """Slots 0-2 are blue, 3-5 are red (matches FieldTracker)."""
        return "blue" if slot_id < 3 else "red"

    @staticmethod
    def _slot_label(slot_id: int) -> str:
        """Human label for a slot: B1..B3 / R1..R3."""
        return f"{'B' if slot_id < 3 else 'R'}{slot_id % 3 + 1}"

    def _update_portals(self, track_outs, dt) -> None:
        """Maintain occlusion exit portals across frames (occlusion_portal knob).

        - On a slot transitioning INTO hub-occluded coasting, project its
          constant-velocity ray through each hub prism and stash the first
          exit point as (x, y, 0.8) — the seed re-acquisition portal.
        - While it stays occ-coasting, grow the radius by 0.5*dt per frame
          (coast uncertainty) up to 2.5 m.
        - Clear the entry once the slot is re-acquired (visible) or gone.
        - Log-only teleport suspicion: a slot whose position jumped > 2.0 m
          this frame along a path crossing a hub, while NOT occ-coasting.
        """
        states = {t.slot_id: t for t in track_outs}
        # Teleport-suspect logging (log-only, never rejects an association).
        for sid, t in states.items():
            prev = self._portal_prev_pos.get(sid)
            new = (float(t.pos[0]), float(t.pos[1]))
            occ_coasting = (t.state == "coasting"
                            and self._occ.get(sid, {}).get("cause") == "hub")
            if (prev is not None and not occ_coasting
                    and float(np.hypot(new[0] - prev[0], new[1] - prev[1])) > 2.0
                    and any(path_crosses_footprint(prev, new, p.footprint)
                            for p in self.hub_prisms)):
                print(f"  [portal] teleport-suspect slot {sid}: "
                      f"{prev}->{new} crosses hub")
            self._portal_prev_pos[sid] = new

        for sid, t in states.items():
            hub_coasting = (t.state == "coasting"
                            and self._occ.get(sid, {}).get("cause") == "hub")
            if not hub_coasting:
                # Re-acquired or no longer hub-occluded: drop any portal.
                self._portal_state.pop(sid, None)
                continue
            if sid in self._portal_state:
                # Established portal: grow radius with coast uncertainty.
                px, py, pr = self._portal_state[sid]
                self._portal_state[sid] = (px, py, min(2.5, pr + 0.5 * dt))
                continue
            # New transition into hub-occluded coasting: predict the exit.
            for prism in self.hub_prisms:
                hit = predict_exit(t.pos, t.vel, prism.footprint)
                if hit is not None:
                    (ex, ey), _eta = hit
                    self._portal_state[sid] = (ex, ey, 0.8)
                    break

        # Drop portals for slots no longer present at all.
        for sid in [s for s in self._portal_state if s not in states]:
            self._portal_state.pop(sid, None)
            self._portal_prev_pos.pop(sid, None)

    def _identity_for_slot(self, slot_id: int) -> Optional[RobotIdentity]:
        """Find the active identity currently bound to a slot."""
        if not hasattr(self, "identity_registry") or self.identity_registry is None:
            self.identity_registry = self._build_identity_registry()
            self.robot_identities = self.identity_registry.identities
            self._last_bindings = {}
        for ident in self.identity_registry.identities.values():
            if ident.active_slot == slot_id:
                return ident
        return None

    def _get_or_create_identity_track(self, identity_id: int, alliance: str) -> "RobotTrack":
        """Lazily create or retrieve the RobotTrack for a durable identity."""
        track = self.robot_tracks.get(identity_id)
        if track is None:
            track = RobotTrack(
                robot_id=identity_id,
                alliance=alliance,
                team_number=None,
                last_position=(0.0, 0.0),
                positions_history=deque(maxlen=self._scale_frames(30)),
                consecutive_tracker=ConsecutiveValueTracker(n_consecutive=3),
            )
            self.robot_tracks[identity_id] = track
        elif not hasattr(track, "consecutive_tracker") or track.consecutive_tracker is None:
            try:
                track.consecutive_tracker = ConsecutiveValueTracker(n_consecutive=3)
            except AttributeError:
                pass
        return track

    def _get_slot_track_if_exists(self, slot_id: int) -> Optional[RobotTrack]:
        """Retrieve the RobotTrack for a slot if it already exists, without creating it lazily."""
        ident = self._identity_for_slot(slot_id)
        if ident is not None:
            return self.robot_tracks.get(ident.identity_id)
        return self.robot_tracks.get(slot_id)

    def _get_or_create_slot_track(self, slot_id: int) -> "RobotTrack":
        """Redirect slot lookup to the active identity's track.
        If no identity is currently bound to this slot, fall back to creating one."""
        ident = self._identity_for_slot(slot_id)
        if ident is not None:
            return self._get_or_create_identity_track(ident.identity_id, ident.alliance)
        
        alliance = self._slot_alliance(slot_id)
        ident = self.identity_registry.identities.get(slot_id)
        if ident is None:
            ident = RobotIdentity(
                identity_id=slot_id,
                alliance=alliance,
                active_slot=slot_id,
                confidence=0.5
            )
            self.identity_registry.identities[slot_id] = ident
            if slot_id >= self.identity_registry._next_id:
                self.identity_registry._next_id = slot_id + 1
        return self._get_or_create_identity_track(ident.identity_id, alliance)

    def _emb_thr(self):
        """The job's appearance thresholds (web.embedder.EmbedThresholds for
        its embedder backend); DINOv3's for partially-built jobs."""
        return getattr(self, "embed_thresholds", None) or DINOV3_THRESHOLDS

    def _embed_model_tag(self) -> str:
        """embed_model tag of this job's vectors (gallery / crop rows), known
        before the weights load. Cached; DINOv3's ACTIVE_MODEL on failure."""
        tag = getattr(self, "_embed_model_tag_cache", None)
        if tag is None:
            try:
                tag = embedder_model_name(getattr(self, "embed_backend", "dinov3"))
            except Exception:
                tag = EMBED_ACTIVE_MODEL
            self._embed_model_tag_cache = tag
        return tag

    def _gallery_vote_thresholds(self) -> tuple:
        """(confirm_sim, confirm_gap, supplement_sim) for this job's embedder.
        DINOv3 keeps the env-overridable GALLERY_* module values."""
        if getattr(self, "embed_backend", "dinov3") != "s4":
            return GALLERY_CONFIRM_SIM, GALLERY_CONFIRM_GAP, GALLERY_SUPPLEMENT_SIM
        thr = self._emb_thr()
        return thr.gallery_confirm_sim, thr.gallery_confirm_gap, thr.gallery_supplement_sim

    def _gallery_dedup_sim(self) -> float:
        if getattr(self, "embed_backend", "dinov3") != "s4":
            return GALLERY_DEDUP_SIM
        return self._emb_thr().gallery_dedup_sim

    def _release_embedder(self) -> None:
        """Drop the job's appearance embedder weights (end of job)."""
        emb = getattr(self, "robot_embedder", None)
        self.robot_embedder = None
        if emb is not None and hasattr(emb, "release"):
            try:
                emb.release()
            except Exception:
                pass

    # Per-job GPU module refs dropped at job end (YOLO detectors built in
    # __init__; ultralytics moves them to the GPU on first predict).
    _GPU_MODEL_ATTRS = ("model", "bumper_model", "corner_model", "person_model")

    def _release_sam_phase(self) -> None:
        """Let the next queued job start SAM propagation (idempotent). Safe on a
        job that never reached tracking (or was built without __init__)."""
        if getattr(self, "_holds_sam_phase", False):
            self._holds_sam_phase = False
            # Hand the next job this job's cached SAM blocks before it probes free VRAM.
            _left = ""
            try:
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
                if torch.cuda.is_available():
                    _left = (f" (this job still holds {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                             f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free)")
            except Exception:
                pass
            _sam_phase_lock.release()
            print(f"  [{getattr(self, 'tracker_tag', 'SAM')}] SAM phase lock released{_left}")

    def _release_gpu(self) -> None:
        """End of job (``_run_job_serialized``'s finally, after process_video
        returned on success / error / stop): drop this job's GPU models, then
        ``gc.collect()`` + ``torch.cuda.empty_cache()`` and log one
        ``[gpu] job <id> end:`` VRAM line so a future ratchet shows in pod
        logs. Every InferenceJob loads its own YOLO detectors and the server
        keeps JOB_RETENTION finished jobs, so without this each retained job
        pinned ~145 MB of YOLO weights.

        Nothing uses these after process_video returns: finalize (window
        labels, replay save, HUD render enqueue) runs inside process_video;
        the HUD render is a subprocess keyed by replay id; the analysis
        prefetcher builds private YOLO instances local to its worker;
        pause/resume/stop refuse finished jobs; /api/job/{id}/retry builds a
        fresh InferenceJob; /api/status reads ``bumper_class_names``.
        Idempotent; never raises."""
        try:
            self._release_embedder()
        except Exception:
            pass
        for attr in self._GPU_MODEL_ATTRS:
            try:
                setattr(self, attr, None)
            except Exception:
                pass
        try:
            # sam3_parallel_views extras (process_video's finally already
            # clears them; belt and braces for paths that skip it).
            self._sam3_extra_trackers = []
        except Exception:
            pass
        torch_mod = sys.modules.get("torch")  # never import torch just for this
        try:
            import gc
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                alloc = torch_mod.cuda.memory_allocated() / 2**30
                reserved = torch_mod.cuda.memory_reserved() / 2**30
                print(f"  [gpu] job {getattr(self, 'job_id', '?')} end: "
                      f"allocated={alloc:.2f}GiB reserved={reserved:.2f}GiB")
        except Exception:
            pass

    # ── frame_knobs_fps_relative ─────────────────────────────────────────
    # Frame-denominated tracking thresholds are tuned "in frames at 5 fps"
    # (FRAME_KNOB_REF_FPS). These helpers turn them into runtime values at the
    # job's tracking fps without touching the stored knob values.

    def _frame_knob_fps(self) -> float:
        """The job's nominal tracking fps (per-job override, else the
        sam3_track_fps knob) -- the rate the frame knobs are rescaled to.
        Nominal, not video_fps / frame_skip: the rounded skip (e.g. 24 fps
        video at 5 fps -> skip 5 -> 4.8 fps) would break 5-fps identity."""
        fps = getattr(self, "target_tracking_fps", None)
        if fps is None:
            fps = self.config.sam3_track_fps
        return float(fps)

    def _frame_knobs_relative(self) -> bool:
        """frame_knobs_fps_relative for this job (False with no config: a
        bare test job keeps the raw 5-fps reference values)."""
        return bool(getattr(getattr(self, "config", None),
                            "frame_knobs_fps_relative", False))

    def _scale_frames(self, n_ref: int, *, min_value: int = 1) -> int:
        """``n_ref`` (frames at 5 fps) at this job's tracking fps; the raw
        ``int(n_ref)`` when frame_knobs_fps_relative is OFF. 0 stays 0."""
        if not self._frame_knobs_relative():
            return int(n_ref)
        return scale_frames(n_ref, self._frame_knob_fps(),
                            FRAME_KNOB_REF_FPS, min_value=min_value)

    # Per-update rates tuned at 5 fps (applied once per analysis / tracked
    # frame) -> the same per-second effect at the job's tracking fps. Knob
    # OFF or 5 fps: the input value, unchanged.

    def _scale_decay(self, factor: float) -> float:
        """Multiplicative per-update retention d -> d ** (5 / fps)."""
        if not self._frame_knobs_relative():
            return factor
        return scale_decay(factor, self._frame_knob_fps(), FRAME_KNOB_REF_FPS)

    def _scale_alpha(self, alpha: float) -> float:
        """Per-update EMA weight on the NEW sample a -> 1 - (1 - a) ** (5 / fps)."""
        if not self._frame_knobs_relative():
            return alpha
        return scale_alpha(alpha, self._frame_knob_fps(), FRAME_KNOB_REF_FPS)

    def _scale_step(self, step: float) -> float:
        """Linear per-update increment s -> s * 5 / fps."""
        if not self._frame_knobs_relative():
            return step
        return scale_step(step, self._frame_knob_fps(), FRAME_KNOB_REF_FPS)

    def _scale_accel_noise(self, q: float) -> float:
        """Per-step white-acceleration KF variance q -> q * fps / 5."""
        if not self._frame_knobs_relative():
            return q
        return scale_accel_noise(q, self._frame_knob_fps(), FRAME_KNOB_REF_FPS)

    def _selective_config(self) -> SelectiveConfig:
        """SelectiveConfig for track_selective from the job knobs, with the
        frame-count fields rescaled to the tracking fps (max_missed, the TBD
        track death budget, has no knob: its dataclass default is the 5-fps
        reference)."""
        c = self.config
        fs = self._scale_frames
        return SelectiveConfig(
            margin_entry=c.selective_margin_entry,
            margin_exit=c.selective_margin_exit,
            gap_trigger=fs(c.selective_gap_trigger),
            min_streak=fs(c.selective_min_streak),
            window_max_frames=fs(c.selective_window_max_frames),
            mask_overlap_exit=c.selective_mask_overlap_exit,
            max_missed=fs(SelectiveConfig.max_missed),
            velocity_deltas=fs(SelectiveConfig.velocity_deltas),
            sam_budget_frac=c.selective_sam_budget_frac,
            kill_coast=c.selective_kill_coast,
            kill_coast_frames=fs(c.selective_kill_coast_frames),
            app_weight=(c.selective_app_weight
                        * self._emb_thr().selective_app_scale),
            app_ema=c.selective_app_ema,
            starve_windows=c.selective_starve_windows,
            starve_trigger=fs(c.selective_starve_trigger),
            starve_max_frames=fs(c.selective_starve_max_frames),
            starve_min_obs=fs(c.selective_starve_min_obs),
            retire_closed=c.selective_retire_closed,
            lazy_seed=c.selective_lazy_seed,
        )

    def _mask_tracker_frame_kwargs(self, view_stride: float) -> dict:
        """Frame-denominated MaskFieldTracker.track() kwargs: rescaled to the
        tracking fps, then (evict_dark_frames / backfill_min_lived_frames, as
        before) divided by the view's decimation stride."""
        from web.field.mask_tracker import (
            BACKFILL_DARK_STOP, BACKFILL_MIN_LIVED_FRAMES, DARK_REANCHOR_FRAMES,
            RETIREMENT_FRAMES)
        fs = self._scale_frames
        return dict(
            evict_dark_frames=scale_frame_knob(
                fs(self.config.evict_dark_frames), view_stride),
            backfill_min_lived_frames=scale_frame_knob(
                fs(BACKFILL_MIN_LIVED_FRAMES), view_stride),
            retirement_frames=fs(RETIREMENT_FRAMES),
            dark_reanchor_frames=fs(DARK_REANCHOR_FRAMES),
            backfill_dark_stop=fs(BACKFILL_DARK_STOP),
        )

    def _field_tracker_frame_kwargs(self) -> dict:
        """Update-count FieldTracker kwargs (one update per analysis frame)
        rescaled to the tracking fps. blind_zone_max_coast 0 (= use the
        occluded budget) stays 0."""
        from web.field.tracker import (
            GUARD_MOTION_WINDOW, MAX_COAST_OCCLUDED, MAX_COAST_OPEN)
        fs = self._scale_frames
        return dict(
            max_coast_open=fs(MAX_COAST_OPEN),
            max_coast_occluded=fs(MAX_COAST_OCCLUDED),
            guard_motion_window=fs(GUARD_MOTION_WINDOW),
            dup_reap_updates=fs(self.config.dup_reap_updates),
            blind_zone_max_coast=fs(
                int(getattr(self.config, "blind_zone_max_coast", 0) or 0)),
        )

    def _field_tracker_rate_kwargs(self) -> dict:
        """Per-update RATE FieldTracker kwargs at the tracking fps: the
        coast_vel_decay knob (per missed update, 5-fps reference) ->
        d ** (5 / fps); the gate widening per missed update -> x 5 / fps; the
        slots' KF process noise -> q x fps / 5 (per-second velocity
        uncertainty growth unchanged)."""
        from web.field.tracker import GATE_WIDEN_PER_MISS, KF_PROCESS_Q
        return dict(
            coast_vel_decay=self._scale_decay(self.config.coast_vel_decay),
            gate_widen_per_miss=self._scale_step(GATE_WIDEN_PER_MISS),
            kf_q=self._scale_accel_noise(KF_PROCESS_Q),
        )

    def _confidence_rate_kwargs(self) -> dict:
        """Identity-confidence ramps that tick once per analysis frame
        (calculate_confidence_update runs for every identity every frame):
        additive steps tuned at 5 fps -> x 5 / fps. The per-VLM-read
        reinforce / contradict steps are per event and stay as they are."""
        d = ConfidenceConfig()
        return dict(
            decay_rate=self._scale_step(d.decay_rate),
            observation_rise=self._scale_step(d.observation_rise),
            low_margin_drop=self._scale_step(d.low_margin_drop),
            roster_conflict_drop=self._scale_step(d.roster_conflict_drop),
        )

    def _apply_identity_frame_rates(self) -> None:
        """(Re)apply the fps-relative identity-layer values to the objects
        built in __init__ (so a per-job tracking fps set after construction
        is honoured): the confidence ramps and the registry's warm-up."""
        cc = getattr(self, "confidence_config", None)
        if cc is not None:
            for k, v in self._confidence_rate_kwargs().items():
                setattr(cc, k, v)
        reg = getattr(self, "identity_registry", None)
        if reg is not None and hasattr(reg, "warmup_frames"):
            reg.warmup_frames = self._identity_warmup_frames()

    def _identity_warmup_frames(self) -> int:
        """identity_warmup_frames (observations at the 5 fps reference: the
        span a new identity needs for its confidence to mature) at the
        tracking fps. 0 (off) stays 0."""
        cfg = getattr(self, "config", None)
        return self._scale_frames(int(getattr(cfg, "identity_warmup_frames", 5)))

    def _build_identity_registry(self) -> IdentityRegistry:
        """The job's IdentityRegistry, wired to the identity_continuity knobs."""
        cfg = getattr(self, "config", None)
        thr = self._emb_thr()
        cont = bool(getattr(cfg, "identity_continuity", False))
        return IdentityRegistry(
            app_floor=thr.identity_floor,
            update_margin=thr.update_margin,
            continuity=cont,
            continuity_max_m=float(getattr(cfg, "identity_continuity_max_m", 1.0)),
            warmup_frames=self._identity_warmup_frames(),
            alliance_by_territory=bool(getattr(cfg, "alliance_by_territory", True)),
            per_cam_appearance=bool(getattr(cfg, "identity_per_cam_appearance", False)),
            far_dist_m=5.5 if cont else 3.5,
        )

    def _build_fused_registry(self) -> FusedTrackRegistry:
        """The job's cross-camera FusedTrackRegistry (mask-tracker tracklet path)."""
        cfg = self.config
        return FusedTrackRegistry(
            app_floor=self._emb_thr().relink_floor,
            relink_max_dist_m=cfg.relink_max_dist_m,
            per_cam_relink=bool(getattr(cfg, "fused_per_cam_relink", False)),
            split_far_m=(float(cfg.fused_split_far_m)
                         if getattr(cfg, "fused_split_far", False) else 0.0),
            evidence_input_order=bool(
                getattr(cfg, "fused_evidence_input_order", True)),
        )

    def _record_fused_ids_summary(self) -> None:
        """End-of-job fused-id outcome counts (FusedTrackRegistry.stats): one
        log line + the ``fused_ids`` diagnostics gauge. No-op without a
        registry (Kalman / no-mask-tracker path)."""
        reg = getattr(self, "fused_registry", None)
        if reg is None:
            return
        keys = ("continued", "merged", "relinked", "created_with_emb",
                "created_no_emb", "created_crossview_only",
                "created_samecam_below_floor", "created_samecam_above_floor",
                "evidence_misaligned", "evidence_misaligned_type")
        if getattr(reg, "split_far_m", 0.0) > 0:
            keys += ("key_unbound_far", "split_far")
        counts = {k: int(reg.stats.get(k, 0)) for k in keys}
        counts["per_cam_relink"] = bool(reg.per_cam_relink)
        print("  [fused-ids] " + " ".join(f"{k} {counts[k]}" for k in keys)
              + f" (per_cam_relink {'on' if reg.per_cam_relink else 'off'})")
        self.identity_diagnostics.gauge("fused_ids", counts)

    def _retire_evicted_tracks(self, evicted_ids) -> None:
        """Identities evicted from the registry this frame are dead: drop the
        team (and confirmed flag) from their RobotTrack; votes stay as
        evidence history. A dead confirmed team would otherwise stay "taken"
        for the rest of the match — removed from the read roster
        (_remaining_rosters), blocking consecutive-lock confirmation and the
        Hungarian's locked teams on the live robot that really carries it —
        and, with live-only assignment, a dead track's tentative team would
        freeze and duplicate the live holder's label in all-track lists."""
        for rid in evicted_ids or ():
            track = self.robot_tracks.get(rid)
            if track is not None:
                track.team_number = None
                track.team_number_confirmed = False

    def _identity_churn_summary(self) -> tuple[str, dict]:
        """End-of-job identity churn telemetry: births by reason, evictions,
        continuity holds, and the age (born -> last seen) of each slot's
        final identity. One re-run line confirms the churn mechanism."""
        from web.field.identity import churn_summary
        reg = self.identity_registry
        fps = float(getattr(self, "video_fps", None) or 0.0) or None
        ages = {}
        if fps:
            for sid, iid in sorted(self._canonical_identity_slots().items()):
                ident = reg.identities.get(iid)
                if ident is not None:
                    ages[self._slot_label(sid)] = round(
                        max(0.0, (ident.last_seen_frame - ident.born_frame) / fps), 2)
        log = getattr(self, "_identity_log", None) or []
        span = ((log[-1]["frame_num"] - log[0]["frame_num"]) / fps
                if (log and fps) else None)
        return churn_summary(reg.stats, ages, span, reg.continuity)

    def _canonical_identity_slots(self) -> dict[int, int]:
        """Map at most three current identities per alliance onto the six slots.

        Active bindings win. Inactive identities occupy the remaining alliance
        slots so occlusion never creates an extra UI row.
        """
        assignments = {}
        identities = list(self.identity_registry.identities.values())
        for alliance, slots in (("blue", range(3)), ("red", range(3, 6))):
            slot_set = set(slots)
            alliance_ids = [i for i in identities if i.alliance == alliance]
            used_ids = set()
            for ident in alliance_ids:
                if ident.active_slot in slot_set and ident.active_slot not in assignments:
                    assignments[ident.active_slot] = ident.identity_id
                    used_ids.add(ident.identity_id)
            remaining = [i for i in alliance_ids if i.identity_id not in used_ids]
            remaining.sort(
                key=lambda i: (
                    not bool(getattr(i, "is_confirmed", False)),
                    -int(getattr(i, "last_seen_frame", 0)),
                    i.identity_id,
                )
            )
            free_slots = [slot for slot in slots if slot not in assignments]
            for slot, ident in zip(free_slots, remaining):
                assignments[slot] = ident.identity_id
        return assignments

    def _canonical_robot_rows(self) -> list[dict]:
        """Serialize exactly the fixed 3v3 roster slots for live/final results."""
        assignments = self._canonical_identity_slots()
        rows = []
        for slot_id in range(6):
            identity_id = assignments.get(slot_id)
            robot = self.robot_tracks.get(identity_id) if identity_id is not None else None
            best_vote_team = None
            best_vote = 0.0
            if robot is not None and robot.team_ocr_votes:
                best_vote_team, best_vote = max(
                    robot.team_ocr_votes.items(), key=lambda kv: kv[1]
                )
            rows.append({
                "id": identity_id,
                "slot": self._slot_label(slot_id),
                "slot_id": slot_id,
                "alliance": self._slot_alliance(slot_id),
                "team_number": (
                    self._get_display_team_number(robot) if robot is not None else None
                ),
                "confirmed": bool(robot and robot.team_number_confirmed),
                "team_candidate": best_vote_team,
                "team_candidate_votes": best_vote,
                "scores": robot.scores if robot is not None else 0,
                "position": robot.last_position if robot is not None else None,
            })
        return rows

    async def _bind_detection_identity(self, slot_id: int, identity_id: int):
        ident = self.identity_registry.identities.get(identity_id)
        if ident is not None:
            ident.active_slot = slot_id
            ident.last_seen_frame = self._current_frame
            if not getattr(self, "_mock_db", False):
                try:
                    await database.insert_match_robot_binding({
                        "job_id": self.job_id,
                        "identity_id": identity_id,
                        "slot": slot_id,
                        "start_frame": self._current_frame,
                    })
                except Exception as e:
                    print(f"Error inserting binding: {e}")

    async def _detach_expired_slots(self):
        if self.field_tracker is None:
            return
        import aiosqlite
        for event in self.field_tracker.binding_events:
            if event["event"] == "slot_expired":
                slot_id = event["slot_id"]
                # Snapshot: the await below yields the event loop, and a
                # concurrent coroutine can add/remove identities mid-iteration
                # (qm11's heavy identity churn hit "dict changed size during
                # iteration"). Iterating a list copy is stable across the await.
                for ident in list(self.identity_registry.identities.values()):
                    if ident.active_slot == slot_id:
                        ident.active_slot = None
                        if not getattr(self, "_mock_db", False):
                            try:
                                async with aiosqlite.connect(database.DB_PATH) as db:
                                    await db.execute(
                                        "UPDATE match_robot_binding SET end_frame = ? WHERE job_id = ? AND identity_id = ? AND slot = ? AND end_frame IS NULL",
                                        (self._current_frame, self.job_id, ident.identity_id, slot_id)
                                    )
                                    await db.commit()
                            except Exception as e:
                                print(f"Error updating end_frame: {e}")

    def _visible_identities(self) -> list[RobotIdentity]:
        """All active identities that are currently visible (not coasting)."""
        if self.field_tracker is None:
            return []
        visible_slots = {t.slot_id for t in self.field_tracker._emit() if t.status == "visible"}
        return [ident for ident in self.identity_registry.identities.values()
                if ident.active_slot in visible_slots]

    async def _sync_identity_registry_frame(self, fused: list, ev_list: list, track_outs: list, main_person_boxes=None, log_frame_num=None):
        self.identity_diagnostics.set_context(
            source_frame=self._current_frame,
            processed_frame=self._current_frame,
            match_sec=self._current_frame / (self.video_fps or 10.0),
        )
        # 1. Detach expired slots
        await self._detach_expired_slots()

        # 2. Gather observations
        observations = []
        slot_to_fused = {}
        slot_to_ev = {}

        # From assignment_evidence:
        for slot_id, evidence in self.field_tracker.assignment_evidence.items():
            det_idx = evidence["detection_idx"]
            if det_idx < len(fused):
                slot_to_fused[slot_id] = fused[det_idx]
                if det_idx < len(ev_list):
                    slot_to_ev[slot_id] = ev_list[det_idx]

        # From binding events:
        for event in self.field_tracker.binding_events:
            if event["event"] in ("slot_rebound", "slot_seeded"):
                slot_id = event["slot_id"]
                track_id = event["track_id"]
                fused_obs = next((o for o in fused if o.track_id == track_id), None)
                if fused_obs is not None:
                    slot_to_fused[slot_id] = fused_obs
                    for idx, o in enumerate(fused):
                        if o.track_id == track_id:
                            if idx < len(ev_list):
                                slot_to_ev[slot_id] = ev_list[idx]
                            break

        # Tracker binding disruptions per slot: a disrupted slot never gets the
        # identity_continuity pass (genuine swaps must still split). slot_rebound
        # is NOT in the set — it fires every frame a known track id re-binds to
        # its own slot (the steady state); a rebound/distance match that feeds
        # the slot from a DIFFERENT track id than last frame is caught below.
        disrupted_slots = {
            e.get("slot_id") for e in self.field_tracker.binding_events
            if e.get("event") in DISRUPTING_BINDING_EVENTS}
        feed = getattr(self, "_slot_feed_track", None)
        if feed is None:
            feed = self._slot_feed_track = {}
        for e in self.field_tracker.binding_events:
            if e.get("event") == "slot_expired":
                feed.pop(e.get("slot_id"), None)
        feed_changes = {}   # slot -> (prev feeder, new feeder); slot_boundary rows only
        for t in track_outs:
            tid = getattr(slot_to_fused.get(t.slot_id), "track_id", None)
            if tid is None:
                continue   # coasting / track-less: keep the last known feeder
            if feed.get(t.slot_id) not in (None, tid):
                disrupted_slots.add(t.slot_id)
                feed_changes[t.slot_id] = (feed.get(t.slot_id), tid)
            feed[t.slot_id] = tid

        # Construct IdentityObservation
        for t in track_outs:
            slot_id = t.slot_id
            fused_obs = slot_to_fused.get(slot_id)
            ev = slot_to_ev.get(slot_id)
            
            pos = fused_obs.detection.pos if fused_obs is not None else t.pos
            alliance = t.alliance
            emb = fused_obs.detection.embedding if fused_obs is not None else None
            cam_embs = (getattr(fused_obs.detection, "cam_embeddings", None)
                        if fused_obs is not None else None)
            
            margin = ev.margin if ev is not None else 1.0
            ev_type = ev.type if ev is not None else "initial"
            
            obs = IdentityObservation(
                slot_id=slot_id,
                pos=pos,
                alliance=alliance,
                embedding=emb,
                relink_margin=margin,
                continuity_evidence=ev_type,
                slot_disrupted=slot_id in disrupted_slots,
                cam_embeddings=cam_embs,
            )
            observations.append(obs)

        # 3. Call registry update
        def alliance_side(pos):
            if self.field_model is not None:
                return self.field_model.alliance_side(pos)
            return "blue" if pos[0] < self.field_length / 2.0 else "red"

        # Record each disappearance once. Registry update clears active slots, so
        # compare against the prior frame's bindings rather than repeatedly
        # recording an identity throughout a long occlusion.
        active_slot_ids = {obs.slot_id for obs in observations}
        for ident in self.identity_registry.identities.values():
            if ident.active_slot is not None and ident.active_slot not in active_slot_ids:
                event = self.co_occlusion_tracker.record_occlusion(
                    self._current_frame, ident.identity_id, ident.alliance
                )
                self.identity_diagnostics.increment("identity_occlusions")
                if len(event.identity_ids) == 2:
                    self.identity_diagnostics.record(
                        DiagnosticEvents.OCCLUSION_GROUP_OPENED,
                        event_id=event.event_id,
                        alliance=event.alliance,
                        identity_ids=sorted(event.identity_ids),
                    )

        self.identity_registry.update_frame(
            frame_idx=self._current_frame,
            observations=observations,
            alliance_side_fn=alliance_side
        )
        # Churn telemetry + dead-track retirement (always on, cheap).
        self._retire_evicted_tracks(self.identity_registry.frame_evictions)
        _diag = getattr(self, "diagnostic", None)
        if _diag is not None and self.identity_registry.frame_rejections:
            _row_frame = log_frame_num if log_frame_num is not None else self._current_frame
            for _row in self.identity_registry.frame_rejections:
                _diag.record_identity_reject(frame=_row_frame, **_row)

        # 3.5 Update live confidence signals
        from web.field.identity_confidence import (
            ConfidenceSignals,
            ConfidenceState,
            calculate_confidence_update,
            should_queue_immediate_read,
        )
        from web.embedder import cosine_similarity
        
        team_counts = {}
        for ident in self.identity_registry.identities.values():
            if ident.team_number:
                team_counts[ident.team_number] = team_counts.get(ident.team_number, 0) + 1

        for ident in self.identity_registry.identities.values():
            is_observed = (ident.active_slot is not None)
            
            # Find the observation relink_margin
            relink_margin = 1.0
            continuity_evidence = "initial"
            obs_emb = None
            obs = None
            if is_observed:
                # Find matching observation
                obs = next((o for o in observations if o.slot_id == ident.active_slot), None)
                if obs is not None:
                    relink_margin = obs.relink_margin
                    continuity_evidence = obs.continuity_evidence
                    obs_emb = obs.embedding

            # Check same-alliance co-occlusion re-emergence
            if is_observed:
                event = self.co_occlusion_tracker.handle_reemergence(
                    self._current_frame,
                    ident.identity_id,
                    ident.active_slot,
                    relink_margin
                )
                if event is not None:
                    self.identity_diagnostics.record(
                        DiagnosticEvents.OCCLUSION_GROUP_REEMERGED,
                        event_id=event.event_id,
                        identity_id=ident.identity_id,
                        slot_id=ident.active_slot,
                        margin=relink_margin,
                    )

            ambiguous_ids = self.co_occlusion_tracker.ambiguous_identity_ids()
            ident.is_ambiguous = ident.identity_id in ambiguous_ids
            if ident.is_ambiguous:
                self._request_immediate_read(ident, IMMEDIATE_AMBIGUOUS)

            # Check for appearance divergence
            # (identity_per_cam_appearance: same-camera EMA only; an
            # observation sharing no camera with the identity is not divergent.)
            appearance_divergent = False
            if is_observed and obs_emb is not None:
                sim = appearance_ema_similarity(
                    ident, obs,
                    per_cam=bool(getattr(self.identity_registry,
                                         "per_cam_appearance", False)))
                if sim is not None and sim < self._emb_thr().divergence_sim:
                    appearance_divergent = True

            roster_uniqueness_ok = True
            if ident.team_number:
                roster_uniqueness_ok = (team_counts.get(ident.team_number, 0) <= 1)

            signals = ConfidenceSignals(
                is_observed=is_observed,
                relink_margin=relink_margin,
                has_vlm_read=ident.has_vlm_read,
                vlm_agrees=ident.vlm_agrees,
                vlm_contradicts=ident.vlm_contradicts,
                is_confirmed=ident.is_confirmed,
                roster_uniqueness_ok=roster_uniqueness_ok
            )

            state = ConfidenceState(
                confidence=ident.confidence,
                is_confirmed=ident.is_confirmed
            )

            update = calculate_confidence_update(state, signals, self.confidence_config)

            # Log confidence changes crossing thresholds (from or to confirmed/high confidence)
            old_conf = ident.confidence
            new_conf = update.new_confidence
            ident.confidence = new_conf

            if (old_conf < 0.8 and new_conf >= 0.8) or (old_conf >= 0.4 and new_conf < 0.4):
                print(f"  Identity {ident.identity_id} confidence threshold crossed: {old_conf:.2f} -> {new_conf:.2f} (reasons: {', '.join(update.reasons)})")

            # Reset transient VLM flags
            ident.has_vlm_read = False
            ident.vlm_agrees = False
            ident.vlm_contradicts = False

            # Queue immediate reads on low confidence / bad signals — gated by
            # the escalation cooldown so a just-read identity isn't pinned at
            # priority 10 every frame its condition persists.
            if is_observed:
                # Same clock as the scheduler and the read stamps: the source
                # frame being processed (log_frame_num). _current_frame is
                # assigned at loop END, so in the main loop it is one stride
                # stale here. VLM_READ_CLOCK_FIX=0 restores _current_frame.
                _clock_frame = (log_frame_num
                                if (VLM_READ_CLOCK_FIX and log_frame_num is not None)
                                else self._current_frame)
                current_match_time = _clock_frame / (self.video_fps or 10.0)
                allow_immediate = should_queue_immediate_read(
                    current_match_time,
                    ident.last_vlm_time,
                    ident.last_immediate_queue_time,
                    self.confidence_config.immediate_read_cooldown_sec,
                )
                # Escalations that fired this frame, in check order; the first
                # names the queued read's trigger (read-trigger telemetry).
                fired = []
                prev_slot = self._last_bindings.get(ident.identity_id)
                # re-attachment
                if prev_slot is None and allow_immediate:
                    fired.append(IMMEDIATE_RE_ATTACHMENT)
                    print(f"  Immediate read queued for identity {ident.identity_id}: re-attachment to slot {ident.active_slot}")
                # low margins
                if relink_margin < self._emb_thr().confident_margin and allow_immediate:
                    fired.append(IMMEDIATE_LOW_MARGIN)
                    print(f"  Immediate read queued for identity {ident.identity_id}: low relink margin {relink_margin:.2f}")
                # appearance divergence
                if appearance_divergent and allow_immediate:
                    fired.append(IMMEDIATE_APPEARANCE_DIVERGENT)
                    print(f"  Immediate read queued for identity {ident.identity_id}: appearance divergent")
                # roster conflict
                if not roster_uniqueness_ok and allow_immediate:
                    fired.append(IMMEDIATE_ROSTER_CONFLICT)
                    print(f"  Immediate read queued for identity {ident.identity_id}: roster conflict")
                if fired:
                    # A new queue stamp is a new request: it renews the reason.
                    self._request_immediate_read(ident, fired[0], renew=True)
                    ident.last_immediate_queue_time = current_match_time

        # 4. Bind new slots to identities
        current_bindings = {}
        for ident in self.identity_registry.identities.values():
            if ident.active_slot is not None:
                current_bindings[ident.identity_id] = ident.active_slot

        for ident_id, slot_id in current_bindings.items():
            prev_slot = self._last_bindings.get(ident_id)
            if prev_slot != slot_id:
                await self._bind_detection_identity(slot_id, ident_id)

        self._last_bindings = current_bindings

        if log_frame_num is not None:
            try:
                for ident in self.identity_registry.identities.values():
                    slot = ident.active_slot
                    if slot is None:
                        continue
                    fobs = slot_to_fused.get(slot)
                    det = fobs.detection if fobs is not None else None
                    box = det.box if det is not None else None
                    overlap = bool(box is not None and main_person_boxes and any(
                        box_ios(tuple(box), tuple(pb)) >= PERSON_OVERLAP_IOS
                        for pb in main_person_boxes))
                    self._identity_log.append({
                        "frame_num": log_frame_num,
                        "identity_id": ident.identity_id,
                        "slot_id": slot,
                        "alliance": ident.alliance,
                        "pos": list(ident.last_seen_pos) if ident.last_seen_pos is not None else None,
                        "person_overlap": overlap,
                        "confirmed": bool(ident.is_confirmed or ident.team_number is not None),
                        # Per-frame appearance (DINOv2) of the slot's object, for the
                        # appearance-based slot-swap stitcher. In-memory only; the rerun
                        # script strips it before JSON and dumps embeddings to .npz.
                        "embedding": det.embedding if (det is not None and det.embedding is not None) else None,
                    })
            except Exception:
                pass
            if self._slot_boundary_logging():
                self._record_slot_boundaries(log_frame_num, track_outs, feed_changes)

    def _slot_boundary_logging(self) -> bool:
        """slot_boundary_log, or implied by identity_segment_resolve."""
        cfg = getattr(self, "config", None)
        return bool(getattr(cfg, "slot_boundary_log", False)
                    or getattr(cfg, "identity_segment_resolve", False))

    def _record_slot_boundaries(self, frame: int, track_outs: list, feed_changes: dict) -> None:
        """Exact per-(frame, slot) discontinuity rows (web/field/slot_boundaries.py)
        from this frame's tracker slot_events, feeder changes, identity births
        and corner-only transitions. Observation-only: reads state after the
        frame's decisions; any failure is swallowed."""
        try:
            from web.field.slot_boundaries import frame_boundary_rows
            corner = {t.slot_id: bool(getattr(t, "corner_only", False)) for t in track_outs}
            rows = frame_boundary_rows(
                frame, getattr(self.field_tracker, "slot_events", None), feed_changes,
                getattr(self.identity_registry, "frame_rejections", None),
                corner, getattr(self, "_boundary_prev_corner", None) or {},
                positions={t.slot_id: t.pos for t in track_outs})
            self._boundary_prev_corner = corner
            if not rows:
                return
            if getattr(self, "_slot_boundaries", None) is None:
                self._slot_boundaries = []
            self._slot_boundaries.extend(rows)
            diag = getattr(self, "diagnostic", None)
            if diag is not None:
                for row in rows:
                    diag.record_slot_boundary(row)
        except Exception:
            pass

    def _get_display_team_number(self, robot) -> Optional[str]:
        ident = self.identity_registry.identities.get(robot.robot_id)
        if ident and ident.is_ambiguous:
            return "AMBIGUOUS"
        return robot.team_number

    def _is_robot_on_alliance_side(self, robot_x: float, alliance: str) -> bool:
        """Check if a robot is on its alliance's side of the field.
        Robots can only score when shooting from their side toward their hub.
        Robots in the center are just cycling balls, not scoring."""
        if len(self.hubs) < 2:
            return True  # Can't determine sides yet, allow it
        
        # Midpoint between the two hubs divides the field
        midpoint = (self.hubs[0].x + self.hubs[1].x) / 2
        
        # Find which hub belongs to this alliance
        hub = next((h for h in self.hubs if h.alliance == alliance), None)
        if not hub:
            return True
        
        # Robot should be on the same side as its hub (between hub and field edge)
        # With some tolerance past the hub toward center (robots approach hub to shoot)
        tolerance = abs(self.hubs[1].x - self.hubs[0].x) * 0.15  # 15% of hub-to-hub distance
        
        if hub.x < midpoint:
            # Hub is on left side — robot should be left of midpoint (+ tolerance)
            return robot_x < midpoint + tolerance
        else:
            # Hub is on right side — robot should be right of midpoint (- tolerance)
            return robot_x > midpoint - tolerance

    def attribute_score(self, alliance: str, frame_num: int, timestamp: float,
                        ball_position: Optional[Tuple[float, float]] = None) -> None:
        """Attribute an OCR-confirmed score to the best robot candidate.
        
        PRIMARY: Use ball trajectory data — trace scored balls back to their shooter.
        FALLBACK: If no trajectory data, use robot proximity to hub.
        
        Multiple robots CAN score simultaneously; each scored ball maps to a shooter.
        """
        all_robots = list(self.robot_tracks.values())
        if not all_robots:
            print(f"  WARN: No robots tracked at all for {alliance} score attribution at frame {frame_num}")
            return
        
        # PRIMARY: Check for recent scored balls with trajectory-identified shooters
        # Look for balls that scored for this alliance within recent frames
        trajectory_shooter = None
        for scored_ball in reversed(self.scored_balls):
            if (scored_ball.scored_alliance == alliance and 
                scored_ball.shooter_robot_id is not None and
                abs(scored_ball.positions[-1][0] - frame_num) <= 60):
                trajectory_shooter = scored_ball.shooter_robot_id
                # Remove this scored ball so it's not double-counted
                self.scored_balls.remove(scored_ball)
                break
        
        if trajectory_shooter is not None and trajectory_shooter in self.robot_tracks:
            robot = self.robot_tracks[trajectory_shooter]
            
            # Calculate distance to hub for confidence
            hub = next((h for h in self.hubs if h.alliance == alliance), None)
            dist = 0
            if hub:
                origin = robot.last_position
                dist = np.sqrt((origin[0] - hub.x)**2 + (origin[1] - hub.y)**2)
            
            # Defer score attribution if identity is ambiguous
            ident = self.identity_registry.identities.get(robot.robot_id)
            if ident and ident.is_ambiguous:
                slot_id = ident.active_slot if ident else None
                self.deferred_attributions.append({
                    "alliance": alliance,
                    "frame_num": frame_num,
                    "timestamp": timestamp,
                    "slot_id": slot_id,
                    "distance_to_hub": dist
                })
                print(f"  DEFERRED trajectory attribution [{alliance}]: slot {slot_id} is ambiguous")
                return

            robot.scores += 1
            confidence = "high"  # Trajectory-based attribution is high confidence
            event = ScoringEvent(
                frame_num=frame_num, timestamp=timestamp, alliance=alliance,
                robot_id=robot.robot_id, team_number=robot.team_number,
                confidence=confidence, distance_to_hub=dist
            )
            self.scoring_events.append(event)
            self._mirror_event_to_replay()
            print(f"  TRAJECTORY attribution [{alliance}]: Robot {robot.team_number or robot.robot_id} "
                  f"(trajectory-based, dist={dist:.0f})")
            return
        
        # FALLBACK: No trajectory data — use proximity to hub
        alliance_robots = [r for r in all_robots if r.alliance == alliance]
        if not alliance_robots:
            alliance_robots = all_robots  # Use any robot if none match alliance
        
        hub = next((h for h in self.hubs if h.alliance == alliance), None)
        if not hub:
            best_robot = alliance_robots[0]
            ident = self.identity_registry.identities.get(best_robot.robot_id)
            if ident and ident.is_ambiguous:
                slot_id = ident.active_slot if ident else None
                self.deferred_attributions.append({
                    "alliance": alliance,
                    "frame_num": frame_num,
                    "timestamp": timestamp,
                    "slot_id": slot_id,
                    "distance_to_hub": 999
                })
                print(f"  DEFERRED proximity fallback (no hub) [{alliance}]: slot {slot_id} is ambiguous")
                return
            best_robot.scores += 1
            self.scoring_events.append(ScoringEvent(
                frame_num=frame_num, timestamp=timestamp, alliance=alliance,
                robot_id=best_robot.robot_id,
                team_number=best_robot.team_number,
                confidence="low", distance_to_hub=999
            ))
            self._mirror_event_to_replay()
            return
        
        # Filter to robots on their alliance side
        valid_robots = [r for r in alliance_robots 
                       if self._is_robot_on_alliance_side(r.last_position[0], alliance)]
        if not valid_robots:
            valid_robots = alliance_robots
        
        # Pick closest to hub as fallback
        best_robot = min(valid_robots, 
                        key=lambda r: np.sqrt((r.last_position[0] - hub.x)**2 + 
                                             (r.last_position[1] - hub.y)**2))
        dist_to_hub = np.sqrt((best_robot.last_position[0] - hub.x)**2 + 
                              (best_robot.last_position[1] - hub.y)**2)
        
        # Defer score attribution if identity is ambiguous
        ident = self.identity_registry.identities.get(best_robot.robot_id)
        if ident and ident.is_ambiguous:
            slot_id = ident.active_slot if ident else None
            self.deferred_attributions.append({
                "alliance": alliance,
                "frame_num": frame_num,
                "timestamp": timestamp,
                "slot_id": slot_id,
                "distance_to_hub": dist_to_hub
            })
            print(f"  DEFERRED proximity fallback [{alliance}]: slot {slot_id} is ambiguous")
            return

        best_robot.scores += 1
        confidence = "low"  # Proximity-only is low confidence
        event = ScoringEvent(
            frame_num=frame_num, timestamp=timestamp, alliance=alliance,
            robot_id=best_robot.robot_id, team_number=best_robot.team_number,
            confidence=confidence, distance_to_hub=dist_to_hub
        )
        self.scoring_events.append(event)
        self._mirror_event_to_replay()
        print(f"  PROXIMITY fallback [{alliance}]: Robot {best_robot.team_number or best_robot.robot_id} "
              f"(dist={dist_to_hub:.0f})")
    
    def _adjust_robot_scores_down(self, alliance: str, target_total: int) -> None:
        """When OCR says we over-counted, adjust per-robot scores proportionally."""
        alliance_robots = [r for r in self.robot_tracks.values() if r.alliance == alliance]
        if not alliance_robots:
            return
        
        current_total = sum(r.scores for r in alliance_robots)
        if current_total <= target_total:
            return
        
        if current_total == 0:
            return
        
        # Scale each robot's scores proportionally
        for robot in alliance_robots:
            robot.scores = max(0, round(robot.scores * target_total / current_total))
        
        # Fix rounding: adjust highest scorer to match exact total
        new_total = sum(r.scores for r in alliance_robots)
        diff = target_total - new_total
        if diff != 0 and alliance_robots:
            best = max(alliance_robots, key=lambda r: r.scores)
            best.scores = max(0, best.scores + diff)

    def _open_log_file(self) -> None:
        """Open a per-match log file and register it so module prints mirror into it."""
        try:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._log_path = LOGS_DIR / f"{ts}_{self.job_id}.log"
            self._log_file = open(self._log_path, "w", encoding="utf-8")
            _active_job_logs.append(self._log_file)
            self._log_file.write(
                "=== RoboScout Vision — match analysis log ===\n"
                f"job_id:       {self.job_id}\n"
                f"video:        {self.video_path}\n"
                f"match_teams:  blue={self.match_blue_teams} red={self.match_red_teams}\n"
                f"model:        {MODEL_PATH}\n"
                f"reid params:  APP_FLOOR={APP_FLOOR} POS_GATE_PX={POS_GATE_PX} "
                f"ASSIGN_MAX_COST={ASSIGN_MAX_COST} IDENTITY_INTERVAL={IDENTITY_INTERVAL}\n"
                f"started:      {datetime.datetime.now().isoformat(timespec='seconds')}\n"
                + "=" * 60 + "\n"
            )
            self._log_file.flush()
            print(f"Logging this match to {self._log_path}")
        except Exception as e:
            self._log_file = None
            _real_print(f"  (could not open match log: {e})")

    def _close_log_file(self) -> None:
        """Write a summary footer and close/deregister the per-match log file."""
        if not self._log_file:
            return
        try:
            print("=" * 60)
            print(f"FINAL scores: {self.alliance_scores}")
            for r in sorted(self.robot_tracks.values(), key=lambda r: (r.alliance, r.robot_id)):
                print(f"  Robot {r.robot_id} [{r.alliance}] team={r.team_number} "
                      f"confirmed={r.team_number_confirmed} scores={r.scores}")
            print(f"status: {self.status}  error: {self.error}")
            print(f"finished: {datetime.datetime.now().isoformat(timespec='seconds')}")
        finally:
            try:
                _active_job_logs.remove(self._log_file)
            except ValueError:
                pass
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def _init_field_tracking(self) -> bool:
        """Load calibration + field model and build the field-space tracker.

        Returns True if field tracking is ready. On any failure (no event loaded,
        missing/invalid calibration) returns False and records a clear error —
        the caller ends the job cleanly WITHOUT robot processing (decision 7).
        """
        if not self.event_key:
            self.error = ("No event loaded — load an event with a calibrated "
                          "camera before running inference.")
            print(f"  FIELD TRACKING DISABLED: {self.error}")
            return False
        versions = field_store.load_versions(self.event_key, self.camera)
        if not versions:
            _auto = field_store.load_auto_record(self.event_key, self.camera) or {}
            if _auto.get("status") == "ready":
                _hint = "auto-calibration is awaiting confirmation at /calibrate."
            elif _auto.get("status") == "running":
                _hint = "auto-calibration is still running — check /calibrate."
            else:
                _hint = "Calibrate the camera first."
            self.error = (f"No calibration found for event '{self.event_key}' "
                          f"camera '{self.camera}'. {_hint}")
            print(f"  FIELD TRACKING DISABLED: {self.error}")
            return False
        # select_start_epoch: a re-run of a match whose main moved mid-match starts
        # on the pre-move framing (camera_segments), not this match's post-move version.
        chosen = select_start_epoch(versions, self.match_key)
        cal = chosen["calibration"]
        self._calib_version_id = chosen["version_id"]
        if self.match_key is None:
            print(f"  [calib] no match_key — using latest version {chosen['version_id']}")
        else:
            print(f"  [calib] match {self.match_key}: epoch {chosen['version_id']} "
                  f"(start_match={chosen['start_match']})")
        if cal.camera_center is None:
            # Homography (or any pose-free) calibration has no camera center, so
            # occlusion ray-casting can't run. Require a pose-bearing solve.
            self.error = (f"Calibration for '{self.event_key}'/{self.camera} is "
                          f"mode '{cal.mode}' (no camera pose). Re-calibrate with the "
                          f"tag-anchored (pinhole) flow before running inference.")
            print(f"  FIELD TRACKING DISABLED: {self.error}")
            return False
        try:
            self.calib = cal
            self.field_model = FieldModel.load(cal.field_season)
            self.field_dims = (self.field_model.length_m, self.field_model.width_m)
            self.hub_prisms = hub_prisms(self.field_model)
            self.hub_no_robot_zones = prism_bounding_zones(self.hub_prisms)
            # One combined no-seed list for every gate: FieldTracker slot
            # seeding AND the SAM2/SAM3 prompt + re-prompt seed gates. User
            # zones are inflated to absorb corner-cam projection error; they
            # are also kept separately for the low-camera ray gate (hub zones
            # stay point-test only — robots park flush to hubs).
            # Raw (uninflated) rects kept separately for the corroboration
            # gate: blinding corroboration needs tight footprints so a robot
            # parked BESIDE the equipment keeps its detector evidence.
            self.user_seed_zones_raw = load_zones(self.event_key)
            self.user_seed_zones = inflate_zones(
                self.user_seed_zones_raw, ZONE_SEED_MARGIN_M
            )
            static_zones = self.user_seed_zones + self.hub_no_robot_zones
            self.static_seed_zones = static_zones
            if static_zones:
                print(f"  Static-structure zones (field m, user zones "
                      f"inflated {ZONE_SEED_MARGIN_M}m): {static_zones}")
            # Suspect zones for the occlusion re-acquisition guard: bounding
            # rects of every fixed structure footprint (bumps/hubs/trenches).
            # Unlike static_zones these are motion-conditioned in the tracker,
            # not hard no-seed blocks — robots legitimately cross bumps.
            suspect_zones = []
            if self.config.occlusion_rebind_guard:
                footprints = structure_footprints(self.field_model, self.hub_prisms)
                for polys in footprints.values():
                    for poly in polys:
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        suspect_zones.append(
                            (min(xs), min(ys), max(xs), max(ys)))
                print(f"  Occlusion rebind guard ON: {len(suspect_zones)} "
                      "suspect structure footprints")
            self.field_tracker = FieldTracker(
                self.field_model.length_m, zones=static_zones,
                corner_only_r_scale=self.config.corner_only_r_scale,
                sticky_max_dist_m=self.config.sticky_max_dist_m,
                suspect_zones=suspect_zones,
                occlusion_rebind_guard=self.config.occlusion_rebind_guard,
                kin_gate_enabled=self.config.kin_gate,
                kin_max_speed_mps=self.config.kin_max_speed_mps,
                record_history=self.config.rts_smooth,
                assign_partial_fix=self.config.assign_partial_fix,
                coast_gate_phys=self.config.coast_gate_phys,
                reseed_identity=self.config.reseed_identity,
                corner_dup_suppress=self.config.corner_dup_suppress,
                phys_reach_mps=self.config.phys_reach_mps,
                max_speed_m_s=max(5.5, float(self.config.phys_reach_mps)),
                phys_reach_slack_m=self.config.phys_reach_slack_m,
                phys_corner_slack_m=self.config.phys_corner_slack_m,
                reseed_hold_s=self.config.reseed_hold_s,
                corner_dup_radius_m=self.config.corner_dup_radius_m,
                alliance_by_territory=self.config.alliance_by_territory,
                colorless_pigeonhole_seed=bool(getattr(self.config, "colorless_pigeonhole_seed", False)),
                dup_seed_guard_m=self.config.dup_seed_guard_m,
                dup_reap_m=self.config.dup_reap_m,
                colourless_stationary_gate=self.config.colourless_stationary_gate,
                colourless_stationary_s=self.config.colourless_stationary_s,
                colourless_stationary_span_m=self.config.colourless_stationary_span_m,
                blind_zone_hold=bool(getattr(self.config, "blind_zone_coast", False)),
                # Update-count budgets (max_coast_open/occluded,
                # guard_motion_window, dup_reap_updates,
                # blind_zone_max_coast), rescaled to the tracking fps.
                **self._field_tracker_frame_kwargs(),
                # Per-update rates (coast_vel_decay knob, gate widening per
                # miss, KF process noise) at the same per-second effect.
                **self._field_tracker_rate_kwargs())
            # Identity-layer per-frame rates / warm-up built in __init__:
            # re-applied here so a per-job tracking fps is honoured.
            self._apply_identity_frame_rates()
            _ffps = self._frame_knob_fps()
            print(f"  [frame-knobs] fps_relative="
                  f"{bool(self.config.frame_knobs_fps_relative)} "
                  f"track_fps={_ffps:g} (ref {FRAME_KNOB_REF_FPS:g} fps, "
                  f"scale x{_ffps / FRAME_KNOB_REF_FPS:.2f})"
                  + ("" if self.config.frame_knobs_fps_relative
                     or _ffps == FRAME_KNOB_REF_FPS
                     else " -- raw frame counts, durations NOT preserved"))
            self.radar = Radar(self.field_model.length_m, self.field_model.width_m,
                               field_model=self.field_model)
            self._radar_trails = {}
            # Auto-only comparison runs overlay Manta's human-scouted auto paths on
            # the Field Map (cache-only; no network). Off unless auto_period_only AND
            # cached Manta data exist for this match.
            manta_ref = overlay_paths_for_job(self.config.auto_period_only, self.match_key)
            if manta_ref:
                self.radar.set_reference_paths(manta_ref)
                self._radar_reference_paths = [
                    {"alliance": getattr(p, "alliance", None),
                     "team_number": getattr(p, "team_number", None),
                     "path_m": [[float(x), float(y)] for x, y in getattr(p, "path_m", ())]}
                    for p in manta_ref]
                print(f"  [manta] overlaying {len(manta_ref)} scouted auto paths "
                      f"for {self.match_key}")
            elif self.config.auto_period_only and self.match_key:
                print(f"  [manta] auto-only run but no cached Manta paths for {self.match_key}")
            selection = {}
            for _name in load_layout(event_key=self.event_key).keys():
                _vs = field_store.load_versions(self.event_key, _name)
                _pick = select_epoch(_vs, self.match_key)
                if _pick is not None:
                    selection[_name] = _pick["version_id"]
            self.views = load_views(self.event_key, selection=selection)  # main first; corners if calibrated
            self._view_selection = dict(selection)
            print(f"  Cameras active: {[v.name for v in self.views]}")
            # Per-camera ground position, for the vote ray-consistency gate
            # (identity_confidence.vote_ray_cross_m): a bumper crop's own
            # camera saw it on the ray camera_center -> detection, and a slot
            # position far off that ray is evidence of a wrong merge.
            # Homography-mode calibrations have no camera_center (no pose),
            # so those cameras are simply absent from the map and the gate
            # no-ops for their evidence (see call site's `center is not None`
            # guard).
            self._refresh_camera_centers()
            self._init_floor_fuel()
        except Exception as e:
            self.error = f"Failed to initialize field tracking: {e}"
            print(f"  FIELD TRACKING DISABLED: {self.error}")
            return False
        self.field_tracking = True
        self._drift_monitor = (
            DriftMonitor(CALIB_MONITOR_INTERVAL_S, CALIB_DRIFT_MAX_M, CALIB_CHECK_MIN_TAGS)
            if (CALIB_MONITOR_ENABLED and CALIB_CHECK_ENABLED and self.calib is not None)
            else None)
        self._drift_warned = False
        print(f"  Field tracking ENABLED: event={self.event_key} camera={self.camera} "
              f"season={cal.field_season} mode={cal.mode}")
        return True

    def _blind_zone_for(self, views):
        """blind_zone_coast: the BlindZone of this posed view set (cached per
        set of view names; calibrations are fixed once tracking starts)."""
        key = frozenset(v.name for v in views)
        zone = self._blind_zones.get(key)
        if zone is None:
            cfg = self.config
            zone = compute_blind_zone(
                views, self.field_dims,
                margin_px=float(cfg.blind_zone_margin_px),
                corner_min_range_m=float(cfg.blind_corner_min_range_m),
                margin_m=float(cfg.blind_zone_margin_m),
                top_crop=ROBOT_TRACK_TOP_CROP_ENABLED,
                top_probe_m=float(cfg.blind_zone_top_probe_m))
            self._blind_zones[key] = zone
        return zone

    def _init_blind_zone(self) -> None:
        """blind_zone_coast: compute the camera blind zone(s) once the job's
        views are final (after the per-match corner step), log them and keep a
        JSON record for the replay summary. A view with active_until_frame
        (2025 endgame corner re-tile) gives a second, main-only-ish phase."""
        self._blind_zones = {}
        self._blind_zone = None
        self._blind_zone_record = None
        if (not getattr(self.config, "blind_zone_coast", False)
                or self.field_tracker is None or not getattr(self, "field_dims", None)):
            return
        posed = [v for v in self.views
                 if v.calibration is not None and v.calibration.camera_center is not None]
        if not posed:
            return
        # Phase boundaries: every frame the posed view set changes — a view's
        # active_until_frame (2025 endgame corner cutoff) and, for camera_segments
        # slices, a slice's active_from_frame. The first phase holds the views
        # active at the start of processing.
        ranges = getattr(self, "processing_ranges", None) or []
        first = int(ranges[0][0]) if ranges else None
        cuts = {u for u in (_view_active_until(v) for v in posed) if u is not None}
        cuts |= {f for f in (_view_active_from(v) for v in posed)
                 if f is not None and (first is None or f > first)}

        def _active_from_start(v):
            f = _view_active_from(v)
            return f is None or (first is not None and f <= first)
        phases = [(None, [v for v in posed if _active_from_start(v)])]
        for cut in sorted(cuts):
            phases.append((cut, [v for v in posed if _view_active_at(v, cut)]))
        rec = {"phases": []}
        for from_frame, vs in phases:
            zone = self._blind_zone_for(vs)
            print(f"  [blind-zone] from frame {from_frame or 0}: {zone.describe()}")
            rec["phases"].append({"from_frame": from_frame, **zone.summary()})
        self._blind_zone = self._blind_zone_for(phases[0][1] or posed)
        self.field_tracker.blind_zone = self._blind_zone
        self._blind_zone_record = rec

    def _blind_out_of_view(self, posed, view):
        """blind_zone_coast: resolve_occlusion's out_of_view callable for
        ``view`` (None when off). Switches the tracker's zone (re-acquisition
        gate) when the posed view set changes (endgame corner cutoff,
        camera_segments slice boundaries)."""
        if (not getattr(self.config, "blind_zone_coast", False)
                or not getattr(self, "_blind_zones", None)):
            return None
        zone = self._blind_zone_for(posed)
        if zone is not self._blind_zone:
            self._blind_zone = zone
            if self.field_tracker is not None:
                self.field_tracker.blind_zone = zone
            print(f"  [blind-zone] active views changed: {zone.describe()}")
        return lambda pos, _z=zone, _n=view.name: _z.out_of_view(_n, pos)

    def _refresh_camera_centers(self) -> None:
        self._camera_centers_xy = {}
        for v in self.views:
            cc = v.calibration.camera_center if v.calibration else None
            if cc is not None:
                self._camera_centers_xy[v.name] = (float(cc[0]), float(cc[1]))

    def _compute_endgame_cutoff(self) -> Optional[dict]:
        """Where the corner cameras' teleop framing ends, for a season whose
        broadcast re-tiles the camera row at the endgame
        (Season.endgame_layout_switch; 2025: the reef cameras narrow and a barge
        view appears at 0:20). None for every other season (2026).

        Same logic as event auto-calibration: ``auto_calibrate.
        endgame_start_from_clock`` on this job's own clock scan, then
        ``auto_calibrate.endgame_cutoff`` (clock - margin, else the conservative
        estimate from the start of the video). Returns its dict plus
        ``cutoff_frame``: the first source frame on the endgame side."""
        season = getattr(self, "_match_season", None)
        if season is None:
            season = field_season_mod.season_for_event(getattr(self, "event_key", None))
        if not getattr(season, "endgame_layout_switch", False):
            return None
        fps = float(getattr(self, "video_fps", 0) or 0)
        ranges = getattr(self, "processing_ranges", None) or []
        if fps <= 0 or not ranges:
            return None
        clock = None
        try:
            clock = auto_calibrate.endgame_start_from_clock(
                getattr(self, "_clock_samples", None) or [], fps,
                getattr(self, "match_periods", None) or [], season)
        except Exception as e:
            print(f"  [endgame] clock-based endgame start failed: {e}")
        window = (ranges[0][0] / fps, ranges[-1][1] / fps)
        eg = auto_calibrate.endgame_cutoff(season, window, clock=clock)
        eg["cutoff_frame"] = int(round(float(eg["cutoff_s"]) * fps))
        warn = "" if eg["method"] == "match_clock" else " — WARNING: teleop clock not read"
        print(f"  [endgame] {season.name}: corner layout switches at the endgame; "
              f"teleop framing ends at {eg['cutoff_s']:.1f} s (frame {eg['cutoff_frame']}, "
              f"{eg['method']}){warn}")
        return eg

    def _apply_endgame_corner_cutoff(self) -> None:
        """endgame_layout_switch seasons: every corner view is inactive from the
        cutoff frame on (CameraView.active_until_frame) — its detections, mask
        tracking and crops would be the re-tiled endgame framing projected through
        the teleop calibration. Main stays active. No cutoff (2026): untouched."""
        eg = getattr(self, "endgame_cutoff", None)
        if not eg or eg.get("cutoff_frame") is None:
            return
        cut = int(eg["cutoff_frame"])
        names = []
        for v in getattr(self, "views", None) or []:
            if not _is_main_cam(v):
                # Intersect with an existing window (camera_segments slice that
                # already ends earlier), never widen it.
                until = _view_active_until(v)
                v.active_until_frame = cut if until is None else min(until, cut)
                names.append(v.name)
        if names:
            print(f"  [endgame] corner views {names} feed tracking only before frame "
                  f"{cut} ({eg['cutoff_s']:.1f} s, {eg['method']})")

    def _frame_views(self, frame_num: int) -> list:
        """The views that feed fusion / tracking / identity at ``frame_num`` (all of
        them unless a view's ``active_until_frame`` has passed or, for a
        camera_segments slice, its ``active_from_frame`` is still ahead)."""
        return [v for v in self.views if _view_active_at(v, frame_num)]

    # --- camera_segments: frame-specific main view / calibration -------------
    def _main_view_at(self, frame_num: int):
        """The main-camera view (slice) active at ``frame_num``, None in a main
        gap (camera moving) or when there is no main view. Knob off: the main
        view."""
        for v in getattr(self, "views", None) or []:
            if _is_main_cam(v) and _view_active_at(v, frame_num):
                return v
        return None

    def _main_view_name_at(self, frame_num: int) -> str:
        v = self._main_view_at(frame_num)
        return v.name if v is not None else "main"

    def _main_calib_at(self, frame_num: Optional[int] = None):
        """The main calibration for a frame-specific consumer (HUD wireframe /
        robot plane, drift monitor). ``self.calib`` unless camera_segments split
        main (``_main_sliced``): then the active main slice's calibration, None
        in a main gap."""
        if frame_num is None or not getattr(self, "_main_sliced", False):
            return self.calib
        v = self._main_view_at(frame_num)
        return v.calibration if v is not None else None

    def _panel_views(self, frame_num: int) -> list:
        """One view per physical corner camera for the HUD panels (in view
        order): the slice active at ``frame_num``, else (a gap, or the 2025
        endgame) the latest slice that started before it, else the first."""
        out: dict = {}
        for v in self.views:
            if _is_main_cam(v):
                continue
            cam = _cam_of(v)
            cur = out.get(cam)
            if cur is None:
                out[cam] = v
                continue
            if _view_active_at(cur, frame_num):
                continue
            frm = _view_active_from(v)
            if _view_active_at(v, frame_num) or (frm is not None and frm <= frame_num):
                out[cam] = v
        return list(out.values())

    def _corner_step_frange(self, log_tag: Optional[str] = "corner-calib"):
        """The frame range the per-match corner step checks / re-solves on: the
        processing range, cut before the endgame re-tile on an
        endgame_layout_switch season (2025). Returns (frange, eg_log) where
        eg_log is the cutoff summary for the per-match log (None: no cutoff)."""
        frange = (int(self.processing_ranges[0][0]), int(self.processing_ranges[-1][1]))
        # endgame_layout_switch seasons (2025): the corner crops/calibrations
        # describe the teleop framing only — the endgame re-tile would read as a
        # camera move (every corner dropped) and mix two framings into the check
        # and re-solve. Check on the frames before the cutoff only.
        eg = getattr(self, "endgame_cutoff", None)
        eg_log = None
        if eg is not None and eg.get("cutoff_frame") is not None:
            hi = min(frange[1], int(eg["cutoff_frame"]) - 1)
            if hi > frange[0]:
                frange = (frange[0], hi)
            eg_log = {k: eg[k] for k in ("cutoff_s", "method", "cutoff_frame", "endgame_t_s")
                      if k in eg}
            if log_tag:
                print(f"  [{log_tag}] endgame layout switch: corner check on frames "
                      f"{frange[0]}-{frange[1]} (cutoff {eg['cutoff_s']:.1f} s, {eg['method']})")
        return frange, eg_log

    def _corner_step_config(self, detect_motion: bool = True, transfer: bool = False):
        """CornerStepConfig from the job's knobs. ``detect_motion`` False when
        camera_segments already answered whether the camera moved; ``transfer`` turns
        on the registration transfer (camera_segments segments)."""
        from web.field import corner_per_match as cpm
        cfg = self.config
        return cpm.CornerStepConfig(
            transfer=bool(transfer),
            check_max_m=float(cfg.corner_check_max_m),
            resolve_max_m=float(cfg.corner_resolve_max_m),
            same_view_fallback=bool(getattr(cfg, "corner_same_view_fallback", True)),
            same_view_max_px=float(getattr(cfg, "corner_same_view_max_px", 8.0)),
            auto_full_solve=bool(getattr(cfg, "calib_auto_on_move", False)),
            detect_motion=bool(detect_motion))

    def _corner_epoch_setup(self, camera: str, sel: dict):
        """The corner step's per-camera inputs for THIS match: the covering epoch
        (or the job's selected version), the prior per-match log entry (operator
        rejection), the fallback-lens alt epochs and the same-view reference
        callable. None when the camera has no version at all."""
        from web.field import corner_per_match as cpm
        versions = field_store.load_versions(self.event_key, camera)
        epoch = (next((x for x in versions if x["version_id"] == sel.get(camera)), None)
                 or select_start_epoch(versions, self.match_key))
        if epoch is None:
            return None
        prior = field_store.load_permatch_log(self.event_key, camera).get(self.match_key) or {}
        rejected = prior.get("status") == "rejected"
        # Fallback lens: the covering NON-per-match version (operator / event
        # auto-calibration), in case a chain of per-match adoptions carries a
        # poorly conditioned lens.
        base = select_epoch([x for x in versions
                             if (x.get("source") or {}).get("method") != "auto_per_match"],
                            self.match_key)
        alts = [base] if base is not None and base["version_id"] != epoch["version_id"] else []
        # A re-run of a match whose camera moved: this match's earlier post-move
        # adoption is a ready lens source for re-solving the later segment.
        from web.field.match_order import is_mid_match_version
        alts += [x for x in versions if is_mid_match_version(x, self.match_key)
                 and x["version_id"] not in {epoch["version_id"]}
                 | {a["version_id"] for a in alts}][-1:]
        crop = next((v.crop for v in self.views if _cam_of(v) == camera), None)
        # Same-view fallback reference: the epoch's calibration frame (median
        # of its source match), cached per version so later jobs need no
        # source video.
        def ref_view_fn(ep=epoch, cam=camera, crop=crop, ev=self.event_key):
            evid = ep["version_id"]
            return cpm.reference_view(
                ep, crop,
                load_cached=lambda: field_store.load_refview(ev, cam, evid),
                save_cached=lambda b: field_store.save_refview(ev, cam, evid, b))
        return SimpleNamespace(epoch=epoch, prior=prior, rejected=rejected, alts=alts,
                               ref_view_fn=ref_view_fn)

    def _run_corner_step(self, v, setup, frange, ccfg, judge, drop: bool,
                         transfer_ref=None):
        """One ``corner_per_match.corner_step`` call for view ``v`` over
        ``frange``; an exception becomes a dropped / failed_kept outcome."""
        from web.field import corner_per_match as cpm
        fps = float(self.video_fps or 30.0)
        try:
            return cpm.corner_step(self.video_path, self.match_key, _cam_of(v), v.crop,
                                   v.masks, self.field_model, setup.epoch, frange, fps, ccfg,
                                   judge=judge, rejected=setup.rejected, drop_on_fail=drop,
                                   alt_epochs=setup.alts, ref_view_fn=setup.ref_view_fn,
                                   transfer_ref=transfer_ref)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return cpm.CornerOutcome("dropped" if drop else "failed_kept",
                                     f"corner step error: {type(e).__name__}: {e}",
                                     setup.epoch["version_id"])

    def _corner_per_match_step(self) -> dict:
        """corner_per_match_calib: decide each CORNER view's calibration for THIS
        match before tracking (web/field/corner_per_match.py) — keep the covering
        epoch when it checks out, else re-solve from this match's footage and adopt
        it as a new version anchored at the match (used immediately), else drop the
        corner view from this job (corner_drop_on_fail). With calib_auto_on_move a
        corner no existing lens re-solves gets a fresh full solve before it is
        dropped. Main is untouched (it has the drift check + calib_auto_on_move /
        staged autofix). Logs every outcome per (event, camera,
        match) for the calibrate page. Returns {camera: outcome summary}.

        camera_segments (``_camera_segment_step`` ran first): corners it already
        split into slices are skipped (their per-segment outcomes are carried
        over), and a corner it found steady is checked with motion detection off
        (segmentation already answered that question)."""
        self._corner_calib_outcomes = dict(getattr(self, "_segment_corner_outcomes", None) or {})
        cfg = getattr(self, "config", None)
        if (not getattr(cfg, "corner_per_match_calib", False) or not self.match_key
                or not self.event_key or not self.processing_ranges
                or self.field_model is None):
            return self._corner_calib_outcomes
        handled = getattr(self, "_segmented_cameras", None) or set()
        answered = getattr(self, "_segmentation_answered", None) or set()
        corners = [v for v in self.views if not _is_main_cam(v) and _cam_of(v) not in handled]
        if not corners:
            return self._corner_calib_outcomes
        from web.field import corner_per_match as cpm
        t0 = time.perf_counter()
        frange, eg_log = self._corner_step_frange()
        drop = bool(cfg.corner_drop_on_fail)
        judge = _auto_calib_judge()
        sel = getattr(self, "_view_selection", None) or {}
        for v in corners:
            setup = self._corner_epoch_setup(v.name, sel)
            if setup is None:
                continue
            epoch, prior, rejected = setup.epoch, setup.prior, setup.rejected
            ccfg = self._corner_step_config(detect_motion=v.name not in answered)
            out = self._run_corner_step(v, setup, frange, ccfg, judge, drop)
            if eg_log is not None:
                out.metrics = {**(out.metrics or {}),
                               "endgame_cutoff_s": eg_log["cutoff_s"],
                               "endgame_cutoff_method": eg_log["method"]}
            new_vid = None
            if out.status == "adopted":
                new_vid = field_store.save_version(
                    self.event_key, v.name, out.calibration, start_match=self.match_key,
                    label=cpm.LABEL,
                    source=_version_source(self.event_key, v.name, {
                        "method": "auto_per_match", "crop": [int(c) for c in v.crop],
                        "auto_tags": out.auto_tags, "manual_tags": out.manual_tags,
                        "metrics": out.metrics, "match_key": self.match_key,
                        "base_epoch": epoch["version_id"]}))
                v.calibration = out.calibration
                sel[v.name] = new_vid
            elif out.status == "dropped":
                self.views = [x for x in self.views if x is not v]
            preview = None
            if out.overlay is not None:
                try:
                    preview = field_store.save_permatch_preview(
                        self.event_key, v.name, self.match_key,
                        auto_calibrate.encode_jpeg(out.overlay, 85))
                except Exception as e:
                    print(f"  [corner-calib] {v.name}: preview not saved: {e}")
            entry = {"status": "rejected" if rejected else out.status,
                     "job_outcome": out.status,
                     "version_id": new_vid, "epoch_checked": out.epoch_checked,
                     "metrics": out.metrics, "reason": out.reason, "preview": preview,
                     "seconds": round(out.seconds, 1),
                     "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if eg_log is not None:
                entry["endgame_cutoff"] = eg_log
            if rejected:       # the operator's decision persists across re-runs
                entry["rejected_version"] = prior.get("rejected_version") or prior.get("version_id")
                entry["prev_status"] = prior.get("prev_status")
                entry["rejected_at"] = prior.get("rejected_at")
            field_store.save_permatch_entry(self.event_key, v.name, self.match_key, entry)
            self._corner_calib_outcomes[v.name] = {
                "status": out.status, "version_id": new_vid or (
                    out.epoch_checked if out.status in ("kept", "failed_kept") else None),
                "epoch_checked": out.epoch_checked, "reason": out.reason,
                "metrics": out.metrics, "seconds": round(out.seconds, 1)}
            print(f"  [corner-calib] {v.name} {self.match_key}: {out.status.upper()} "
                  f"({out.seconds:.0f}s) — {out.reason}")
        self._view_selection = sel
        self._refresh_camera_centers()
        self.timings["corner_calib"] = round(time.perf_counter() - t0, 2)
        print(f"  Cameras active after corner step: {[v.name for v in self.views]}")
        return self._corner_calib_outcomes

    # --- camera_segments: mid-match camera moves (view slices) -----------------
    # docs/mid-match-camera-moves-2026-11.md sections 2-3.

    def _camera_segment_step(self) -> dict:
        """camera_segments knob: split every camera that moved DURING this match
        into steady-segment view slices, each with its own calibration and active
        window [active_from_frame, active_until_frame); the moving gap feeds
        nothing. Runs before ``_corner_per_match_step`` (which then skips the
        cameras handled here). Corners: ``corner_step`` per segment (motion
        detection off); a failed segment drops only its slice. Main: segment 0
        keeps the start-checked calibration; a later segment is tag-checked
        against the previous segment's calibration, else re-solved
        (``resolve_moved_camera``) on its own window, else dropped (main inactive
        there). Returns {camera: summary}; knob off -> {} and nothing changes."""
        self._camera_segments_record = None
        self._segmented_cameras = set()
        self._segmentation_answered = set()
        self._segment_corner_outcomes = {}
        self._camera_gaps = {}
        self._main_calibration_segments = None
        self._main_sliced = False
        self._camera_segment_warnings = []
        cfg = getattr(self, "config", None)
        if (not getattr(cfg, "camera_segments", False) or not self.processing_ranges
                or self.field_model is None or not getattr(self, "views", None)):
            return {}
        import importlib
        csg = importlib.import_module("web.field.camera_segments")
        t0 = time.perf_counter()
        fps = float(self.video_fps or 30.0)
        full = (int(self.processing_ranges[0][0]), int(self.processing_ranges[-1][1]))
        corner_range, eg_log = self._corner_step_frange(log_tag=None)
        seg_cfg = csg.SegmentConfig(
            move_px=float(getattr(cfg, "camera_segments_move_px", 8.0)),
            min_segment_s=float(getattr(cfg, "camera_segments_min_segment_s", 4.0)))
        # Corners respect the endgame cutoff exactly like the corner step (2025:
        # the re-tile is not a camera move); main is segmented over the whole
        # processing range. One shared decode pass when the ranges agree.
        groups = {}
        for v in self.views:
            rng = full if _is_main_cam(v) else corner_range
            groups.setdefault(rng, {})[v.name] = (v.crop, v.masks)
        found, errors = {}, []
        for rng, cams in groups.items():
            try:
                found.update(csg.find_camera_segments(self.video_path, cams, rng, fps,
                                                      cfg=seg_cfg) or {})
            except Exception as e:
                import traceback
                traceback.print_exc()
                errors.append(f"{sorted(cams)}: {type(e).__name__}: {e}")
        record = {"frame_range": list(full), "corner_frame_range": list(corner_range),
                  "cameras": {}}
        if eg_log is not None:
            record["endgame_cutoff"] = eg_log
        if errors:
            record["errors"] = errors
            self._camera_segment_warnings.append(
                "camera segmentation failed (" + "; ".join(errors) + "); those cameras "
                "run as before (a corner that moved is dropped).")
        out = {}
        judge = None
        for v in list(self.views):
            cs = found.get(v.name)
            if cs is None:
                continue
            self._segmentation_answered.add(v.name)
            segs = [(int(a), int(b)) for a, b in (cs.segments or [])]
            gaps = [(int(a), int(b)) for a, b in (cs.gaps or [])]
            crec = {"segments": [list(s) for s in segs], "gaps": [list(g) for g in gaps],
                    # JSON-safe (numpy scalars from the segmenter -> Python)
                    "moves": json.loads(json.dumps(
                        list(cs.moves or []),
                        default=lambda o: o.item() if hasattr(o, "item") else str(o))),
                    "samples": int(cs.samples or 0),
                    "seconds": round(float(cs.seconds or 0.0), 1)}
            record["cameras"][v.name] = crec
            if not cs.moved:
                crec["status"] = "steady"
                continue
            if not segs:
                crec["status"] = "no_steady_segment"
                if _is_main_cam(v):
                    print(f"  [cam-segments] {v.name}: moved with no steady segment — "
                          f"main left as before")
                else:
                    self.views = [x for x in self.views if x is not v]
                    self._segmented_cameras.add(v.name)
                    self._camera_segment_warnings.append(
                        f"Camera '{v.name}' never held still for "
                        f"{seg_cfg.min_segment_s:.0f} s this match; dropped.")
                    print(f"  [cam-segments] {v.name}: never steady — dropped")
                continue
            retile = _retile_segment_indices(segs, cs.moves)
            if retile:
                crec["retile_segments"] = sorted(retile)
            wins, cut_gaps = _bridge_segment_windows(
                segs, gaps, cs.moves, float(getattr(cfg, "camera_segments_bridge_px", 0.0)))
            self._seg_windows = dict(enumerate(wins))
            if len(cut_gaps) != len(gaps):
                crec["bridged_gaps"] = [list(g) for g in gaps if tuple(g) not in cut_gaps]
                print(f"  [cam-segments] {v.name}: small move(s) bridged — slice windows "
                      f"{wins}, cut gaps {cut_gaps}")
            print(f"  [cam-segments] {v.name}: moved mid-match — steady segments {segs}, "
                  f"gaps {gaps}")
            if _is_main_cam(v):
                slices, seg_out = self._segment_main(
                    v, segs, gaps, retile, _returned_segment_indices(segs, cs.moves))
            else:
                if not (getattr(cfg, "corner_per_match_calib", False) and self.match_key
                        and self.event_key):
                    crec["status"] = "not_calibrated"
                    print(f"  [cam-segments] {v.name}: corner_per_match_calib off / no "
                          f"match — not sliced")
                    continue
                if judge is None:
                    judge = _auto_calib_judge()
                slices, seg_out = self._segment_corner(v, segs, gaps, eg_log, judge,
                                                       retile)
            if slices is None:
                crec["status"] = "unsliced"
                continue
            self._camera_gaps[v.name] = cut_gaps
            crec["status"] = "sliced"
            crec["slices"] = seg_out
            i = next(k for k, x in enumerate(self.views) if x is v)
            self.views = self.views[:i] + slices + self.views[i + 1:]
            self._segmented_cameras.add(v.name)
            out[v.name] = seg_out
            if _is_main_cam(v):
                self._main_sliced = True
                self._main_calibration_segments = [
                    {"from_frame": s["from_frame"], "until_frame": s["until_frame"],
                     "version_id": s["version_id"]}
                    for s in seg_out if s["status"] in ("kept", "adopted")]
        self._refresh_camera_centers()
        secs = time.perf_counter() - t0
        record["seconds"] = round(secs, 1)
        self._camera_segments_record = record
        if self.timings is not None:
            self.timings["camera_segments"] = round(secs, 2)
        print(f"  [cam-segments] done in {secs:.1f}s; views: "
              + ", ".join(f"{x.name}[{_view_active_from(x)},{_view_active_until(x)})"
                          for x in self.views))
        return out

    @staticmethod
    def _slice_view(v, k: int, seg, calibration):
        """CameraView slice ``k`` of ``v``'s camera over steady segment ``seg``
        ([f0, f1] inclusive): active on [f0, f1 + 1), intersected with any window
        ``v`` already has (2025 endgame cutoff)."""
        from web.field.view_names import slice_name
        cam = _cam_of(v)
        until = int(seg[1]) + 1
        old_until = _view_active_until(v)
        if old_until is not None:
            until = min(until, old_until)
        frm = int(seg[0])
        old_from = _view_active_from(v)
        if old_from is not None:
            frm = max(frm, old_from)
        return dataclass_replace(v, name=slice_name(cam, k), camera=cam,
                                 active_from_frame=frm, active_until_frame=until,
                                 calibration=calibration)

    def _active_window(self, k: int, seg):
        """Slice k's active window: the steady segment, widened over a bridged
        small-move gap (``_bridge_segment_windows``)."""
        return (getattr(self, "_seg_windows", None) or {}).get(k, seg)

    def _save_segment_version(self, camera: str, cal, seg, last: bool, method_last: str,
                              label_last: str, extra: dict) -> str:
        """Persist one adopted segment calibration. The LAST segment's (the framing
        the next match starts with) is the usual per-match version anchored at this
        match (``method_last``); an earlier segment's is an "auto_segment" version
        (never an epoch: select_epoch skips it; loaded by version id only)."""
        from web.field.match_order import SEGMENT_METHOD
        seg_info = {"match_key": self.match_key, "from_frame": int(seg[0]),
                    "until_frame": int(seg[1]) + 1}
        src = {**extra, "match_key": self.match_key, "segment": seg_info,
               "method": method_last if last else SEGMENT_METHOD}
        label = label_last if last else (
            f"auto segment {seg_info['from_frame']}-{seg_info['until_frame']} "
            f"(camera moved mid-match)")
        return field_store.save_version(self.event_key, camera, cal,
                                        start_match=self.match_key, label=label,
                                        source=_version_source(self.event_key, camera, src))

    def _segment_corner(self, v, segs, gaps, eg_log, judge, retile=frozenset()):
        """Per-segment corner_step for a corner that moved mid-match. Returns
        (slices, per-segment summaries); (None, ...) when the camera has no
        version to check against (left as before)."""
        from web.field import corner_per_match as cpm
        cam = _cam_of(v)
        sel = getattr(self, "_view_selection", None) or {}
        setup = self._corner_epoch_setup(cam, sel)
        if setup is None:
            return None, []
        ccfg = self._corner_step_config(
            detect_motion=False,
            transfer=bool(getattr(self.config, "camera_segments_transfer", True)))
        drop = bool(self.config.corner_drop_on_fail)
        slices, summaries, last_out, last_preview = [], [], None, None
        prev_ref = None   # registration-transfer reference: the last used segment
        n = len(segs)
        # The framing the next match starts with: the last segment that is not
        # behind a broadcast re-tile (``_retile_segment_indices``).
        last_real = max((i for i in range(n) if i not in retile), default=n - 1)
        final_out = final_sum = None
        for k, seg in enumerate(segs):
            if k in retile:
                # check-only: rejected=True makes corner_step keep or drop, never
                # re-solve (so nothing is adopted or saved)
                out = self._run_corner_step(v, SimpleNamespace(**{**vars(setup),
                                                                  "rejected": True}),
                                            seg, ccfg, judge, True)
                if out.status != "kept":
                    out.status = "dropped"
                    out.reason = ("after a broadcast re-tile (moved with the other "
                                  "cameras): the calibration does not hold here and a "
                                  "re-tiled feed is never re-solved — segment dropped")
            else:
                out = self._run_corner_step(v, setup, seg, ccfg, judge, drop,
                                            transfer_ref=prev_ref)
            if eg_log is not None:
                out.metrics = {**(out.metrics or {}),
                               "endgame_cutoff_s": eg_log["cutoff_s"],
                               "endgame_cutoff_method": eg_log["method"]}
            last = k == last_real
            vid = None
            if out.status == "adopted":
                vid = self._save_segment_version(
                    cam, out.calibration, seg, last, "auto_per_match", cpm.LABEL, {
                        "crop": [int(c) for c in v.crop], "auto_tags": out.auto_tags,
                        "manual_tags": out.manual_tags, "metrics": out.metrics,
                        "base_epoch": setup.epoch["version_id"]})
                cal = out.calibration
                if last:
                    sel[cam] = vid
            elif out.status in ("kept", "failed_kept"):
                # as the corner step: a kept corner keeps the view's calibration
                cal = v.calibration
                vid = out.epoch_checked
            else:
                cal = None
            if cal is not None:
                slices.append(self._slice_view(v, k, self._active_window(k, seg), cal))
                if k not in retile:
                    prev_ref = self._segment_transfer_ref(v, k, seg, cal, ccfg)
            aw = self._active_window(k, seg)
            summaries.append({"from_frame": int(aw[0]), "until_frame": int(aw[1]) + 1,
                              "steady": [int(seg[0]), int(seg[1])],
                              "status": out.status, "version_id": vid,
                              "reason": out.reason, "metrics": out.metrics,
                              "seconds": round(out.seconds, 1)})
            print(f"  [cam-segments] {cam} segment {k} {seg[0]}-{seg[1]}: "
                  f"{out.status.upper()} ({out.seconds:.0f}s) — {out.reason}")
            if out.overlay is not None and k <= last_real:
                last_preview = out.overlay
            last_out = out
            if k == last_real:
                final_out, final_sum = out, summaries[-1]
        self._view_selection = sel
        preview = None
        if last_preview is not None:
            try:
                preview = field_store.save_permatch_preview(
                    self.event_key, cam, self.match_key,
                    auto_calibrate.encode_jpeg(last_preview, 85))
            except Exception as e:
                print(f"  [cam-segments] {cam}: preview not saved: {e}")
        # Per-match log: the LAST segment's outcome is the entry's status (the
        # framing the next match starts with); every segment is listed.
        last_out, last_sum = final_out or last_out, final_sum or summaries[-1]
        entry = {"status": "rejected" if setup.rejected else last_out.status,
                 "job_outcome": last_out.status,
                 "version_id": last_sum["version_id"] if last_out.status == "adopted" else None,
                 "epoch_checked": last_out.epoch_checked, "metrics": last_out.metrics,
                 "reason": (f"camera moved mid-match: {n} steady segments, "
                            f"{len(slices)} used; last segment: {last_out.reason}"),
                 "preview": preview,
                 "seconds": round(sum(s["seconds"] for s in summaries), 1),
                 "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "segments": [{k: s[k] for k in ("from_frame", "until_frame", "status",
                                                 "version_id", "reason")}
                              for s in summaries],
                 "gaps": [list(g) for g in gaps]}
        if eg_log is not None:
            entry["endgame_cutoff"] = eg_log
        if setup.rejected:
            prior = setup.prior
            entry["rejected_version"] = prior.get("rejected_version") or prior.get("version_id")
            entry["prev_status"] = prior.get("prev_status")
            entry["rejected_at"] = prior.get("rejected_at")
        field_store.save_permatch_entry(self.event_key, cam, self.match_key, entry)
        self._segment_corner_outcomes[cam] = {
            "status": last_out.status,
            "version_id": last_sum["version_id"] if last_out.status != "dropped" else None,
            "epoch_checked": last_out.epoch_checked, "reason": entry["reason"],
            "metrics": last_out.metrics, "seconds": entry["seconds"],
            "segments": entry["segments"], "gaps": entry["gaps"]}
        if not slices:
            self._camera_segment_warnings.append(
                f"Camera '{cam}' moved mid-match and no steady segment calibrated; "
                f"dropped for this match.")
        return slices, summaries

    def _segment_transfer_ref(self, v, k: int, seg, cal, ccfg) -> dict:
        """Registration-transfer reference for the segment after ``k``: segment k's
        calibration and (lazily) its temporal median, both from THIS match."""
        from web.field import auto_calibrate as _ac
        fps = float(self.video_fps or 30.0)
        video, crop, n = self.video_path, v.crop, ccfg.median_frames
        return {"calibration": cal, "label": f"segment {k} ({seg[0]}-{seg[1]})",
                "image_fn": lambda: _ac.median_frame(video, crop, seg[0] / fps,
                                                     seg[1] / fps, n)}

    def _segment_main(self, v, segs, gaps, retile=frozenset(), returned=frozenset()):
        """Main camera moved mid-match. Segment 0 keeps the job's main calibration
        (validated by the start-of-job drift check). Each later segment:

        - after a move that ``returned`` to the previous framing, or after a
          broadcast re-tile: tag check of the previous segment's calibration on its
          own frames (CALIB_DRIFT_MAX_M, >= CALIB_CHECK_MIN_TAGS tags) -> kept; else
          re-solved (re-tile: dropped, never re-solved);
        - after any other detected move: ``resolve_moved_camera`` on the segment
          window FIRST -> adopted. The main tag check cannot tell a moved main from
          a still one (2-4 far tags; an unmoved 2026cur main scores 0.39-0.86 m, an
          8% zoom 0.31-0.58 m, all under the 0.50 m gate), while the detector's
          whole-background registration measured the move. Only a failed re-solve
          falls back to the tag-check keep, else the segment is dropped (main
          inactive there; corners still feed, the tracker coasts).

        Returns (slices, per-segment summaries)."""
        cam = _cam_of(v)
        fps = float(self.video_fps or 30.0)
        event, mk = self.event_key, self.match_key
        prior = (field_store.load_permatch_log(event, cam).get(mk) or {}) if (event and mk) else {}
        rejected = prior.get("status") == "rejected"
        slices, summaries = [], []
        prev_cal, prev_vid = v.calibration, getattr(self, "_calib_version_id", None)
        n = len(segs)
        last_real = max((i for i in range(n) if i not in retile), default=n - 1)
        for k, seg in enumerate(segs):
            t0 = time.perf_counter()
            metrics: dict = {}
            if k == 0:
                status, cal, vid = "kept", prev_cal, prev_vid
                reason = "first segment: the start-of-job drift check covers it"
            else:
                nchk = max(1, CALIB_CHECK_SAMPLE_FRAMES)
                try:
                    err, ntags = _main_tag_alignment(self.video_path, v, seg, prev_cal,
                                                     self.field_model, nchk)
                except Exception as e:
                    err, ntags = float("inf"), 0
                    print(f"  [cam-segments] main segment {k}: tag check error: {e}")
                metrics = {"check_best_m": (round(float(err), 3)
                                            if np.isfinite(err) else None),
                           "check_tags": int(ntags)}
                holds = ntags >= CALIB_CHECK_MIN_TAGS and err <= CALIB_DRIFT_MAX_M
                hold_reason = (f"previous calibration holds: {err:.2f} m over {ntags} "
                               f"tags (gate {CALIB_DRIFT_MAX_M:.2f} m)")
                resolve_first = k not in retile and k not in returned
                if resolve_first:
                    why = "moved (background registration)"
                    status, cal, vid, reason, m2 = self._resolve_main_segment(
                        v, seg, k == last_real, prev_vid, why, rejected, fps)
                    metrics.update(m2)
                    if cal is None and holds:
                        status, cal, vid = "kept", prev_cal, prev_vid
                        reason = f"{reason}; fallback: {hold_reason}"
                elif holds:
                    status, cal, vid = "kept", prev_cal, prev_vid
                    reason = hold_reason
                else:
                    why = (f"{err:.2f} m off over {ntags} tags" if ntags >= CALIB_CHECK_MIN_TAGS
                           else f"<{CALIB_CHECK_MIN_TAGS} tags to check")
                    if k in retile:
                        status, cal, vid = "dropped", None, None
                        reason = (f"after a broadcast re-tile ({why}): a re-tiled feed is "
                                  f"never re-solved")
                    else:
                        status, cal, vid, reason, m2 = self._resolve_main_segment(
                            v, seg, k == last_real, prev_vid, why, rejected, fps)
                        metrics.update(m2)
            if cal is not None:
                slices.append(self._slice_view(v, k, self._active_window(k, seg), cal))
                prev_cal, prev_vid = cal, vid
            else:
                self._camera_segment_warnings.append(
                    f"Main camera moved mid-match: frames {seg[0]}-{seg[1]} could not be "
                    f"calibrated ({reason}); main is not used there (corners still feed).")
            secs = time.perf_counter() - t0
            aw = self._active_window(k, seg)
            summaries.append({"from_frame": int(aw[0]), "until_frame": int(aw[1]) + 1,
                              "steady": [int(seg[0]), int(seg[1])],
                              "status": status, "version_id": vid, "reason": reason,
                              "metrics": metrics, "seconds": round(secs, 1)})
            print(f"  [cam-segments] main segment {k} {seg[0]}-{seg[1]}: {status.upper()} "
                  f"({secs:.0f}s) — {reason}")
        if event and mk and n > 1:
            seg_list = [{k2: s[k2] for k2 in ("from_frame", "until_frame", "status",
                                              "version_id", "reason")} for s in summaries]
            gaps = [list(g) for g in gaps]
            if getattr(self, "_calib_move_warning", None) and prior:
                # This job's start-of-job auto-on-move entry: keep it, add segments.
                field_store.update_permatch_entry(event, cam, mk, segments=seg_list,
                                                  gaps=gaps)
            else:
                last = summaries[-1]
                field_store.save_permatch_entry(event, cam, mk, {
                    "status": "rejected" if rejected else last["status"],
                    "job_outcome": last["status"],
                    "version_id": last["version_id"] if last["status"] == "adopted" else None,
                    "epoch_checked": getattr(self, "_calib_version_id", None),
                    "metrics": last["metrics"],
                    "reason": (f"camera moved mid-match: {n} steady segments, "
                               f"{len(slices)} used; last segment: {last['reason']}"),
                    "preview": None, "seconds": round(sum(s["seconds"] for s in summaries), 1),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "segments": seg_list, "gaps": gaps,
                    **({"rejected_version": prior.get("rejected_version")
                        or prior.get("version_id"),
                        "prev_status": prior.get("prev_status"),
                        "rejected_at": prior.get("rejected_at")} if rejected else {})})
        return slices, summaries

    def _resolve_main_segment(self, v, seg, last: bool, base_vid, why: str,
                              rejected: bool, fps: float):
        """``resolve_moved_camera`` on one main segment's window. Returns (status,
        calibration or None, version_id, reason, metrics)."""
        cam = _cam_of(v)
        if rejected:
            return ("dropped", None, None, f"{why}; this match's automatic recalibration "
                    f"was rejected by the operator", {})
        if not (self.event_key and self.match_key):
            return "dropped", None, None, f"{why}; no event/match to calibrate", {}
        window = (seg[0] / fps, seg[1] / fps)
        acfg = dataclass_replace(_auto_calib_cfg(cam, self.field_model), window=window)
        res, err = None, None
        try:
            res = auto_calibrate.resolve_moved_camera(
                self.video_path, self.match_key, cam, v.crop, self.field_model,
                field_store.load_versions(self.event_key, cam), acfg,
                masks=list(v.masks or ()), judge=_auto_calib_judge())
        except Exception as e:
            import traceback
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
        rec = res.record if res is not None else {}
        m = rec.get("metrics") or {}
        metrics = {"n_tags": m.get("n_tags"), "rms_px": m.get("rms_px"),
                   "val_best_m": m.get("val_gate_best_m"), "method": rec.get("method")}
        if err is not None or res is None or rec.get("status") != "ready" or res.calibration is None:
            reason = (f"auto-calibration error: {err}" if err is not None
                      else rec.get("reason") or "no result")
            return "dropped", None, None, f"{why}; re-solve failed: {reason}", metrics
        cal = res.calibration
        old = v.calibration
        cal.masks = list(getattr(old, "masks", None) or [])
        cal.robot_track_top_crop = getattr(old, "robot_track_top_crop", 0.0)
        vid = self._save_segment_version(
            cam, cal, seg, last, "auto_on_move", "auto: camera moved mid-match", {
                "crop": [int(c) for c in v.crop], "auto_tags": rec.get("auto_tags") or {},
                "manual_tags": rec.get("manual_tags") or [], "metrics": metrics,
                "base_epoch": base_vid, "attempts": rec.get("attempts") or [],
                "timestamp": rec.get("timestamp")})
        return ("adopted", cal, vid, f"{why}; re-solved on the segment: "
                f"{rec.get('reason') or 'ready'}", metrics)

    def _mirror_event_to_replay(self) -> None:
        """Mirror the most recently appended scoring event into the replay recorder."""
        rec = getattr(self, "_replay", None)
        if rec is None or not self.scoring_events:
            return
        ev = self.scoring_events[-1]
        try:
            rec.add_event({
                "frame_num": ev.frame_num,
                "alliance": ev.alliance,
                "slot": self._slot_label(ev.robot_id),
                "team_number": ev.team_number,
                "confidence": ev.confidence,
                "robot_label": ev.team_number or self._slot_label(ev.robot_id),
            })
        except Exception:
            pass

    @staticmethod
    def _relabel_replay_events(rec, slot_segments: dict) -> int:
        """identity_swap_resolve / identity_segment_resolve: re-stamp each
        recorded replay event's team with its slot's segment label at the
        event's frame (the same label the rebuilt replay rows carry there;
        None when the segment is unassigned). Events were mirrored with the
        live label of the moment. Returns the number of events whose team
        changed.

        A ScoringEvent's ``frame_num`` is the PROCESSED-frame index
        (attribute_score is called with processed_frame_num), while segments
        are in source frames; the recorder appends exactly one replay frame
        per processed frame, so ``rec.frames[index]["frame_num"]`` is the
        event's source frame. An index outside the recording is left alone."""
        from web.field.identity_swap import segment_at
        from web.field.track_evidence import slot_label_to_id
        frames = getattr(rec, "frames", None) or []
        changed = 0
        for ev in getattr(rec, "events", None) or []:
            sid = slot_label_to_id(ev.get("slot"))
            idx = ev.get("frame_num")
            if sid is None or not isinstance(idx, int) or not 0 <= idx < len(frames):
                continue
            src = frames[idx].get("frame_num")
            seg = segment_at(slot_segments.get(sid), src) if src is not None else None
            if seg is None:
                continue
            team = seg["team_number"]
            if ev.get("team_number") != team:
                changed += 1
            ev["team_number"] = team
            ev["robot_label"] = team or ev.get("slot")
        return changed

    def _window_label_session(self):
        """A JevSession used only by the window-label stage. Not the job's
        reader session: that one is a Clef session when team_reader is not
        jev, and its usage was already folded into the timings."""
        cfg = getattr(self, "config", None)
        return jev_reader.JevSession(getattr(cfg, "jev_model", None) or jev_reader.DEFAULT_MODEL,
                                     timeout_s=30.0, retries=1)

    def _replay_provenance(self) -> dict:
        """Replay-summary fields the offline tools read (event-lineup spec
        section 5b): the job's non-default knobs, whether the user stopped
        it, and the main calibration version it ran with."""
        cfg = getattr(self, "config", None)
        try:
            config = dict(cfg.non_defaults()) if cfg is not None else {}
        except Exception:
            config = {}
        # Knobs the offline tools key on are recorded even at their default:
        # a missing key would otherwise be read with whatever the default is
        # when the replay is READ (window_labels flipped ON Nov 11).
        for k in _PROVENANCE_KNOBS:
            if cfg is not None and k not in config and hasattr(cfg, k):
                config[k] = getattr(cfg, k)
        out = {"config": config, "stopped": bool(getattr(self, "_stopped", False)),
               "calibration_version": getattr(self, "_calib_version_id", None)}
        corners = getattr(self, "_corner_calib_outcomes", None)
        if corners:          # per-match corner step outcome (kept / adopted / dropped)
            out["corner_calibration"] = corners
        eg = getattr(self, "endgame_cutoff", None)
        if eg:               # endgame_layout_switch season: corners end here
            out["endgame_cutoff"] = dict(eg)
        bz = getattr(self, "_blind_zone_record", None)
        if bz:               # blind_zone_coast: the camera blind zone(s) used
            out["blind_zone"] = bz
        cs = getattr(self, "_camera_segments_record", None)
        if cs:               # camera_segments: per-camera steady segments / slices
            out["camera_segments"] = cs
        return out

    def _new_replay_recorder(self) -> ReplayRecorder:
        """hud_post_render on: metadata-only recorder + draw list (the video is
        rendered after finalize). Off: today's live-encoding recorder."""
        self._replay_draw_list = bool(getattr(self.config, "hud_post_render", False))
        return ReplayRecorder(record_video=not self._replay_draw_list)

    def _hud_static(self) -> dict:
        """What the HUD renderer needs that does not change per frame
        (meta.summary.hud_static, HUD post-render spec section 3)."""
        cfg = getattr(self, "config", None)
        return {
            "flags": hud_draw.flags_to_dict(_live_hud_flags()),
            "ocr_regions": {k: [int(v) for v in r] for k, r in (self.ocr_regions or {}).items()},
            "field_wireframe_overlay": bool(getattr(cfg, "field_wireframe_overlay", False)
                                            and self.calib is not None
                                            and self.field_model is not None),
            "overhead_height": int(self.overhead_height),
            # One entry per physical corner camera (camera_segments slices share
            # their camera's crop/masks): the first slice of each.
            "views": [{"name": _cam_of(v), "crop": [int(c) for c in v.crop],
                       "masks": [[int(c) for c in m] for m in v.masks]}
                      for v in self.views
                      if not _is_main_cam(v)
                      and v is next(x for x in self.views if _cam_of(x) == _cam_of(v))],
            "panel_max_width": hud_draw.PANEL_MAX_WIDTH,
            "reference_paths": list(self._radar_reference_paths),
            "event_key": self.event_key,
            "camera": self.camera,
            "calibration_version": getattr(self, "_calib_version_id", None),
            "field_season": getattr(self.calib, "field_season", None),
            # camera_segments (absent otherwise, so old replays are unchanged):
            # the main framing per steady segment, and each camera's moving gaps.
            **({"calibration_segments": list(self._main_calibration_segments)}
               if getattr(self, "_main_calibration_segments", None) else {}),
            **({"camera_gaps": {c: [[int(a), int(b)] for a, b in g]
                                for c, g in self._camera_gaps.items() if g}}
               if any((getattr(self, "_camera_gaps", None) or {}).values()) else {}),
        }

    # window_labels aborts that mean "nothing to label", not a failure.
    _WINDOW_LABELS_QUIET_ABORTS = ("no windows", "no roster")

    async def _warn_window_labels_abort(self, reason: str) -> None:
        """An aborted window_labels stage leaves the tracking pass's labels in
        the replay, yet the job still ends "completed" (Dec 5: a CUDA OOM
        dropped labelled coverage 71% -> 59% with nothing but a stdout line).
        Raise it as a degradation warning. Never raises: the stage must not
        fail a finished job."""
        if reason.startswith(self._WINDOW_LABELS_QUIET_ABORTS):
            return
        msg = (f"window labels aborted, team labels kept from the tracking pass "
               f"({_clip_reason(reason)})")
        if _is_gpu_oom(reason):
            msg += ("; the GPU ran out of memory: close GPU-heavy apps "
                    "(browser, games) and re-run this match")
        try:
            await self._warn_degraded("window_labels", msg)
        except Exception as e:
            print(f"[window-labels] could not raise the warning: {type(e).__name__}: {e}")

    async def _apply_window_labels(self, rec, summary: dict, timings: dict) -> None:
        """window_labels knob: relabel the finished replay from Jev reads on
        short track windows (web/field/window_labels.py). Runs only for a
        completed job. On success it rewrites ``rec.frames`` team labels,
        re-stamps ``rec.events``, sets ``self._window_segments`` for the
        segments table and stores the digit calls it used in
        ``summary["window_labels_digit_calls"]``. On any abort or error the
        replay is left exactly as it was. Usage goes to
        ``summary["window_labels"]`` and ``timings["window_labels.*"]`` (the
        reader usage summary has already run by now).

        event_lineup knob (needs window_labels): borrowed lineup rows are
        fetched from the event anchor store (namespace "live") before the
        stage runs, and this match's anchors replace its rows there after the
        labels are applied. A failed fetch or write is logged, recorded in
        the stats and never fails the stage."""
        from web.field import event_anchors as ea
        cfg = getattr(self, "config", None)
        self._window_segments = None
        event_on = bool(getattr(cfg, "event_lineup", False))
        if not getattr(cfg, "window_labels", False):
            if event_on:
                print("[event-lineup] needs window_labels, which is off: "
                      "no borrowing, no anchors written")
            return
        if getattr(self, "status", None) != "completed":
            return
        if getattr(self, "_stopped", False):     # user STOP: "completed" on a partial match
            return
        from web.field import window_labels as wl
        import zlib
        t0 = time.perf_counter()
        stats = {"aborted": None}
        red = [str(t) for t in getattr(self, "match_red_teams", [])]
        blue = [str(t) for t in getattr(self, "match_blue_teams", [])]
        event_key = getattr(self, "event_key", None)
        match_key = getattr(self, "match_key", None)
        borrowed, fetch_error = {}, None
        written = {ea.KIND_DIGITS: 0, ea.KIND_ELIM: 0}
        if event_on and not (event_key and match_key):
            fetch_error = "no event_key or match_key"
        elif event_on:
            try:
                borrowed = await database.fetch_event_anchors(ea.LIVE, event_key, red + blue,
                                                              match_key)
            except Exception as e:
                fetch_error = f"{type(e).__name__}: {e}"
                print(f"[event-lineup] borrow fetch failed, no borrowed rows: {fetch_error}")
        try:
            view = self._bumper_colour_main_view()
            cal = getattr(self, "calib", None)
            if view is None or cal is None or not getattr(self, "video_path", None):
                raise wl.StageAbort("no main calibration or source video")
            from web import judge_lifecycle
            if judge_lifecycle.is_local_jev_url():
                try:
                    import gc
                    import torch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                await judge_lifecycle.ensure_started(should_stop=lambda: getattr(self, "_stopped", False))
            params = wl.Params(
                fps=float(getattr(self, "video_fps", 0) or 0),
                red=red,
                blue=blue,
                view=tuple(view.crop),
                ground_center_offset_m=float(getattr(cfg, "ground_center_offset_m", 0.0) or 0.0),
                lineup_min_p=float(getattr(cfg, "window_labels_lineup_min_p", 0.8)),
                deinterlace=bool(getattr(cfg, "window_labels_deinterlace", False)),
                fill_runs=bool(getattr(cfg, "window_labels_fill", False)),
                fill_stop_slack_frames=self._scale_frames(wl.FILL_STOP_SLACK_FRAMES),
                eliminate=bool(getattr(cfg, "window_labels_eliminate", False)),
                rows_alliance_only=bool(getattr(cfg, "window_labels_alliance_rows", False)),
                reader=str(getattr(cfg, "window_labels_reader", "jev") or "jev"),
                deadline=time.monotonic() + wl.STAGE_TIMEOUT_S,
                seed=zlib.crc32(str(getattr(self, "job_id", "")).encode()),
                model_key=getattr(cfg, "jev_model", None) or jev_reader.DEFAULT_MODEL,
                event_lineup=event_on,
                borrowed=borrowed,
                this_colors={**{t: "red" for t in red}, **{t: "blue" for t in blue}})
            try:
                # camera_segments split main: the main calibration by frame
                # (None in a main gap -> that sample is skipped).
                stage_cal = (self._main_calib_at if getattr(self, "_main_sliced", False)
                             else cal)
                result = await asyncio.to_thread(
                    wl.run_window_labels, rec.frames, str(self.video_path), stage_cal,
                    self._window_label_session(), params)
            except asyncio.CancelledError:
                # The worker thread outlives the cancelled await; it checks
                # params.deadline cooperatively, so stop it from paying for
                # more reader calls. Not an Exception: re-raised untouched.
                params.cancelled = True
                params.deadline = 0.0
                raise
            stats = dict(result["stats"])
            if result["aborted"] is None:
                # Snapshot the fields the writes touch, so a failure part-way
                # through leaves the replay exactly as it was.
                events = getattr(rec, "events", None) or []
                row_keys, ev_keys = ("team_number", "confirmed", "alliance"), ("team_number", "robot_label")
                row_snap = [[{k: r[k] for k in row_keys if k in r} for r in f.get("robots") or []]
                            for f in rec.frames]
                ev_snap = [{k: ev[k] for k in ev_keys if k in ev} for ev in events]
                try:
                    wl.apply_labels(
                        rec.frames, result["labels"],
                        roster_alliance={**{t: "red" for t in red}, **{t: "blue" for t in blue}},
                    )
                    wl.restamp_events(rec.frames, events)
                except Exception:
                    for f, rows in zip(rec.frames, row_snap):
                        for r, old in zip(f.get("robots") or [], rows):
                            for k in row_keys:
                                r.pop(k, None)
                            r.update(old)
                    for ev, old in zip(events, ev_snap):
                        for k in ev_keys:
                            ev.pop(k, None)
                        ev.update(old)
                    raise
                self._window_segments = result["segments"]
                # Digit-call cache for the offline tools (spec section 5),
                # knob on or off.
                # wide_p is rebuilt from calls on load: don't double meta.json with it
                summary["window_labels_digit_calls"] = {
                    k: v for k, v in (result.get("digit_calls") or {}).items() if k != "wide_p"
                } or None
                if event_on and event_key and match_key:
                    anchors = list(result.get("anchors_out") or [])
                    try:
                        await database.replace_event_anchors(
                            ea.LIVE, event_key, match_key, anchors,
                            replay_id=getattr(self, "job_id", None))
                        for a in anchors:
                            written[a.kind] = written.get(a.kind, 0) + 1
                    except Exception as e:
                        print(f"[event-lineup] anchor write failed, labels kept: "
                              f"{type(e).__name__}: {e}")
        except Exception as e:
            stats["aborted"] = (str(e) if isinstance(e, wl.StageAbort)
                                else f"error: {type(e).__name__}: {e}")
        if event_on:
            stats.update(anchors_written=written[ea.KIND_DIGITS],
                         elim_anchors_written=written[ea.KIND_ELIM],
                         borrow_fetch_error=fetch_error)
        stats["seconds"] = round(time.perf_counter() - t0, 2)
        summary["window_labels"] = stats
        for k in ("requests", "input_tokens", "cost_cents", "seconds", "digit_named",
                  "lineup_named", "unlabelled", "fill_frames", "fill_windows",
                  "elim_frames", "elim_chains"):
            if isinstance(stats.get(k), (int, float)):
                timings[f"window_labels.{k}"] = stats[k]
        for k in ("windows_s1", "windows_jev", "jev_digit_calls", "bumper_found", "samples"):
            v = (stats.get("student") or {}).get(k)
            if isinstance(v, (int, float)):
                timings[f"window_labels.student.{k}"] = v
        if stats.get("aborted"):
            timings["window_labels.aborted"] = 1
            print(f"[window-labels] aborted, labels unchanged: {stats['aborted']}")
            await self._warn_window_labels_abort(str(stats["aborted"]))
        else:
            print(f"[window-labels] {stats.get('windows')} windows: {stats.get('digit_named')} by "
                  f"digits, {stats.get('lineup_named')} by lineup, {stats.get('unlabelled')} "
                  f"unlabelled; {stats.get('requests')} requests, ~{stats.get('cost_cents')}c, "
                  f"{stats['seconds']}s")
            if stats.get("lineup_failed"):
                timings["window_labels.lineup_failed"] = 1
                print(f"[window-labels] WARNING lineup pass failed, digit labels kept: "
                      f"{stats['lineup_failed']}")
            if "fill_frames" in stats:
                print(f"[window-labels] fill: {stats['fill_frames']} slot-frames in "
                      f"{stats.get('fill_windows')} unread windows "
                      f"({stats.get('fill_chains_bridged')} runs bridged)")
            if "elim_frames" in stats:
                print(f"[window-labels] elimination: {stats['elim_frames']} slot-frames in "
                      f"{stats.get('elim_chains')} chains "
                      f"({stats.get('elim_chains_colour_skipped')} chains failed the colour gate)")
            st = stats.get("student")
            if st:
                print(f"[window-labels] reader {st.get('reader')}: S1 named {st.get('windows_s1')} "
                      f"windows, Jev asked for {st.get('windows_jev')} ({st.get('jev_digit_calls')} "
                      f"digit calls); bumper found on {st.get('bumper_found')}/{st.get('samples')} "
                      f"samples" + (f"; FALLBACK to jev: {st['fallback']}" if st.get("fallback")
                                    else ""))
            if event_on:
                print(f"[event-lineup] rows own {stats.get('rows_own')} / borrowed "
                      f"{stats.get('rows_borrowed')} / elim {stats.get('rows_elim')}; anchors "
                      f"written {stats['anchors_written']} + {stats['elim_anchors_written']} elim"
                      + (f"; fetch error: {fetch_error}" if fetch_error else ""))

    def _apply_label_fill(self, rec, summary: dict) -> None:
        """label_fill knob: the final naming pass (web/field/label_fill.py)
        over the finished replay's labels, after window labels. Runs only for
        a completed, unstopped job. Names unnamed ``rec.frames`` rows
        (unconfirmed), re-stamps the ``rec.events`` on filled rows, writes the
        fills into the identity segment rows the finalize step will store
        (``_window_segments`` when window labels made them, else
        ``_slot_segments``) and records its stats in ``summary["label_fill"]``.
        On any error the frames, events and segments are left exactly as they
        were and ``summary["label_fill"]`` carries the error."""
        from web.field import label_fill as lf
        mode = str(getattr(getattr(self, "config", None), "label_fill", "off") or "off")
        if mode == "off":
            return
        if getattr(self, "status", None) != "completed":
            return
        if getattr(self, "_stopped", False):     # user STOP: "completed" on a partial match
            return
        t0 = time.perf_counter()
        attr = ("_window_segments" if getattr(self, "_window_segments", None)
                else "_slot_segments")
        # Snapshot the fields the pass writes, so a failure part-way through
        # leaves the replay exactly as it was.
        events = getattr(rec, "events", None) or []
        row_keys, ev_keys = ("team_number", "confirmed"), ("team_number", "robot_label")
        row_snap = [[{k: r[k] for k in row_keys if k in r} for r in f.get("robots") or []]
                    for f in rec.frames]
        ev_snap = [{k: ev[k] for k in ev_keys if k in ev} for ev in events]
        try:
            fills, stats = lf.apply_label_fill(rec.frames, mode)
            stats["events_restamped"] = lf.restamp_filled_events(rec.frames, events, fills)
            segs = getattr(self, attr, None)
            patched = (lf.patch_segments(segs, rec.frames, fills, lf.SOURCE[mode])
                       if segs and fills else None)
        except Exception as e:
            for f, rows in zip(rec.frames, row_snap):
                for r, old in zip(f.get("robots") or [], rows):
                    for k in row_keys:
                        r.pop(k, None)
                    r.update(old)
            for ev, old in zip(events, ev_snap):
                for k in ev_keys:
                    ev.pop(k, None)
                ev.update(old)
            err = f"{type(e).__name__}: {e}"
            summary["label_fill"] = {"mode": mode, "error": err}
            print(f"[label-fill] {mode} failed, labels unchanged: {err}")
            return
        if patched is not None:
            setattr(self, attr, patched)
            stats["segment_rows"] = attr.lstrip("_")
            stats["segment_rows_filled"] = sum(
                1 for rows in patched.values() for r in rows if r.get("source") == lf.SOURCE[mode])
        stats["seconds"] = round(time.perf_counter() - t0, 3)
        summary["label_fill"] = stats
        print(f"[label-fill] {mode}: named {stats['filled_robot_frames']} of "
              f"{stats['unnamed_robot_frames']} unnamed robot-frames on {stats['filled_frames']} "
              f"frames ({stats['runs']} runs), {stats['events_restamped']} events re-stamped, "
              f"{stats.get('segment_rows_filled', 0)} segment rows, {stats['seconds']}s")

    async def _apply_announcer(self, status: str, summary: dict, timings: dict) -> None:
        """announcer knob: transcribe the match video's announcer audio on the
        local FRC Judge and save the per-team notes as
        data/announcer/{event}/{match}.json (web/announcer.py). Runs at
        finalize after window labels; counts go to ``summary["announcer"]``
        and the wall time to ``timings["announcer"]``. Skipped (one log line)
        for an incomplete or stopped job, missing keys, a non-local judge, a
        video without audio or an empty roster. Never raises: a failure is a
        degradation warning."""
        try:
            if not bool(getattr(self.config, "announcer", True)):
                return
            why = None
            if status != "complete":
                why = f"status {status}"
            elif getattr(self, "_stopped", False):
                why = "job stopped"
            elif not getattr(self, "event_key", None) or not getattr(self, "match_key", None):
                why = "no event_key or match_key"
            if why:
                print(f"[announcer] skipped: {why}")
                return
            from web import announcer, judge_lifecycle
            if not judge_lifecycle.is_local_jev_url():
                print("[announcer] skipped: the FRC Judge is not local "
                      "(use scripts/announcer_backfill.py)")
                return
            media = getattr(self, "video_path", None)
            if not media or not await asyncio.to_thread(announcer.has_audio_stream, media):
                print("[announcer] skipped: no audio stream in the source video")
                return
            names = {num: t.get("name")
                     for num, t in ((current_event or {}).get("teams") or {}).items()
                     if isinstance(t, dict)}
            roster = announcer.build_roster(getattr(self, "match_red_teams", None) or [],
                                            getattr(self, "match_blue_teams", None) or [],
                                            names)
            if not roster:
                print("[announcer] skipped: no match roster")
                return
            t0 = time.perf_counter()
            try:
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"  [announcer] cache release failed: {e}")
            ok = await judge_lifecycle.ensure_started(
                should_stop=lambda: getattr(self, "_stopped", False))
            if not ok:
                await self._warn_degraded(
                    "announcer", "announcer transcript skipped: the local FRC Judge did not start")
                return
            doc = await asyncio.to_thread(
                announcer.run_for_match, str(media), roster,
                event_key=self.event_key, match_key=self.match_key,
                base_url=announcer.judge_base_url())
            path = await asyncio.to_thread(announcer.save_doc, doc)
            timing = doc.get("timing") or {}
            summary["announcer"] = {
                "path": str(path),
                "n_words": len(doc.get("words") or []),
                "n_events": len(doc.get("events") or []),
                "asr_s": timing.get("asr_s"),
                "llm_s": timing.get("llm_s"),
            }
            timings["announcer"] = round(time.perf_counter() - t0, 2)
            n_matched = sum(1 for e in doc.get("events") or [] if e.get("matched"))
            print(f"[announcer] {summary['announcer']['n_words']} words, "
                  f"{summary['announcer']['n_events']} notes ({n_matched} matched) "
                  f"in {timings['announcer']}s -> {path}")
        except Exception as e:
            try:
                await self._warn_degraded(
                    "announcer", f"announcer transcript failed: {type(e).__name__}: {e}")
            except Exception as e2:
                print(f"[announcer] failed ({type(e).__name__}: {e}); "
                      f"could not raise the warning: {e2}")

    def _apply_track_verdicts(self) -> None:
        """Slice 2: after the whole match is processed, classify each track from the
        accumulated evidence and retroactively drop human/static-track rows from the
        recorded replay frames (refs / parked structures stop appearing as robots).
        Pruning only; does not re-bind slots (that is slice 3)."""
        from web.field.track_evidence import (
            DISPLACEMENT_WINDOW, prune_replay_frames, track_verdicts)
        rec = getattr(self, "_replay", None)
        if rec is None or not getattr(self, "_match_evidence", None):
            return
        verdicts = track_verdicts(
            self._match_evidence,
            displacement_window=self._scale_frames(DISPLACEMENT_WINDOW))
        rec.frames = prune_replay_frames(rec.frames, self._binding_log, verdicts)
        try:
            self.identity_diagnostics.gauge(
                "track_verdicts",
                {str(k): list(verdicts.values()).count(k)
                 for k in ("robot", "human", "static")})
        except Exception:
            pass

    def _reresolve_replay_frames(self) -> None:
        """Slice 3b: rebuild replay frames keyed by stable slot_id (identity_id churns
        — hundreds per match). Per-slot verdict excludes ref/static slots; retroactive
        team per slot. Slot-churn correction is the stitcher's job. Guarded fallback."""
        from web.field.track_evidence import (
            DISPLACEMENT_WINDOW, classify_track, reresolve_frames_by_slot, slot_evidence)
        rec = getattr(self, "_replay", None)
        if rec is None or not getattr(self, "_identity_log", None):
            return self._apply_track_verdicts()
        sev = slot_evidence(self._identity_log)
        # Displacement median window: 5 samples (1 s) at 5 fps -> track fps.
        _disp_win = self._scale_frames(DISPLACEMENT_WINDOW)
        slot_verdicts = {sid: classify_track(te, displacement_window=_disp_win)
                         for sid, te in sev.items()}
        dropped = {}
        fps = getattr(self, "video_fps", None)
        if SEGMENT_RESOLVE_ENABLED and fps:
            # Without a real fps we can't turn frame gaps into seconds, so skip
            # per-segment resolution rather than split on bad time data.
            from web.field.track_segments import slot_dropped_ranges
            dropped = slot_dropped_ranges(self._identity_log, fps,
                                          displacement_window=_disp_win)
        assignments = self._canonical_identity_slots()        # {slot_id: identity_id}
        slot_meta = {}
        for slot_id, iid in assignments.items():
            robot = self.robot_tracks.get(iid)
            slot_meta[slot_id] = {
                "team_number": self._get_display_team_number(robot) if robot is not None else None,
                "confirmed": bool(robot and robot.team_number_confirmed),
                "alliance": self._slot_alliance(slot_id),
            }
        cfg = getattr(self, "config", None)
        swap_on = bool(getattr(cfg, "identity_swap_resolve", False))
        seg_on = bool(getattr(cfg, "identity_segment_resolve", False))
        if swap_on and not getattr(cfg, "global_identity_resolve", False):
            print("  [swap-resolve] skipped: requires global_identity_resolve")
        if seg_on and not getattr(cfg, "global_identity_resolve", False):
            print("  [segment-resolve] skipped: requires global_identity_resolve")
        if getattr(getattr(self, "config", None), "global_identity_resolve", False):
            # Whole-match per-slot labels (default ON): every identity that ever
            # held a slot contributes its reads at the read's own frame, so the
            # final label no longer depends on the slot's LAST identity (qm11
            # 80a1cd4c: 5/6 final identities had no votes -> NULL stamped into
            # every frame). Rewrites slot_meta before the per-slot rebuild
            # consumes it. A resolve failure must never kill finalize — fall
            # back to the greedy slot_meta built above.
            try:
                from web.field.identity_resolve import (
                    resolve_slot_labels, vlm_read_rows_from_jsonl)
                # 1. Raw VLM reads from this job's diagnostics JSONL. None if
                #    absent/empty -> the evidence builder falls back to votes.
                diag_path = UPLOAD_DIR / f"diagnostic_{self.job_id}.jsonl"
                rows = (vlm_read_rows_from_jsonl(diag_path.read_text().splitlines())
                        if diag_path.exists() else [])
                floor = float(getattr(cfg, "clef_min_evidence_conf", 0.0) or 0.0)
                if floor > 0.0 and rows:
                    # Clef evidence floor (default OFF): weak team reads stop
                    # being slot evidence for every finalize resolver below.
                    from web.field.identity_resolve import apply_evidence_floor
                    rows, n_floor = apply_evidence_floor(rows, min_conf=floor)
                    print(f"  [clef-floor] ignoring {n_floor} team read(s) with "
                          f"p(team) < {floor:g} as slot evidence")
                vlm_rows = rows or None
                # 2. team_ocr_votes fallback source, keyed by slot via the same
                #    assignments used to build slot_meta.
                votes_by_slot = {
                    sid: {str(k): float(v) for k, v in
                          (self.robot_tracks[iid].team_ocr_votes or {}).items()}
                    for sid, iid in assignments.items() if self.robot_tracks.get(iid)}
                # 3. Gallery affinity per slot (skip if gallery disabled/absent).
                gallery_by_slot = {}
                if self.gallery is not None:
                    for sid, iid in assignments.items():
                        robot = self.robot_tracks.get(iid)
                        emb = getattr(robot, "appearance_embedding", None) if robot else None
                        if emb is None:
                            continue
                        ranked = self.gallery.query(emb, self._slot_alliance(sid))
                        gallery_by_slot[sid] = {str(team): float(sim) for team, sim, *_ in ranked}
                # 4. Rosters (already str in match_blue_teams/match_red_teams).
                blue = [str(t) for t in (self.match_blue_teams or [])]
                red = [str(t) for t in (self.match_red_teams or [])]
                greedy_meta = slot_meta
                res = resolve_slot_labels(
                    vlm_rows, self._identity_log, votes_by_slot, gallery_by_slot,
                    self._slot_alliance, blue, red, slot_meta)
                new_meta, changes, gstats = res["slot_meta"], res["changes"], res["stats"]
                slot_meta = new_meta
                self._final_slot_meta = {sid: dict(m) for sid, m in new_meta.items()}
                self._slot_label_scores = {sid: dict(sc) for sid, sc in res["scores"].items()}
                for ch in changes:
                    iid = assignments.get(ch["slot_id"])
                    if iid is not None:
                        self._slot_source[iid] = "global_resolve"
                        # Propagate the resolved team + confirmed to the DB write
                        # (match_robot_identity) so it matches the replay
                        # overlay; the live robot.team_number is deliberately
                        # left untouched.
                        self._resolved_team_by_slot[iid] = ch["new_team"]
                        self._resolved_confirmed_by_slot[iid] = bool(
                            new_meta[ch["slot_id"]]["confirmed"])
                    print(f"  [global-resolve] {self._slot_label(ch['slot_id'])} "
                          f"{ch['old_team']}->{ch['new_team']} score={ch['score']:.2f} "
                          f"margin={ch['margin']:.2f}"
                          + (f" ({ch['reason']})" if ch.get("reason") else ""))
                final = " ".join(
                    f"{self._slot_label(sid)}={new_meta.get(sid, {}).get('team_number')}"
                    for sid in range(6))
                contested = ",".join(self._slot_label(sid) for sid in gstats["contested"])
                print(f"  [global-resolve] {len(changes)} slot(s) changed; "
                      f"reads_used={gstats['reads_used']} "
                      f"dropped_misattr={gstats['reads_dropped_misattributed']} "
                      f"fallback={gstats['fallback_used']} "
                      f"contested=[{contested}] final: {final}")
                if swap_on and seg_on:
                    print("  [swap-resolve] skipped: identity_segment_resolve wins")
                if swap_on and not seg_on:
                    # Swap-aware time-varying labels (default OFF): same inputs
                    # and the same pre-resolve slot_meta as the whole-match
                    # resolve, so with no swap found every slot is ONE segment
                    # carrying exactly the label above. Own guard: a failure
                    # keeps the whole-match labels.
                    try:
                        from web.field.identity_swap import (
                            DEFAULT_FPS, SwapParams, format_swap_summary,
                            resolve_slot_segments)
                        params = SwapParams(
                            swap_lambda=float(getattr(cfg, "identity_swap_lambda", 3.0)),
                            prox_m=float(getattr(cfg, "identity_swap_prox_m", 1.5)),
                            fps=float(getattr(self, "video_fps", 0) or DEFAULT_FPS))
                        sres = resolve_slot_segments(
                            vlm_rows, self._identity_log, votes_by_slot, gallery_by_slot,
                            self._slot_alliance, blue, red, greedy_meta, params=params)
                        self._slot_segments = sres["segments"]
                        print(f"  {format_swap_summary(sres, self._slot_label)}")
                    except Exception as e:
                        self._slot_segments = None
                        print(f"  [swap-resolve] failed, keeping whole-match labels: {e}")
                if seg_on:
                    # Segment-level labels (default OFF; wins over swap):
                    # each slot cut at its exact live discontinuities (+ presence
                    # gaps/steps), segments labelled by their own reads, unread
                    # ones stitched along feasible links with team exclusivity.
                    # Own guard: a failure keeps the whole-match labels.
                    try:
                        from web.field.identity_segments import (
                            DEFAULT_FPS as SEG_FPS, SegmentParams,
                            format_segment_summary, resolve_segment_labels)
                        gres = resolve_segment_labels(
                            vlm_rows, self._identity_log, blue, red,
                            boundary_rows=getattr(self, "_slot_boundaries", None) or [],
                            params=SegmentParams(
                                fps=float(getattr(self, "video_fps", 0) or SEG_FPS),
                                # common replay frames (analysis rate, 5-fps
                                # reference) -> tracking fps
                                min_overlap_frames=self._scale_frames(
                                    SegmentParams.min_overlap_frames)),
                            grid=[f["frame_num"] for f in rec.frames])
                        self._slot_segments = gres["segments"]
                        print(f"  {format_segment_summary(gres, self._slot_label)}")
                    except Exception as e:
                        self._slot_segments = None
                        print(f"  [segment-resolve] failed, keeping whole-match labels: {e}")
            except Exception as e:
                print(f"  [global-resolve] failed, keeping greedy slot_meta: {e}")
        frame_nums = [f["frame_num"] for f in rec.frames]
        orig_rows = sum(len(f.get("robots", [])) for f in rec.frames)
        slot_segments = getattr(self, "_slot_segments", None)
        if slot_segments:
            rebuilt = reresolve_frames_by_slot(self._identity_log, slot_meta, slot_verdicts,
                                               frame_nums, slot_segments=slot_segments)
            self._relabel_replay_events(rec, slot_segments)
        else:
            rebuilt = reresolve_frames_by_slot(self._identity_log, slot_meta, slot_verdicts,
                                               frame_nums)
        if dropped:
            # Drop phantom / wrong-robot segments (per-segment resolution) from the
            # per-slot rebuild. Rows are keyed by slot label; map back to slot_id.
            from web.field.track_evidence import slot_label_to_id
            for fr in rebuilt:
                fn = fr["frame_num"]
                fr["robots"] = [
                    r for r in fr["robots"]
                    if not any(lo <= fn <= hi
                               for (lo, hi) in dropped.get(slot_label_to_id(r["slot"]), []))
                ]
        rebuilt_rows = sum(len(f["robots"]) for f in rebuilt)
        if rebuilt_rows >= max(1, orig_rows) * RERESOLVE_MIN_KEEP_FRAC:
            orig = {f["frame_num"]: f for f in rec.frames}
            _carry_point_payload(rebuilt, rec.frames)
            rec.frames = [{**orig.get(f["frame_num"], {}), **f} for f in rebuilt]
        else:
            print(f"[backward-confirm] re-resolution kept {rebuilt_rows}/{orig_rows} rows "
                  f"(< {RERESOLVE_MIN_KEEP_FRAC:.0%}); falling back to slice-2 prune")
            self._apply_track_verdicts()
        try:
            self.identity_diagnostics.gauge("reresolve_slot_verdicts",
                {k: list(slot_verdicts.values()).count(k) for k in ("robot", "human", "static")})
        except Exception:
            pass
        if dropped:
            # Apply the same per-segment drops to the auto-path data the Manta
            # comparison consumes, so phantom/alien segments stop corrupting it.
            from web.field.track_segments import filter_paths_by_dropped
            self.autonomous_paths = filter_paths_by_dropped(
                dict(self.autonomous_paths), dropped)

    def _verify_calibration_alignment(self, _allow_auto_move: bool = True) -> bool:
        """Validate self.calib against auto-detected AprilTags in sampled in-match
        frames (main view). Returns True to proceed. On drift, sets self.error +
        self.status='error' + self.needs_calibration and returns False. No tags -> warn
        + proceed. detect_tags must stay on one sequential path.

        calib_auto_on_move (knob, default ON): on drift the camera is first
        auto-calibrated from this match's footage (``_auto_calibrate_moved_main``);
        a solve that validates is adopted as a new version anchored at this match,
        tracking is re-initialised on it and the check runs ONCE more
        (``_allow_auto_move`` False: a second drift aborts without another attempt).
        Off: the old staged pose autofix."""
        if not CALIB_CHECK_ENABLED or self.calib is None:
            return True
        main_view = next((v for v in self.views if v.name == "main"), None)
        if main_view is None or not self.processing_ranges:
            return True
        n = max(1, CALIB_CHECK_SAMPLE_FRAMES)
        best_err, best_n = _main_tag_alignment(self.video_path, main_view,
                                               self.processing_ranges[0], self.calib,
                                               self.field_model, n)
        if best_n < CALIB_CHECK_MIN_TAGS:
            print(f"  [calib] WARNING: could not validate calibration — <{CALIB_CHECK_MIN_TAGS} "
                  f"AprilTags detected across {n} sampled frames; proceeding unvalidated.")
            return True
        # best_err is finite here: the guard above returns when best_n < MIN_TAGS,
        # which is the only case best_err stays inf (no frame ever updated it).
        if best_err > CALIB_DRIFT_MAX_M:
            cfg = getattr(self, "config", None)
            auto_on = bool(getattr(cfg, "calib_auto_on_move", False))
            moved = None
            if auto_on and _allow_auto_move and self.event_key and self.match_key:
                moved = self._auto_calibrate_moved_main(main_view, best_err, best_n)
                if moved["status"] == "adopted":
                    if not self._init_field_tracking():
                        self.status = "error"
                        print(f"  FIELD TRACKING ABORTED: {self.error}")
                        return False
                    self._apply_endgame_corner_cutoff()
                    print(f"  [calib-move] re-initialised tracking on version "
                          f"{self._calib_version_id}; re-checking alignment")
                    if self._verify_calibration_alignment(_allow_auto_move=False):
                        self._calib_move_warning = moved["warning"]
                        return True
                    # The adopted solve fails the job's own check: un-adopt it so the
                    # next job does not inherit it (the abort state is already set).
                    print(f"  [calib-move] adopted version {moved['version_id']} still "
                          f"fails the drift check — un-adopting it")
                    self._unadopt_moved_main(moved)
                    return False
            self.status = "error"
            autofix = None
            if moved is None and auto_on and not _allow_auto_move:
                # the re-check after an auto adoption: no autofix, no second attempt
                moved = {"status": "failed", "reason": (
                    f"the auto-recalibrated version {self._calib_version_id} still reads "
                    f"{best_err:.2f} m off on the drift check")}
            elif moved is None and (CALIB_AUTOFIX_ENABLED and self.match_key
                                    and getattr(self.calib, "mode", None) in ("camera", "pinhole")):
                # Before giving up, try to auto-recover the pose against the fixed lens
                # and STAGE it for approval (never auto-adopted). A staged fix flips the
                # abort message from "recalibrate manually" to "review/approve".
                autofix = self._attempt_autofix(main_view, best_err)
            self.error, self.needs_calibration = self._drift_abort_state(best_err, autofix,
                                                                         moved=moved)
            if self.match_key:
                # Persist the failure so the calibrate page can flag this match
                # in its selector until a new epoch covers it (or a check passes).
                field_store.record_drift(self.event_key, self.camera, self.match_key,
                                         best_err, self._calib_version_id)
            print(f"  FIELD TRACKING ABORTED: {self.error}")
            return False
        if self.match_key:
            field_store.clear_drift(self.event_key, self.camera, self.match_key)
        print(f"  [calib] OK: {best_n} tags align to {best_err:.3f} m (epoch {self._calib_version_id})")
        return True

    def _auto_calibrate_moved_main(self, main_view, best_err: float, best_n: int) -> dict:
        """calib_auto_on_move: the main camera failed the start-of-job drift check —
        calibrate it from THIS match's footage (``auto_calibrate.resolve_moved_camera``:
        pose re-solve on the epoch's lens, then a fresh full solve, then both again
        without low-support tag decodes). Ready -> saved as a new version anchored at
        this match (masks carried over) and logged per match like the corner step
        ("adopted"; reviewable / rejectable on /calibrate). Not ready -> logged
        "failed" with the candidate overlay. A match whose auto version an operator
        rejected is never re-solved ("rejected"). Returns {status: adopted | failed |
        rejected, reason, version_id, metrics, warning, base_epoch}."""
        t0 = time.perf_counter()
        event, cam, mk = self.event_key, self.camera, self.match_key
        base_epoch = self._calib_version_id
        prior = field_store.load_permatch_log(event, cam).get(mk) or {}
        if prior.get("status") == "rejected":
            print(f"  [calib-move] {cam} {mk}: drift {best_err:.2f} m but this match's "
                  f"auto-recalibration was rejected by the operator — manual calibration")
            return {"status": "rejected", "base_epoch": base_epoch, "version_id": None,
                    "warning": None,
                    "reason": "this match's automatic recalibration was rejected by the "
                              "operator"}
        fps = float(getattr(self, "video_fps", 0) or 30.0)
        ranges = self.processing_ranges
        window = (ranges[0][0] / fps, ranges[-1][1] / fps)
        # endgame_layout_switch seasons (2025): calibrate on the pre-endgame framing
        # only, like the corner step / event auto-calibration.
        eg = getattr(self, "endgame_cutoff", None)
        if eg is not None and eg.get("cutoff_s") is not None:
            hi = min(window[1], float(eg["cutoff_s"]))
            if hi > window[0]:
                window = (window[0], hi)
        acfg = dataclass_replace(_auto_calib_cfg(cam, self.field_model), window=window)
        versions = field_store.load_versions(event, cam)
        old_cal = self.calib
        print(f"  [calib-move] {cam} {mk}: tags {best_err:.2f} m off over {best_n} tags "
              f"(epoch {base_epoch}) — auto-calibrating from this match "
              f"({window[0]:.0f}-{window[1]:.0f} s)")
        res, err = None, None
        try:
            res = auto_calibrate.resolve_moved_camera(
                self.video_path, mk, cam, main_view.crop, self.field_model, versions, acfg,
                masks=list(main_view.masks or ()), judge=_auto_calib_judge())
        except Exception as e:
            import traceback
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
        seconds = time.perf_counter() - t0
        rec = res.record if res is not None else {}
        m = rec.get("metrics") or {}
        metrics = {"check_best_m": round(float(best_err), 3), "check_tags": int(best_n),
                   "n_tags": m.get("n_tags"), "rms_px": m.get("rms_px"),
                   "val_best_m": m.get("val_gate_best_m"),
                   "val_median_m": m.get("val_median_m"), "val_source": m.get("val_source"),
                   "located_tags": m.get("located_tags") or [],
                   "center_shift_m": m.get("center_shift_m"),
                   "rotation_delta_deg": m.get("rotation_delta_deg"),
                   "method": rec.get("method"),
                   "excluded_tags": rec.get("excluded_tags") or []}
        attempts = rec.get("attempts") or []
        ready = (res is not None and rec.get("status") == "ready"
                 and res.calibration is not None)
        reason = (f"auto-calibration error: {err}" if err is not None
                  else rec.get("reason") or "no result")
        new_vid = None
        if ready:
            cal = res.calibration
            cal.masks = list(getattr(old_cal, "masks", None) or [])
            cal.robot_track_top_crop = getattr(old_cal, "robot_track_top_crop", 0.0)
            new_vid = field_store.save_version(
                event, cam, cal, start_match=mk, label="auto: camera moved",
                source=_version_source(event, cam, {
                    "method": "auto_on_move", "crop": [int(c) for c in main_view.crop],
                    "auto_tags": rec.get("auto_tags") or {},
                    "manual_tags": rec.get("manual_tags") or [],
                    "metrics": metrics, "match_key": mk, "base_epoch": base_epoch,
                    "attempts": attempts, "timestamp": rec.get("timestamp")}))
        preview = None
        if res is not None and res.overlay is not None:
            try:
                preview = field_store.save_permatch_preview(
                    event, cam, mk, auto_calibrate.encode_jpeg(res.overlay, 85))
            except Exception as e:
                print(f"  [calib-move] {cam}: preview not saved: {e}")
        status = "adopted" if ready else "failed"
        entry_reason = (f"camera moved: epoch {base_epoch} {best_err:.2f} m off on {mk}; "
                        + ("auto-recalibrated: " if ready else "auto-calibration failed: ")
                        + reason)
        field_store.save_permatch_entry(event, cam, mk, {
            "status": status, "job_outcome": status, "version_id": new_vid,
            "epoch_checked": base_epoch, "metrics": metrics, "reason": entry_reason,
            "preview": preview, "attempts": attempts, "seconds": round(seconds, 1),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        out = {"status": status, "reason": reason, "version_id": new_vid,
               "metrics": metrics, "base_epoch": base_epoch, "warning": None}
        if ready:
            field_store.clear_drift(event, cam, mk)
            val = metrics["val_best_m"]
            out["warning"] = (
                f"Camera '{cam}' moved before {mk} — auto-recalibrated (version {new_vid}, "
                f"{'n/a' if val is None else f'{val:.2f}'} m over {metrics['n_tags']} tags, "
                f"{rec.get('method')}). Review at /calibrate?match={mk}&camera={cam}")
            print(f"  [calib-move] {cam} {mk}: ADOPTED version {new_vid} ({seconds:.0f}s) — "
                  f"{reason}")
        else:
            print(f"  [calib-move] {cam} {mk}: FAILED ({seconds:.0f}s) — {reason}")
        return out

    def _unadopt_moved_main(self, moved: dict) -> None:
        """An auto-on-move version that failed the job's own re-check: flag it rejected
        (select_epoch ignores it) and mark this match's per-match entry failed."""
        vid = moved.get("version_id")
        if vid:
            field_store.set_version_rejected(self.event_key, self.camera, vid, True)
        e = field_store.load_permatch_log(self.event_key, self.camera).get(self.match_key)
        if e:
            field_store.update_permatch_entry(
                self.event_key, self.camera, self.match_key, status="failed",
                job_outcome="failed", version_id=None, unadopted_version=vid,
                reason=(e.get("reason") or "") + " — but it still failed the job's drift "
                       "check, so it was not used")

    def _attempt_autofix(self, main_view, best_err: float):
        """Re-solve the camera pose against the fixed lens from AprilTags across the
        match and, if it clears the guardrails, STAGE it for human approval. Returns
        the PoseFixResult (passed or not), or None if the solve raised. Never adopts
        the fix — approval happens via /api/calibration/autofix/approve."""
        cfg = PoseFixConfig(min_tags=max(MIN_POSE_TAGS, CALIB_CHECK_MIN_TAGS),
                            drift_max_m=CALIB_DRIFT_MAX_M)
        try:
            result = resolve_pose_from_video(
                str(self.video_path), main_view.crop, self.calib, self.field_model, cfg)
        except Exception as e:
            print(f"  [autofix] pose re-solve errored, falling back to manual: {e}")
            return None
        if result.passed:
            field_store.save_pending_autofix(
                self.event_key, self.camera, self.match_key,
                result.calibration, result.summary(), base_epoch=self._calib_version_id)
            print(f"  [autofix] staged a pose re-solve for approval: {result.reason}")
        else:
            print(f"  [autofix] no safe auto-fix ({result.reason}); manual recalibration needed")
        return result

    def _drift_abort_state(self, best_err: float, autofix, moved: Optional[dict] = None):
        """PURE: build the (error message, needs_calibration dict) for a drift abort.
        ``autofix`` is the PoseFixResult from _attempt_autofix (or None). A passing
        fix routes the operator to review/approve; otherwise to manual recalibration.
        ``moved``: the calib_auto_on_move outcome (``_auto_calibrate_moved_main``)
        when that ran instead — its reason goes into the manual-calibration prompt."""
        calib_url = (f"/calibrate?match={self.match_key}&camera={self.camera}"
                     if self.match_key else "/calibrate")
        needs = {"event": self.event_key, "camera": self.camera,
                 "match_key": self.match_key, "error_m": round(best_err, 3),
                 "epoch": self._calib_version_id}
        head = (f"Calibration drift for '{self.camera}' on {self.match_key or 'this match'}: "
                f"AprilTags are {best_err:.2f} m off (epoch {self._calib_version_id}). ")
        if moved is not None:
            reason = str(moved.get("reason") or "")
            if moved.get("status") == "rejected":
                needs["auto_rejected"] = True
                error = (head + "The automatic recalibration for this match was rejected "
                         f"on the calibration page — calibrate manually at {calib_url} "
                         f"(saved as a new version applying from this match onward).")
            else:
                needs["auto_attempted"] = True
                needs["auto_reason"] = reason
                short = reason if len(reason) <= 400 else reason[:400].rstrip() + "…"
                error = (head + f"The camera likely moved/zoomed and auto-calibration on "
                         f"this match failed: {short} — calibrate manually at {calib_url} "
                         f"(saved as a new version applying from this match onward).")
            return error, needs
        if autofix is not None and autofix.passed:
            needs["autofix_pending"] = True
            needs["autofix_summary"] = autofix.summary()
            error = (head + "An automatic pose re-solve is available for review — "
                     f"approve or reject it at {calib_url}.")
        else:
            if autofix is not None:
                needs["autofix_attempted"] = True
                needs["autofix_reason"] = autofix.reason
            error = (head + f"The camera likely moved/zoomed — recalibrate at {calib_url} "
                     f"(saved as a new version applying from this match onward).")
        return error, needs

    async def process_video(self) -> None:
        """Main video processing pipeline"""
        cap = None
        # A/B provenance: knobs differing from code defaults (env or per-job).
        _nd = self.config.non_defaults()
        print(f"  [config] {_nd if _nd else 'all defaults'}")
        # Point the read path + phase-exclusive lifecycle at this job's selected
        # bumper-reader model (default qwen3-vl-4b = today's behavior). getattr
        # keeps legacy/stub configs without the knob on the incumbent.
        _apply_vlm_model(getattr(self.config, "vlm_model", None))
        # team_reader="clef": build this job's Workers AI session up front so
        # missing credentials surface at job start (one log line + UI warning),
        # not at the first read. vLLM is never started for a clef job.
        if getattr(self, "team_reader", "local") in _CLOUD_READERS:
            _cs = self._get_clef_session()
            if _cs.name == "jev":
                print(f"  [jev] bumper reader: {_cs.model_key} via TypeSafe "
                      f"(concurrency {_cs.concurrency}, min team p {_cs.min_team_prob}, "
                      f"tentative p >= {_cs.tentative_min_p:g}); vLLM not used")
            else:
                print(f"  [clef] bumper reader: {_cs.model_key} via Cloudflare Workers AI "
                      f"(concurrency {_cs.concurrency}, min team p {_cs.min_team_prob}); "
                      "vLLM not used")
            await self._maybe_warn_clef_unavailable()
        # Gate on calibration / loaded event (decision 7). No fallback to the old
        # pixel-space pipeline: if field tracking can't be initialized, end cleanly.
        if not self._init_field_tracking():
            self.status = "error"
            self._open_log_file()
            print(f"ABORTING JOB: {self.error}")
            self._close_log_file()
            await self._send_ws({"type": "error", "error": self.error})
            return
        try:
            self.status = "processing"
            self._open_log_file()
            # Load the per-event appearance gallery AFTER the log file is open so the
            # load line lands in the match log (not just the server console).
            if self.config.gallery_enabled and self.event_key:
                try:
                    roster_teams = list(dict.fromkeys(
                        str(team)
                        for team in (
                            self.match_teams
                            + self.match_blue_teams
                            + self.match_red_teams
                        )
                        if team is not None and str(team)
                    ))
                    rows = (
                        await database.get_previous_gallery_exemplars(
                            self.event_key,
                            self.match_key,
                            teams=roster_teams or None,
                            verified_only=self.config.gallery_verified_only,
                            embed_model=self._embed_model_tag(),
                        )
                        if self.match_key else []
                    )
                    self.gallery = AppearanceGallery.from_rows(
                        rows, dedup_sim=self._gallery_dedup_sim(),
                        max_exemplars=GALLERY_MAX_EXEMPLARS)
                    scope = (
                        f"match teams {roster_teams}"
                        if roster_teams else "all event teams (no match roster)"
                    )
                    trust = (
                        "verified-only" if self.config.gallery_verified_only
                        else "all deposits"
                    )
                    print(
                        f"  Appearance gallery loaded: {len(rows)} exemplars ({trust}) "
                        f"for {self.event_key} before {self.match_key or 'unknown match'}, {scope}"
                    )
                except Exception as e:
                    await self._warn_degraded(
                        "gallery",
                        f"Appearance gallery load failed ({e}); appearance recovery disabled",
                    )
                    self.gallery = None
            # Per-phase processing timers (seconds). `total` is filled at the end.
            self.timings = {}
            # Analysis-loop stage accumulators; folded into timings as
            # "loop.<stage>" keys so every run self-profiles its hot path.
            self._loop_stage_s = defaultdict(float)
            self._proc_t0 = time.perf_counter()

            # Open video
            cap = cv2.VideoCapture(str(self.video_path))
            self.video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.video_fps = cap.get(cv2.CAP_PROP_FPS)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if self.video_fps and self.video_fps > 0:
                self.frame_skip = max(1, int(round(self.video_fps / 10.0)))
                if getattr(self, "_airborne_ball_tracker", None) is not None:
                    eff_hz = self._airborne_ball_tracker.set_video_fps(self.video_fps)
                    self._high_hz_ring = deque(maxlen=self._airborne_ball_tracker.lookback_frames)
                    print(f"  [floor-fuel] airborne ball tracking capped at {eff_hz:.1f} Hz (video FPS = {self.video_fps:.2f})")
            else:
                self.frame_skip = FRAME_SKIP
            print(f"Using dynamic frame_skip = {self.frame_skip} for video FPS = {self.video_fps}")
            self.overhead_height = int(self.video_height * OVERHEAD_CROP_RATIO)
            self.ocr_regions = scale_ocr_regions(self.video_width, self.overhead_height)
            print(f"Video: {self.video_width}x{self.video_height}, overhead: {self.video_width}x{self.overhead_height}")
            print(f"  OCR regions (overhead coords): {self.ocr_regions}")
            print(f"  Using {'custom' if custom_ocr_regions else 'default'} OCR regions")

            scan_t0 = time.perf_counter()
            # The clock scan is a ~minute-long synchronous decode+OCR loop. Run it
            # OFF the event loop (asyncio.to_thread) — running it inline blocks the
            # loop long enough that uvicorn can't service the WebSocket keepalive,
            # so the browser drops the connection ("connection error" in the UI)
            # even though the job keeps running. Tell the client what's happening
            # first, since no progress streams during the scan.
            await self._send_ws({
                "type": "status", "status": "processing",
                "message": "Scanning match clock…", "progress": 0.0,
            })
            clock_samples = await asyncio.to_thread(self._scan_match_clock)
            clock_season = field_season_mod.season_for_event(self.event_key)
            (
                self.processing_ranges,
                self.match_periods,
                self.timer_gate_fallback,
                self.timer_gate_fallback_reason,
            ) = compute_active_windows(
                clock_samples, self.video_fps, self.total_frames,
                auto_only=self.config.auto_period_only,
                auto_s=clock_season.auto_s, teleop_s=clock_season.teleop_s,
                auto_lead_seconds=getattr(
                    self.config, "auto_start_lead_seconds", MATCH_CLOCK_AUTO_LEAD_SECONDS),
            )
            # True auto start (start_frame itself keeps its clock meaning for
            # seeding, auto-calibration and the endgame cutoff); it only moves
            # where autonomous_paths start recording.
            auto_period = next(
                (p for p in self.match_periods if p["label"] == "auto"), None
            )
            if auto_period is not None and not self.timer_gate_fallback:
                try:
                    true_start, start_method = await asyncio.to_thread(
                        self._detect_auto_start_indicator, auto_period)
                except Exception as e:  # noqa: BLE001 - never fail the job
                    print(f"  [timer] auto true-start estimate failed: {e}")
                    true_start, start_method = auto_period["start_frame"], "clock"
                auto_period["true_start_frame"] = int(true_start)
                auto_period["start_method"] = start_method
                offset_s = (
                    (true_start - auto_period["start_frame"]) / self.video_fps
                    if self.video_fps else 0.0
                )
                print(
                    f"  [timer] auto true start: frame {true_start} ({start_method}), "
                    f"{offset_s:+.2f} s vs clock start_frame {auto_period['start_frame']}"
                )
            self.timings["clock_scan"] = round(time.perf_counter() - scan_t0, 2)
            self._raise_if_stopped()  # phase boundary: after clock scan
            if self.timer_gate_fallback:
                fallback_start = min(TITLE_SCREEN_FRAMES, max(0, self.total_frames - 1))
                self.processing_ranges = [
                    (fallback_start, max(0, self.total_frames - 1))
                ]
                if self.config.auto_period_only:
                    # Auto-only was requested but we never locked the auto
                    # countdown, so we can't isolate it. Surface this loudly —
                    # the run will cover the whole match and a silent full-match
                    # pass would quietly invalidate any Manta auto comparison.
                    await self._warn_degraded(
                        "auto_period_only",
                        "auto-period-only requested but the autonomous clock was "
                        f"not found ({self.timer_gate_fallback_reason}); processing "
                        "the full match instead.",
                    )
                print(
                    "  [timer] WARNING: using the legacy post-title-screen range: "
                    f"{self.timer_gate_fallback_reason}"
                )
            self._clock_samples = clock_samples
            self._match_season = clock_season
            self.endgame_cutoff = self._compute_endgame_cutoff()
            self._apply_endgame_corner_cutoff()
            if self.endgame_cutoff is not None and self.endgame_cutoff["method"] != "match_clock":
                await self._warn_degraded(
                    "endgame_cutoff",
                    f"{clock_season.name}: the teleop clock was not read, so the "
                    f"corner cameras' endgame re-tile is placed at "
                    f"{self.endgame_cutoff['cutoff_s']:.1f} s "
                    f"({self.endgame_cutoff['method']}); corner views are not used "
                    "after it.")
            elif self.config.auto_period_only:
                print(
                    "  [timer] AUTO-PERIOD-ONLY: restricting processing to the "
                    f"autonomous window {self.processing_ranges}"
                )
            else:
                period_text = ", ".join(
                    f"{p['label']}={p['start_frame']}-{p['end_frame']}"
                    for p in self.match_periods
                )
                print(
                    f"  [timer] periods: {period_text}; "
                    f"processing ranges={self.processing_ranges}"
                )
            
            # Extract team numbers from early frame (using overhead crop)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
            ret, early_frame = cap.read()
            if ret:
                early_overhead = early_frame[:self.overhead_height, :]
                self.extract_team_numbers(early_overhead)

            # Run off the event loop (like the clock scan above): the seek+decode+
            # detect_tags work is synchronous and would otherwise block uvicorn's
            # WebSocket keepalive while it runs.
            if not await asyncio.to_thread(self._verify_calibration_alignment):
                # _verify_calibration_alignment set self.status="error", self.error,
                # self.needs_calibration. Notify the client and stop before the SAM pass
                # (mirrors the _init_field_tracking abort at the top of process_video).
                if self.websocket:
                    try:
                        await self.websocket.send_json({"type": "error", "error": self.error,
                                                        "needs_calibration": self.needs_calibration})
                    except Exception:
                        pass
                return
            _move_warn = getattr(self, "_calib_move_warning", None)
            if _move_warn:
                # calib_auto_on_move adopted a fresh calibration for a moved main camera
                await self._warn_degraded("calib_moved", _move_warn)
            self._raise_if_stopped()  # phase boundary: after calibration check
            # Mid-match camera moves (knob camera_segments, default off: no-op):
            # split a camera that moved during the match into steady-segment view
            # slices with their own calibrations; the corner step skips them.
            await asyncio.to_thread(self._camera_segment_step)
            for _seg_warn in getattr(self, "_camera_segment_warnings", None) or []:
                await self._warn_degraded("camera_segments", _seg_warn)
            self._raise_if_stopped()  # phase boundary: after camera segmentation
            # Per-match corner calibration (knob corner_per_match_calib): keep /
            # re-solve+adopt / drop each corner view before tracking uses it.
            await asyncio.to_thread(self._corner_per_match_step)
            self._raise_if_stopped()  # phase boundary: after corner calibration
            try:
                self._init_blind_zone()   # blind_zone_coast knob (no-op when off)
            except Exception as e:
                self._blind_zones = {}
                self._blind_zone = None
                self._blind_zone_record = None
                await self._warn_degraded(
                    "blind_zone", f"Blind-zone computation failed ({e}); "
                    "blind_zone_coast is inactive for this run.")
            # ----- SAM3 (mask tracker) PRE-COMPUTATION PASS -----
            self.use_mask_tracker = False
            self.tracker_raw = {}
            self._view_mine_info = {}
            self.tracker_obj_color = {}
            self._sam3_extra_trackers = []  # sam3_parallel_views predictors
            self._replay = self._new_replay_recorder()
            self.robot_embedder = None
            
            active_frame_count = sum(
                end - start + 1 for start, end in self.processing_ranges
            )
            auto_period = next(
                (p for p in self.match_periods if p["label"] == "auto"), None
            )
            prompt_source_frame = (
                auto_period["start_frame"]
                if auto_period is not None and not self.timer_gate_fallback
                else EARLY_OCR_FRAME
            )

            if active_frame_count <= 1 or prompt_source_frame >= self.total_frames:
                print(
                    f"  [{self.tracker_tag}] Active video is too short ({active_frame_count} frames) "
                    f"for prompt frame {prompt_source_frame}. Disabling {self.tracker_tag}."
                )
            else:
                try:
                    import torch
                    
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    # SAM 3.1 weights load only with the sam3_multiplex knob;
                    # production runs the base SAM3 model (tracker_tag).
                    backend_label = (
                        "SAM3.1" if self.tracking_backend == "sam3" and self.config.sam3_multiplex
                        else self.tracker_tag
                    )

                    # Phase exclusivity: a resident vLLM server (~11GB pool)
                    # plus SAM3 propagation (~11GB peak) OOMs the 24GB card —
                    # and vLLM is idle through this whole phase. Take it down
                    # BEFORE the free-VRAM probe below so the offload
                    # heuristic sees the real budget; the server comes back
                    # right before the analysis loop's bumper reads.
                    if self.config.vllm_phase_exclusive and device == "cuda":
                        from web import vllm_lifecycle
                        await self._send_ws({
                            "type": "status", "status": "processing",
                            "message": "Pausing vLLM reader to free VRAM for tracking…",
                            "progress": 8.0,
                        })
                        # The in-process local reader squats ~8GB the same way
                        # the server does; evict it so the offload probe below
                        # sees the real budget. It re-loads lazily at the
                        # analysis loop's first read pass.
                        if _unload_qwen_vl():
                            print(f"  [{backend_label}] Unloaded in-process bumper reader to free VRAM for tracking")
                        if not await vllm_lifecycle.ensure_stopped():
                            await self._warn_degraded(
                                "vllm",
                                "Could not stop the vLLM server before tracking; "
                                "propagation may run out of GPU memory.",
                            )
                        else:
                            await asyncio.sleep(5)  # let CUDA reclaim the pool

                    if getattr(self.config, "judge_phase_exclusive", True) and device == "cuda":
                        from web import judge_lifecycle
                        if judge_lifecycle.is_local_jev_url():
                            await self._send_ws({
                                "type": "status", "status": "processing",
                                "message": "Pausing local FRC Judge to free VRAM for tracking…",
                                "progress": 8.0,
                            })
                            if not await judge_lifecycle.ensure_stopped():
                                await self._warn_degraded(
                                    "frc_judge",
                                    "Could not stop the local FRC Judge before tracking; "
                                    "propagation may run out of GPU memory.",
                                )
                            else:
                                await asyncio.sleep(2)  # let CUDA reclaim VRAM

                    if _sam_phase_lock.enabled and not self._holds_sam_phase:
                        if _sam_phase_lock.locked():
                            await self._send_ws({
                                "type": "status", "status": "processing",
                                "message": "Waiting for the previous job to finish tracking…",
                                "progress": 8.0,
                            })
                        _t_wait = time.time()
                        if not await _sam_phase_lock.acquire(should_stop=lambda: self._stopped):
                            raise JobStopped()  # stopped while waiting; nothing is held
                        self._holds_sam_phase = True
                        print(f"  [{self.tracker_tag}] SAM phase lock acquired after {time.time() - _t_wait:.1f}s")

                    offload_vid = True
                    offload_st = True
                    # Target FPS is a fixed speed knob (SAM3_TRACK_FPS), independent of
                    # VRAM.  A per-job override (self.target_tracking_fps) still wins.
                    # VRAM only decides whether tracker state can stay on the GPU (small
                    # latency win); it no longer inflates the frame rate.
                    target_tracking_fps = (
                        self.target_tracking_fps
                        if self.target_tracking_fps is not None
                        else self.config.sam3_track_fps
                    )
                    if device == "cuda":
                        try:
                            free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(0)
                            free_vram_gb = free_mem_bytes / (1024 ** 3)
                            total_vram_gb = total_mem_bytes / (1024 ** 3)
                            print(f"  [{self.tracker_tag}] GPU VRAM: {free_vram_gb:.2f} GB free of {total_vram_gb:.2f} GB total")
                            _min_free = float(os.environ.get("SAM3_STATE_GPU_MIN_FREE_GB", "16"))
                            if free_vram_gb >= _min_free:
                                offload_st = False
                                print(f"  [{self.tracker_tag}] Free VRAM >= {_min_free:g}GB: keeping tracker state on GPU.")
                            else:
                                print(f"  [{self.tracker_tag}] Free VRAM < {_min_free:g}GB: offloading tracker state to CPU.")
                        except Exception as e:
                            print(f"  [{self.tracker_tag}] Error querying GPU VRAM info: {e}. Using conservative defaults.")
                    
                    # Update dynamic frame_skip calculation based on adaptive target tracking FPS
                    if self.video_fps and self.video_fps > 0:
                        self.frame_skip = max(1, int(round(self.video_fps / target_tracking_fps)))
                    else:
                        self.frame_skip = FRAME_SKIP
                    print(f"  [{self.tracker_tag}] Recalculating dynamic frame_skip = {self.frame_skip} for target FPS = {target_tracking_fps}")

                    # VRAM-fit override: keep all tensors on the GPU and raise
                    # frame_skip so the tracked segment fits within the budget.
                    if self.sam3_max_gpu_frames > 0 and active_frame_count:
                        source_frames = max(1, active_frame_count)
                        self.frame_skip = max(
                            self.frame_skip,
                            math.ceil(source_frames / self.sam3_max_gpu_frames),
                        )
                        seg_frames = math.ceil(source_frames / self.frame_skip)
                        offload_vid = False
                        offload_st = False
                        est_gib = seg_frames * TRACKER_FRAME_GPU_MIB / 1024.0
                        print(f"  [{self.tracker_tag}] VRAM-fit: budget={self.sam3_max_gpu_frames} frames -> "
                              f"frame_skip={self.frame_skip}, ~{seg_frames} tracked frames "
                              f"(~{est_gib:.1f} GiB video on GPU, no CPU offload)")

                    _t_load = time.perf_counter()

                    def _load_tracker_and_embedder():
                        # Runs on a worker thread so the frame-export decode
                        # pass overlaps the weight load. Nothing here is
                        # shared with the export path (it needs YOLO and
                        # calibration only); the barrier after the export
                        # awaits this task before seeding uses the tracker.
                        if self.tracking_backend == "sam3":
                            from web.field.sam3_tracker import (
                                SAM3_RESEED_MAX_AGE, Sam3FieldTracker)
                            from web.cpu_budget import effective_cpu_count

                            # sam3_frame_load_workers: 0 = auto
                            # (min(16, effective CPUs)); <=1 = upstream loader.
                            _frame_load_workers = int(self.config.sam3_frame_load_workers or 0)
                            if _frame_load_workers <= 0:
                                _frame_load_workers = min(16, effective_cpu_count())
                            if _frame_load_workers <= 1:
                                _frame_load_workers = 0
                            def _make_sam3_tracker():
                                return Sam3FieldTracker(
                                    checkpoint=SAM3_CHECKPOINT,
                                    device=device,
                                    offload_video_to_cpu=offload_vid,
                                    offload_state_to_cpu=offload_st,
                                    compile_model=(self.config.sam3_compile and device == "cuda"),
                                    max_objects=max(MAX_TRACKED_ROBOTS * 3, 20),
                                    use_fa3=SAM3_USE_FA3,
                                    chunk_frames=self.config.sam3_chunk_frames,
                                    multiplex=self.config.sam3_multiplex,
                                    skip_detector_heads=self.config.sam3_skip_detector_heads,
                                    retire_culled=self.config.sam3_retire_culled,
                                    frame_load_workers=_frame_load_workers,
                                    # Boundary re-seed freshness (tracked
                                    # frames, 5-fps reference) at track fps.
                                    reseed_max_age=self._scale_frames(
                                        SAM3_RESEED_MAX_AGE),
                                )

                            tracker = _make_sam3_tracker()
                            detail = (
                                f"video model w/ instance prompts, "
                                f"chunk={self.config.sam3_chunk_frames} frames, "
                                f"compile={self.config.sam3_compile}, "
                                f"multiplex={self.config.sam3_multiplex}, "
                                f"skip_detector_heads={self.config.sam3_skip_detector_heads}"
                                f"(active={tracker.skip_detector_heads_active}), "
                                f"retire_culled={self.config.sam3_retire_culled}, "
                                f"frame_load_workers={tracker.frame_load_workers_active}"
                            )
                        else:
                            from web.field.mask_tracker import MaskFieldTracker

                            # Per-job encoder size (UI override); falls back to the env default.
                            job_config, job_checkpoint = _resolve_sam2_model(self.model_size)
                            tracker = MaskFieldTracker(  # SAM2 predictor
                                config=job_config,
                                checkpoint=job_checkpoint,
                                device=device,
                                offload_video_to_cpu=offload_vid,
                                offload_state_to_cpu=offload_st,
                                vos_optimized=(self.config.sam2_vos_optimized and device == "cuda"),
                            )
                            detail = (
                                f"{self.model_size} model, "
                                f"vos_optimized={self.config.sam2_vos_optimized and device == 'cuda'}"
                            )
                        embedder = make_robot_embedder(self.embed_backend)
                        print(f"  [embedder] backend={self.embed_backend} "
                              f"model={embedder.model_name} thresholds={self._emb_thr()}")
                        # sam3_parallel_views (default OFF): extra predictors,
                        # one per additional concurrent view, sized against the
                        # free VRAM left after the primary tracker + embedder.
                        if (self.tracking_backend == "sam3"
                                and self.config.sam3_parallel_views):
                            self._sam3_extra_trackers = \
                                self._build_parallel_view_trackers(
                                    _make_sam3_tracker, device)
                        self.timings["model_load"] = self.timings.get("model_load", 0.0) + (time.perf_counter() - _t_load)
                        return tracker, detail, embedder

                    model_load_task = asyncio.create_task(
                        asyncio.to_thread(_load_tracker_and_embedder))
                    # One tick hands the load to its worker thread before the
                    # export loop below starts decoding.
                    await asyncio.sleep(0)
                    # Optimistic: the plan/export phase needs no tracker; the
                    # barrier after the export downgrades on load failure.
                    self.use_mask_tracker = True
                except JobStopped:
                    raise  # user stop (e.g. while waiting for the SAM phase lock)
                except Exception as e:
                    backend_label = (
                        "SAM3.1" if self.tracking_backend == "sam3" and self.config.sam3_multiplex
                        else self.tracker_tag
                    )
                    await self._warn_degraded(
                        self.tracker_tag.lower(),
                        f"[{backend_label}] Failed to initialize tracker/embedder: "
                        f"{e}. Falling back to Kalman tracking.",
                    )
                    self.use_mask_tracker = False
                    self.robot_embedder = None

            if self.use_mask_tracker:
                print(f"  [{self.tracker_tag}] Running pre-computation pass over {len(self.views)} views...")
                all_frames = [
                    frame
                    for start, end in self.processing_ranges
                    for frame in range(start, end + 1, self.frame_skip)
                ]
                self.tracker_source_to_local = {
                    source_frame: local_idx
                    for local_idx, source_frame in enumerate(all_frames)
                }
                prompt_target_frame = prompt_source_frame + int(
                    round(self.config.sam3_prompt_offset_seconds * max(self.video_fps, 0.0))
                )
                prompt_local_idx = min(
                    range(len(all_frames)),
                    key=lambda i: abs(all_frames[i] - prompt_target_frame),
                )
                prompt_frame = all_frames[prompt_local_idx]
                print(
                    f"  [{self.tracker_tag}] Seeding at source frame {prompt_frame} "
                    f"(~{self.config.sam3_prompt_offset_seconds:.1f}s after active start), "
                    "then propagating backward."
                )
                export_scale = self.sam3_export_scale
                print(f"  [{self.tracker_tag}] Frame-export scale: {export_scale}")

                # Corner-cam decimation: corner views are tracked at
                # track_fps/stride (less signal there, and propagation cost
                # scales with frames/view). Each view gets its own
                # local-index space, phase-aligned so the prompt frame is
                # always kept; main always runs at full rate.
                corner_stride = max(1, int(self.config.corner_track_stride))
                # Dense head: full-rate corners through the lock-formation
                # window (kept-frame units from the active start), strided
                # afterwards. The corner-stride A/B showed whole-timeline
                # decimation starves team confirmation.
                corner_dense_frames = 0
                if corner_stride > 1 and self.video_fps and self.frame_skip:
                    corner_dense_frames = int(round(
                        self.config.corner_dense_seconds
                        * self.video_fps / self.frame_skip))
                view_plans = {}
                for v in list(self.views):
                    try:
                        view_plans[v.name] = build_view_frame_plan(
                            all_frames,
                            prompt_local_idx,
                            1 if _is_main_cam(v) else corner_stride,
                            dense_frames=0 if _is_main_cam(v) else corner_dense_frames,
                            # a view inactive from the endgame cutoff on (2025
                            # corners) is never tracked past it
                            end_frame=_view_active_until(v),
                            # camera_segments slice: never tracked before its
                            # window; seeds at its own prompt inside it
                            start_frame=_view_active_from(v),
                        )
                    except ValueError as e:
                        # A slice whose window keeps no tracked frame feeds
                        # nothing: leave it out of the job.
                        print(f"  [{self.tracker_tag}] View {v.name}: {e}; dropped")
                        self.views = [x for x in self.views if x is not v]
                # Per-view SAM prompt (seed) source frame: the global prompt
                # frame, or a camera_segments slice's own (nearest kept frame
                # inside its window).
                view_prompt_frames = {
                    name: plan.source_frames[plan.prompt_idx]
                    for name, plan in view_plans.items()
                }
                for name, pf in view_prompt_frames.items():
                    if pf != prompt_frame:
                        print(f"  [{self.tracker_tag}] View {name}: seeding at source "
                              f"frame {pf} (slice window)")
                self.tracker_view_source_to_local = {
                    name: plan.source_to_local
                    for name, plan in view_plans.items()
                }
                if corner_stride > 1:
                    for v in self.views:
                        if not _is_main_cam(v):
                            print(
                                f"  [{self.tracker_tag}] View {v.name}: corner stride "
                                f"{corner_stride} (dense head {corner_dense_frames}) -> "
                                f"{len(view_plans[v.name].source_frames)}"
                                f"/{len(all_frames)} frames"
                            )

                N = len(self.views)
                loop = asyncio.get_running_loop()

                async def safe_send_status(msg: str, pct: float):
                    # Latest-wins queue: progress updates never wait on the client.
                    self._enqueue_ws("status", {
                        "type": "status",
                        "status": "processing",
                        "message": msg,
                        "progress": round(pct, 1)
                    })

                # ----- Phase 1: ONE sequential decode pass exports every view's frames.
                # Previously each view re-opened the video and random-seeked to every kept
                # frame (cap.set(POS_FRAMES, gf) per frame, repeated N times) — pathological
                # on H.264, where an arbitrary seek re-decodes from the nearest prior
                # keyframe.  Here we seek once to the first kept frame, then read forward
                # sequentially and fan each kept frame out to all views.  The kept frames
                # are exactly TITLE_SCREEN_FRAMES + k*frame_skip, byte-identical to before,
                # but decoding is linear instead of seek-thrashing and happens only once.
                view_dirs = {v.name: tempfile.TemporaryDirectory() for v in self.views}
                # Registered on the job so the process_video `finally` can sweep
                # any dirs a mid-phase JobStopped/TrackStopped left behind (the
                # per-view loop only cleans the view it just propagated).
                self._view_export_dirs = view_dirs
                view_prompt_boxes: dict[str, list] = {v.name: [] for v in self.views}
                view_prompt_colors: dict[str, list] = {v.name: [] for v in self.views}
                # Per-view grayscale of the previous kept frame, for the seed
                # frame's motion probe (motion-gated low-conf admission).
                view_prev_gray: dict[str, np.ndarray] = {}
                EXPORT_PCT = 25.0  # share of the progress bar spent exporting frames
                export_t0 = time.perf_counter()
                exported = 0
                cap_pre = cv2.VideoCapture(str(self.video_path))
                try:
                    first_export_frame = all_frames[0]
                    export_frame_set = set(all_frames)
                    cap_pre.set(cv2.CAP_PROP_POS_FRAMES, first_export_frame)
                    fpos = first_export_frame
                    local_idx = 0
                    last_export_frame = all_frames[-1]
                    while fpos <= last_export_frame:
                        ok, fr = cap_pre.read()
                        if not ok:
                            break
                        if fpos in export_frame_set:
                            for view in self.views:
                                # Decimated views skip frames outside their
                                # plan (prompt frame is always in-plan).
                                view_local_idx = view_plans[view.name].source_to_local.get(fpos)
                                if view_local_idx is None:
                                    continue
                                # Per view: a camera_segments slice seeds at its
                                # own prompt frame (== prompt_frame otherwise).
                                view_prompt_frame = view_prompt_frames[view.name]
                                is_prompt = (fpos == view_prompt_frame)
                                try:
                                    crop = view.extract(fr)
                                    # Exclude the airspace at the top of the view from robot
                                    # tracking (robots can't be there) — a false-positive
                                    # filter.  NOTE: this does NOT save SAM VRAM/compute:
                                    # SAM hard-resizes every frame to a fixed image_size
                                    # square, so fewer input rows
                                    top_crop_frac = (getattr(view.calibration, "robot_track_top_crop", 0.0) or 0.0) if ROBOT_TRACK_TOP_CROP_ENABLED else 0.0
                                    top_crop_px = int(crop.shape[0] * top_crop_frac) if top_crop_frac > 0 else 0
                                    if top_crop_px > 0:
                                        crop = crop[top_crop_px:, :]
                                    new_w = int(crop.shape[1] * export_scale)
                                    new_h = int(crop.shape[0] * export_scale)
                                    small = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
                                    fname = os.path.join(view_dirs[view.name].name, f"{view_local_idx:05d}.jpg")
                                    cv2.imwrite(fname, small, [cv2.IMWRITE_JPEG_QUALITY, 95])
 
                                    # Motion evidence for the seed frame: diff
                                    # vs this view's previous kept frame (low-
                                    # conf gate + detector-independent blobs).
                                    seed_motion_grays = None
                                    if (self.config.motion_gated_conf
                                            or self.config.motion_seed_blobs):
                                        if is_prompt:
                                            seed_motion_grays = (
                                                view_prev_gray.get(view.name),
                                                cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
                                        elif fpos < view_prompt_frame:
                                            view_prev_gray[view.name] = cv2.cvtColor(
                                                crop, cv2.COLOR_BGR2GRAY)

                                    # Seed SAM from expanded bumper detections so masks
                                    # cover whole robots while color stays class-derived.
                                    if is_prompt:
                                        merged = self._robot_seed_candidates(
                                            crop, motion_grays=seed_motion_grays,
                                            blobs_allowed=blob_window_open(
                                                max(0.0,
                                                    (view_prompt_frame - prompt_source_frame)
                                                    / max(self.video_fps, 1e-6)),
                                                self.config.motion_blob_window_s),
                                            zone_probe=self._make_start_zone_probe(
                                                view, top_crop_px,
                                                0.0 if view_prompt_frame == prompt_frame
                                                else max(0.0, (view_prompt_frame
                                                               - prompt_source_frame)
                                                         / max(self.video_fps, 1e-6))),
                                            view_name=view.name)
                                        full_boxes = [
                                            (
                                                box[0],
                                                box[1] + top_crop_px,
                                                box[2],
                                                box[3] + top_crop_px,
                                            )
                                            for box, _color, _strong in merged
                                        ]
                                        keep_merged = filter_field_robot_boxes(
                                            full_boxes,
                                            view.calibration,
                                            self.field_dims,
                                            frame_shape=(
                                                crop.shape[0] + top_crop_px,
                                                crop.shape[1],
                                                crop.shape[2],
                                            ),
                                            blocked_zones=self.static_seed_zones,
                                            ray_blocked_zones=self._ray_zone_list(view),
                                            frac_backstop=self.config.det_frac_backstop,
                                            ground_offset_m=self.config.ground_center_offset_m,
                                        )
                                        merged = [merged[idx] for idx in keep_merged]

                                        # YOLO priority: strong colored
                                        # candidates seed directly; strong
                                        # colorless fills, then motion-tier
                                        # hints, share the per-half quota IN
                                        # THAT ORDER — a motion hint only
                                        # gets a seat YOLO left empty.
                                        bumper_halves = []
                                        pool_halves = []
                                        pool_entries = []
                                        for box, color, strong in merged:
                                            x1, y1, x2, y2 = box
                                            full_box = (x1, y1 + top_crop_px, x2, y2 + top_crop_px)
                                            uv = ((full_box[0] + full_box[2]) / 2.0, full_box[3])
                                            xy = push_from_camera(
                                                view.calibration,
                                                view.calibration.image_to_field(uv),
                                                self.config.ground_center_offset_m)
                                            half = None
                                            if xy is not None and self.field_model is not None:
                                                half = self.field_model.alliance_side(xy)

                                            if strong and color != "unknown":
                                                if half is not None:
                                                    bumper_halves.append(half)
                                            else:
                                                pool_halves.append(half)
                                                pool_entries.append((box, color))

                                        keep_indices = select_gap_fills(
                                            bumper_halves, pool_halves, max_per_half=3,
                                            by_territory=self.config.alliance_by_territory)

                                        for box, color, strong in merged:
                                            if strong and color != "unknown":
                                                view_prompt_boxes[view.name].append(
                                                    tuple(v * export_scale for v in box)
                                                )
                                                view_prompt_colors[view.name].append(color)

                                        for idx in keep_indices:
                                            box, color = pool_entries[idx]
                                            view_prompt_boxes[view.name].append(
                                                tuple(v * export_scale for v in box)
                                            )
                                            view_prompt_colors[view.name].append(color)
                                except Exception as e:
                                    print(f"  [{self.tracker_tag}] Error exporting frame {local_idx} for view {view.name}: {e}")
                            local_idx += 1
                            exported += 1
                            if exported % 20 == 0:
                                pct = (exported / max(1, len(all_frames))) * EXPORT_PCT
                                msg = f"[{self.tracker_tag}] Exporting frames ({exported}/{len(all_frames)}) across {N} view(s)..."
                                await safe_send_status(msg, pct)
                                # Per-batch stop poll: abort export within ~20
                                # frames of a STOP instead of exporting the whole
                                # active window first. The `finally` below still
                                # releases cap_pre; JobStopped unwinds past it.
                                if self._stopped:
                                    raise JobStopped()
                        fpos += 1
                except JobStopped:
                    raise  # user stop: unwind to the process_video handler
                except Exception as e:
                    print(f"  [{self.tracker_tag}] Error during single-pass frame export: {e}")
                finally:
                    cap_pre.release()
                self.timings["frame_export"] = self.timings.get("frame_export", 0.0) + (time.perf_counter() - export_t0)
                print(f"  [{self.tracker_tag}] Exported {exported} frames/view across {N} view(s) in "
                      f"{time.perf_counter() - export_t0:.1f}s (single sequential decode pass)")

                self._raise_if_stopped()  # phase boundary: after frame export

                # Barrier: the overlapped tracker/embedder load must be
                # resident before seeding. On failure, degrade to Kalman
                # exactly as the old inline load did.
                try:
                    mask_tracker, model_detail, self.robot_embedder = await model_load_task
                    print(f"  [{backend_label}] Loaded field tracker ({model_detail}) "
                          f"and RobotEmbedder on {device}")
                except Exception as e:
                    await self._warn_degraded(
                        self.tracker_tag.lower(),
                        f"[{backend_label}] Failed to initialize tracker/embedder: "
                        f"{e}. Falling back to Kalman tracking.",
                    )
                    self.use_mask_tracker = False
                    self.robot_embedder = None
            if self.use_mask_tracker:
                self._raise_if_stopped()  # phase boundary: after model load
                # stream_analysis: precompute the loop's SAM-independent work
                # (OCR / main YOLO / person det) while the views propagate.
                # Returns None with the knob OFF.
                self._start_analysis_prefetch(all_frames, device)
                # ----- Phase 2: per-view SAM propagation over the exported frames.
                # One view's whole propagation step. The sequential loop below
                # calls it once per view in order (_par None: the historical
                # loop body, unchanged). sam3_parallel_views calls it
                # concurrently with _par carrying that view's private
                # predictor/stream, a child diagnostics recorder, the shared-
                # model lock and the aggregate progress bar.
                async def _track_one_view(view_idx, view, mask_tracker, _par=None):
                    _diag = self.identity_diagnostics if _par is None else _par.diag
                    tmp_dir_obj = view_dirs[view.name]
                    view_plan = view_plans[view.name]
                    # Effective average stride over the (possibly mixed-rate)
                    # timeline: 1.0 for main, the full stride for a pure
                    # decimated view, in between with a dense head. Used to
                    # rescale wall-clock-denominated tracker knobs.
                    # A view that ends early (active_until_frame) averages over
                    # its own span only.
                    view_until = _view_active_until(view)
                    view_from = _view_active_from(view)
                    view_span = (len(all_frames)
                                 if view_until is None and view_from is None else
                                 max(1, sum(1 for f in all_frames
                                            if _view_active_at(view, f))))
                    view_stride = view_span / max(1, len(view_plan.source_frames))
                    prompt_boxes_scaled = view_prompt_boxes[view.name]
                    self.tracker_obj_color[view.name] = {
                        i + 1: color
                        for i, color in enumerate(view_prompt_colors[view.name])
                    }
                    base_pct = EXPORT_PCT + (view_idx / N) * (100.0 - EXPORT_PCT)
                    span_pct = (100.0 - EXPORT_PCT) / N
                    print(f"  [{self.tracker_tag}] View {view.name}: prompt frame detected {len(prompt_boxes_scaled)} robots")

                    # Tracking-phase visualization: send this view's seed frame
                    # (annotated with the prompt boxes) so the UI has something
                    # to show in the video area while propagation grinds.
                    try:
                        seed_path = os.path.join(
                            tmp_dir_obj.name, f"{view_plan.prompt_idx:05d}.jpg")
                        seed_img = cv2.imread(seed_path)
                        if seed_img is not None:
                            from web.hud_util import encode_seed_thumbnail
                            await self._send_ws({
                                "type": "tracking_view_seed",
                                "view": view.name,
                                "robots": len(prompt_boxes_scaled),
                                "image": encode_seed_thumbnail(
                                    seed_img, prompt_boxes_scaled),
                            })
                    except Exception as e:
                        print(f"  [{self.tracker_tag}] seed thumbnail for {view.name} failed: {e}")
                    if not prompt_boxes_scaled:
                        print(
                            f"  [{self.tracker_tag}] View {view.name}: no prompt-frame robots; "
                            "scanning later frames for detector bootstrap."
                        )
                        await safe_send_status(
                            f"[{self.tracker_tag}] View '{view.name}': waiting for first robot...",
                            base_pct if _par is None else _par.progress.update(view.name, 0.0),
                        )

                    _detect_caps: list = []  # detect_fn VideoCaptures, released in finally
                    with _diag.scoped_context(view=view.name):
                        try:
                            def make_progress_cb(b_pct, sp_pct, v_name):
                                throttle = {"last": 0.0}

                                def progress_cb(current, total):
                                    if _par is None:
                                        pct = b_pct + (current / max(1, total)) * sp_pct
                                    else:
                                        pct = _par.progress.update(
                                            v_name, current / max(1, total))
                                    msg = f"[{self.tracker_tag}] View '{v_name}': tracking frame {current}/{total}..."
                                    loop.call_soon_threadsafe(
                                        lambda: asyncio.create_task(safe_send_status(msg, pct))
                                    )
                                    # Structured per-view progress for the tracking
                                    # panel, throttled so a fast view can't flood
                                    # the socket.
                                    now_s = time.monotonic()
                                    if now_s - throttle["last"] >= 0.5 or current >= total:
                                        throttle["last"] = now_s
                                        payload = {
                                            "type": "tracking_progress",
                                            "view": v_name,
                                            "current": current,
                                            "total": total,
                                            "pct": round(pct, 1),
                                        }
                                        loop.call_soon_threadsafe(
                                            lambda p=payload: asyncio.create_task(
                                                self._send_ws(p))
                                        )
                                return progress_cb

                            # Periodic re-prompting: re-run the detector cascade at chunk
                            # boundaries so robots that start occluded (e.g. behind the
                            # hub) get picked up once they emerge.  Detection runs on the
                            # FULL-RESOLUTION source frame (decoded on demand — one seek
                            # per ~2s of footage), not the 0.5x JPEG export SAM tracks:
                            # the re-acquisition path exists for the hard cases, so it
                            # must not have the worst recall of the three detect paths.
                            # Returned boxes are scaled into tracker space (0.5x, top-cropped)
                            # coords to match the masks.
                            def make_detect_fn(detect_caps):
                                state = {"cap": None, "pos": None}
                                detect_caps.append(state)

                                def detect_fn(local_idx, frame_path):
                                    # local_idx is in THIS view's (possibly
                                    # decimated) index space.
                                    if local_idx is None or local_idx >= len(view_plan.source_frames):
                                        return None
                                    source_frame = view_plan.source_frames[local_idx]
                                    if state["cap"] is None:
                                        state["cap"] = cv2.VideoCapture(str(self.video_path))
                                    cap_l = state["cap"]
                                    if state["pos"] != source_frame:
                                        cap_l.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
                                    ok, fr = cap_l.read()
                                    state["pos"] = source_frame + 1
                                    if not ok or fr is None:
                                        return None
                                    crop = view.extract(fr)
                                    top_crop_frac = (
                                        getattr(view.calibration, "robot_track_top_crop", 0.0) or 0.0
                                    ) if ROBOT_TRACK_TOP_CROP_ENABLED else 0.0
                                    top_crop_px = (
                                        int(crop.shape[0] * top_crop_frac)
                                        if top_crop_frac > 0 else 0
                                    )
                                    if top_crop_px:
                                        crop = crop[top_crop_px:, :]
                                    # Motion evidence: diff against the previous
                                    # kept frame in this view's plan (one extra
                                    # decode per boundary; the YOLO pass beside
                                    # it dwarfs the cost).
                                    motion_grays = None
                                    if ((self.config.motion_gated_conf
                                            or self.config.motion_seed_blobs)
                                            and local_idx > 0):
                                        prev_sf = view_plan.source_frames[local_idx - 1]
                                        cap_l.set(cv2.CAP_PROP_POS_FRAMES, prev_sf)
                                        ok_p, fr_p = cap_l.read()
                                        state["pos"] = prev_sf + 1
                                        if ok_p and fr_p is not None:
                                            pcrop = view.extract(fr_p)
                                            if top_crop_px:
                                                pcrop = pcrop[top_crop_px:, :]
                                            motion_grays = (
                                                cv2.cvtColor(pcrop, cv2.COLOR_BGR2GRAY),
                                                cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
                                    elapsed = max(
                                        0.0,
                                        (source_frame - prompt_source_frame)
                                        / max(self.video_fps, 1e-6))
                                    merged = self._robot_seed_candidates(
                                        crop, motion_grays=motion_grays,
                                        blobs_allowed=blob_window_open(
                                            elapsed,
                                            self.config.motion_blob_window_s),
                                        zone_probe=self._make_start_zone_probe(
                                            view, top_crop_px, elapsed),
                                        corrob_floor=self.config.corrob_conf_floor,
                                        with_corrob_band=True,
                                        view_name=view.name)
                                    merged, corrob_band = merged
                                    # Field-filter in full-view coords (restore the
                                    # top-crop offset). No blocked_zones: detect_fn
                                    # output also corroborates existing masks (a
                                    # zone-parked robot must stay detector-present);
                                    # seeding inside zones is blocked by seed_gate_fn.
                                    full_boxes = [
                                        (b[0], b[1] + top_crop_px, b[2], b[3] + top_crop_px)
                                        for b, _c, _strong in merged
                                    ]
                                    keep = filter_field_robot_boxes(
                                        full_boxes,
                                        view.calibration,
                                        self.field_dims,
                                        frame_shape=(
                                            crop.shape[0] + top_crop_px,
                                            crop.shape[1],
                                            3,
                                        ),
                                        frac_backstop=self.config.det_frac_backstop,
                                        ground_offset_m=self.config.ground_center_offset_m,
                                    )
                                    # YOLO priority at boundaries too: motion
                                    # hints share the per-half quota (3 = slots
                                    # per alliance) AFTER every strong candidate
                                    # is counted — the seed-frame rule, applied
                                    # at every re-prompt. Tier order is also
                                    # preserved (strong first), so the tracker
                                    # hands roster seats to YOLO evidence first.
                                    strong_halves = []
                                    motion_entries = []   # (candidate_idx, half)
                                    for idx in keep:
                                        box, _color, strong = merged[idx]
                                        fb = full_boxes[idx]
                                        uv = ((fb[0] + fb[2]) / 2.0, fb[3])
                                        xy = push_from_camera(
                                            view.calibration,
                                            view.calibration.image_to_field(uv),
                                            self.config.ground_center_offset_m)
                                        half = None
                                        if xy is not None and self.field_model is not None:
                                            half = self.field_model.alliance_side(xy)
                                        if strong:
                                            if half is not None:
                                                strong_halves.append(half)
                                        else:
                                            motion_entries.append((idx, half))
                                    kept_motion = set(
                                        motion_entries[i][0]
                                        for i in select_gap_fills(
                                            strong_halves,
                                            [h for _i, h in motion_entries],
                                            max_per_half=3,
                                            by_territory=self.config.alliance_by_territory))
                                    # Corroborate-only band: same field filter as
                                    # the main cascade, but these boxes never
                                    # compete for a roster seat — they ride as
                                    # corrob_only 3-tuples so the tracker counts
                                    # them as presence evidence without seeding,
                                    # matching, re-anchoring, or evicting on them.
                                    corrob_full = [
                                        (b[0], b[1] + top_crop_px, b[2], b[3] + top_crop_px)
                                        for b, _c in corrob_band
                                    ]
                                    corrob_keep = filter_field_robot_boxes(
                                        corrob_full, view.calibration, self.field_dims,
                                        frame_shape=(crop.shape[0] + top_crop_px,
                                                     crop.shape[1], 3),
                                        frac_backstop=self.config.det_frac_backstop,
                                        ground_offset_m=self.config.ground_center_offset_m,
                                    ) if corrob_full else []
                                    out = [
                                        (tuple(v * export_scale for v in merged[idx][0]),
                                         merged[idx][1])
                                        for idx in keep
                                        if merged[idx][2] or idx in kept_motion
                                    ]
                                    out += [
                                        (tuple(v * export_scale for v in corrob_band[i][0]),
                                         corrob_band[i][1], True)
                                        for i in corrob_keep
                                    ]
                                    try:
                                        self.detection_archive.record(
                                            view.name, local_idx, source_frame,
                                            [(full_boxes[idx], merged[idx][1], False)
                                             for idx in keep
                                             if merged[idx][2] or idx in kept_motion]
                                            + [(corrob_full[i], corrob_band[i][1], True)
                                               for i in corrob_keep])
                                    except Exception:
                                        pass  # telemetry must never break detection
                                    return out
                                return detect_fn

                            # Re-detect roughly every REPROMPT_SECONDS of tracked footage.
                            # Decimated views see 1/stride the frames, so divide to
                            # keep the same wall-clock cadence.
                            eff_fps = (self.video_fps / self.frame_skip) if (self.video_fps and self.frame_skip) else 10.0
                            eff_fps /= view_stride
                            reprompt_every = max(1, int(round(self.config.reprompt_seconds * eff_fps)))
                            # qm12 opening-window dense reprompt (same eff_fps local-frame
                            # space as reprompt_every). Both 0 -> feature off.
                            opening_reprompt_every = (max(1, int(round(self.config.opening_reprompt_seconds * eff_fps)))
                                                      if self.config.opening_reprompt_seconds > 0 else 0)
                            opening_window_frames = int(round(self.config.opening_window_seconds * eff_fps))
                            # Late-seed backward backfill (A/B knob): same
                            # seconds->frames conversion as reprompt_every,
                            # which already divides by view_stride above —
                            # no separate scale_frame_knob call needed here.
                            # backfill_min_lived_frames has no knob of its
                            # own; rescale the tracker's frame-denominated
                            # default the same way evict_dark_frames is below.
                            backfill_max_frames = max(1, int(round(
                                self.config.backfill_seconds * eff_fps)))
                            # Frame-denominated tracker thresholds (5-fps
                            # reference): rescaled to the tracking fps
                            # (frame_knobs_fps_relative), then
                            # evict_dark_frames / backfill_min_lived_frames
                            # divided by view_stride as before.
                            _frame_kw = self._mask_tracker_frame_kwargs(view_stride)

                            # Build a projector mapping a SAM mask box (tracker/0.5x
                            # top-cropped pixel coords) to field meters, for the
                            # mask-hijack cull's stationarity test. Exported frames are
                            # ALREADY top-cropped, so we recover the CROPPED full-res
                            # height and reconstruct the consumer's offset
                            # (original_h * tc) via cropped_full_h * tc / (1 - tc).
                            _export_scale = self.sam3_export_scale
                            _top_crop = (
                                (getattr(view.calibration, "robot_track_top_crop", 0.0) or 0.0)
                                if ROBOT_TRACK_TOP_CROP_ENABLED else 0.0
                            )
                            _exported = sorted(
                                f for f in os.listdir(tmp_dir_obj.name)
                                if f.endswith(".jpg") or f.endswith(".jpeg")
                            )
                            _cropped_full_h = None
                            if _exported:
                                _img0 = cv2.imread(os.path.join(tmp_dir_obj.name, _exported[0]))
                                if _img0 is not None:
                                    _cropped_full_h = int(round(_img0.shape[0] / _export_scale))
                            _y_off = (
                                int(_cropped_full_h * _top_crop / max(1.0 - _top_crop, 1e-6))
                                if (_cropped_full_h is not None and _top_crop > 0) else 0
                            )

                            def _make_project_fn(cal, y_off, scale, ground_offset_m=0.0):
                                def _project(box):
                                    x1, y1, x2, y2 = box
                                    fx1, fx2 = x1 / scale, x2 / scale
                                    fy2 = y2 / scale + y_off
                                    return push_from_camera(
                                        cal,
                                        cal.image_to_field(((fx1 + fx2) / 2.0, fy2)),
                                        ground_offset_m)
                                return _project

                            # Robot-centre projector (ground_center_offset_m
                            # applied): tracker stationarity/re-anchor jumps,
                            # seed/corrob zone gates. _project_contact_fn is
                            # the RAW bottom-edge contact, used only by the
                            # seed gate's ray-beyond-contact test (same split
                            # as filter_field_robot_boxes). Identical when the
                            # offset is 0.
                            _project_fn = _make_project_fn(
                                view.calibration, _y_off, _export_scale,
                                self.config.ground_center_offset_m)
                            _project_contact_fn = (
                                _make_project_fn(view.calibration, _y_off, _export_scale)
                                if self.config.ground_center_offset_m > 0
                                else _project_fn)

                            # Hard-negative mining (post-job, best-effort): capture
                            # the pieces mine_hard_negatives needs to map a cull
                            # event's tracker-space box back to a full-res frame —
                            # frame_idx -> source video frame, the tracker export
                            # scale/crop offset, and this view's extract() crop.
                            self._view_mine_info[view.name] = {
                                "source_frames": list(view_plan.source_frames),
                                "scale": _export_scale, "y_off": _y_off,
                                "extract": view.extract,
                            }

                            # Seed gate: a detection projecting into a static zone
                            # cannot found a NEW SAM object (a robot is never born
                            # inside a field element) but still corroborates masks.
                            # Low cameras also test the viewing ray beyond the
                            # contact — an occluded structure base projects short
                            # of its zone (qm28 outpost phantom).
                            def _make_seed_gate_fn(project, zones, ray_zones, cam_xy,
                                                   project_contact=None):
                                def _gate(box):
                                    xy = project(box)
                                    if xy is None:
                                        return True
                                    if point_in_zones(xy, zones):
                                        return False
                                    if ray_zones and cam_xy is not None:
                                        contact = (xy if project_contact is None
                                                   else project_contact(box))
                                        if contact is None:
                                            return True
                                        return not ray_enters_zones(cam_xy, contact, ray_zones)
                                    return True
                                return _gate

                            _cam_center = view.calibration.camera_center
                            _seed_gate_fn = _make_seed_gate_fn(
                                _project_fn,
                                self.static_seed_zones,
                                self._ray_zone_list(view),
                                None if _cam_center is None else (
                                    float(_cam_center[0]), float(_cam_center[1])
                                ),
                                project_contact=_project_contact_fn,
                            )

                            # Size-prior hijack cull (A/B knob): expected robot pixel
                            # width at a field position, in tracker export pixel space.
                            # Width is invariant to the top-crop y-offset, so only
                            # _export_scale matters (unlike _project_fn, which needs
                            # _y_off). Independent of the corroboration machinery:
                            # equipment hijacks are detector-corroborated.
                            _expected_px_fn = None
                            if self.config.size_prior_cull:
                                from web.field.detect_bridge import expected_robot_pixel_width

                                def _make_expected_px_fn(cal, scale, robot_w=1.1):
                                    def _fn(xy):
                                        if xy is None:
                                            return None
                                        px = expected_robot_pixel_width(xy, cal, robot_w)
                                        return None if px is None else px * scale
                                    return _fn
                                _expected_px_fn = _make_expected_px_fn(
                                    view.calibration, _export_scale)

                            # Motion override (A/B knob): frame-diff motion probe
                            # over this view's exported frames; boxes at boundaries
                            # are in the same scaled/cropped pixel space as the
                            # jpgs, so no coordinate translation is needed.
                            _motion_fn = None
                            if self.config.motion_override:
                                from web.field.mask_tracker import make_frame_diff_motion_fn
                                _motion_fn = make_frame_diff_motion_fn(
                                    tmp_dir_obj.name,
                                    self.config.motion_energy_thresh,
                                )

                            # Person-overlap veto (A/B knob): person YOLO on the
                            # exported tracking frame itself — boxes come back in
                            # the same scaled/cropped pixel space as the masks, so
                            # no coordinate translation and no extra video decode.
                            _person_fn = None
                            if self.config.person_veto_enabled:
                                def _person_fn(local_idx, frame_path):
                                    if not frame_path:
                                        return []
                                    img = cv2.imread(frame_path)
                                    if img is None:
                                        return []
                                    res = self.person_model(
                                        img, classes=[0], conf=DET_CONF_THRESHOLD,
                                        verbose=False)[0]
                                    dets = sv.Detections.from_ultralytics(res)
                                    return [tuple(dets.xyxy[i]) for i in range(len(dets))]

                            # Zone-blind corroboration (A/B knob): detections whose
                            # ground contact lands inside a raw static zone are
                            # invisible to the tracker's corroboration bookkeeping.
                            _corrob_gate_fn = None
                            if (self.config.zone_blind_corroboration
                                    and getattr(self, "user_seed_zones_raw", None)):
                                def _make_corrob_gate(project, zones):
                                    def _gate(box):
                                        xy = project(box)
                                        if xy is None:
                                            return True
                                        return not point_in_zones(xy, zones)
                                    return _gate
                                _corrob_gate_fn = _make_corrob_gate(
                                    _project_fn, self.user_seed_zones_raw)

                            # Main-view cull scoping: corner views are the qm24
                            # false-cull victims; None still defers to env knobs
                            # on the main view.
                            from web.field.mask_tracker import cull_enabled_for_view
                            _cull_enabled = cull_enabled_for_view(
                                self.cull_hijack_enabled, view.name,
                                self.config.cull_main_view_only)

                            # One progress_cb shared by both tracking paths
                            # (fn(done, total); track_selective uses the same
                            # signature). Captured in the kwargs the uniform
                            # track() call has always received — factored into a
                            # dict so the call appears once and the selective
                            # gate can wrap it without touching any value.
                            progress_cb = make_progress_cb(
                                base_pct, span_pct, view.name)
                            track_kwargs = dict(
                                frames_dir=tmp_dir_obj.name,
                                prompt_idx=view_plan.prompt_idx,
                                prompt_boxes=prompt_boxes_scaled,
                                reprompt_every=reprompt_every,
                                detect_fn=make_detect_fn(_detect_caps),
                                motion_fn=_motion_fn,
                                person_fn=_person_fn,
                                object_metadata=self.tracker_obj_color[view.name],
                                max_objects=MAX_TRACKED_ROBOTS,
                                max_active_objects=MAX_TRACKED_ROBOTS,
                                # Capped-roster eviction (mask_tracker) re-seeds robots
                                # under fresh ids, so lifetime id churn is higher than the
                                # old 3x budget; qm24 hit 20 ids by the final frame.
                                max_lifetime_objects=max(MAX_TRACKED_ROBOTS * 6, 36),
                                propagate_backward=True,
                                progress_cb=progress_cb,
                                diagnostics=_diag,
                                project_fn=_project_fn,
                                seed_gate_fn=_seed_gate_fn,
                                corrob_gate_fn=_corrob_gate_fn,
                                dark_reanchor_enabled=self.config.dark_reanchor_enabled,
                                # Frame-denominated wall-clock threshold: rescale
                                # for decimated views ("dark for ~1s" must not
                                # become ~2s on a stride-2 corner). Absence counts
                                # are per re-prompt cycle, already rescaled above.
                                evict_dark_frames=_frame_kw["evict_dark_frames"],
                                evict_min_absences=self.config.evict_min_absences,
                                # Misaligned-mask re-anchor: drift correction
                                # between dark and sliver re-anchor.
                                misalign_reanchor=self.config.misalign_reanchor,
                                misalign_ios_min=self.config.misalign_ios_min,
                                misalign_boundaries=self.config.misalign_boundaries,
                                # qm12 hub-face sliver: reject geometrically
                                # implausible seed boxes, and require motion before
                                # a static candidate may evict from the capped roster.
                                seed_box_max_aspect=self.config.seed_box_max_aspect,
                                evict_requires_motion=self.config.evict_requires_motion,
                                # qm11/qm10/qm12 gated leak cleanup: drop a mask
                                # component only if BOTH small AND detached, so a leak
                                # onto adjacent structure can't stretch the box /
                                # field position while an arm / occlusion-split half
                                # is preserved.
                                mask_leak_cleanup=self.config.mask_leak_cleanup,
                                # qm12 opening-window dense reprompt (0:20-0:16 stream-in).
                                opening_reprompt_every=opening_reprompt_every,
                                opening_window_frames=opening_window_frames,
                                # Size-prior hijack cull: geometric width violation
                                # is the one signal a detector false-fire can't
                                # corroborate (equipment hijacks are YOLO-backed).
                                expected_px_fn=_expected_px_fn,
                                size_prior_cull=self.config.size_prior_cull,
                                size_prior_hi=self.config.size_prior_hi,
                                size_prior_lo=self.config.size_prior_lo,
                                size_prior_boundaries=self.config.size_prior_boundaries,
                                # tracker_prob gates: LOW mean confidence gates the
                                # absence cull, HIGH mean confidence grants
                                # eviction immunity. Both default 0.0 = OFF.
                                cull_low_prob_max=self.config.cull_low_prob_max,
                                evict_prob_immune=self.config.evict_prob_immune,
                                # Negative-point prompting: label-0 points at
                                # neighbor detection centers, so SAM conditions
                                # against bleeding onto them from birth.
                                neg_point_prompts=self.config.neg_point_prompts,
                                # Late-seed backward backfill: recover a late-
                                # seeded robot's pre-seed history by bounded
                                # reverse propagation after the forward loop.
                                late_seed_backfill=self.config.late_seed_backfill,
                                backfill_max_frames=backfill_max_frames,
                                backfill_min_lived_frames=_frame_kw["backfill_min_lived_frames"],
                                # fps-rescaled tracker defaults (byte-identical
                                # values at 5 fps / knob OFF).
                                retirement_frames=_frame_kw["retirement_frames"],
                                dark_reanchor_frames=_frame_kw["dark_reanchor_frames"],
                                backfill_dark_stop=_frame_kw["backfill_dark_stop"],
                                # Cooperative stop: the tracker polls this once per
                                # propagated frame and raises TrackStopped so a user
                                # STOP aborts this (longest) phase within a frame's
                                # propagation time. Covers both SAM2 and SAM3 (the
                                # SAM3 tracker inherits this track() method).
                                should_stop=lambda: self._stopped,
                            )
                            # None defers to the tracker's env-knob defaults
                            # (omitted entirely, exactly as before).
                            if _cull_enabled is not None:
                                track_kwargs["cull_enabled"] = _cull_enabled
                            if self.reanchor_enabled is not None:
                                track_kwargs["reanchor_enabled"] = self.reanchor_enabled

                            # selective_mask_prop gate: knob OFF runs the uniform
                            # track() call above unchanged; knob ON swaps in
                            # track_selective with a per-frame detector, falling
                            # back to the uniform call on any failure.
                            _frame_detect_fn = self.make_frame_detect_fn(
                                view, view_plan, _export_scale, _y_off)
                            _par_hooks = {}
                            if _par is not None:
                                # Shared YOLO/person/embedder models: one
                                # caller at a time across views (ultralytics
                                # predictors are not thread-safe).
                                for _k in ("detect_fn", "person_fn"):
                                    track_kwargs[_k] = serialized(
                                        track_kwargs[_k], _par.lock)
                                _frame_detect_fn = serialized(
                                    _frame_detect_fn, _par.lock)
                                _par_hooks = dict(call_lock=_par.lock,
                                                  cuda_stream=_par.stream)
                            elif (SAM_STREAM_HIGH_PRIORITY and device == "cuda"
                                  and _sam_phase_lock.enabled):
                                # Staggered jobs: the previous job's analysis
                                # (YOLO, embedder) shares the GPU; let tracking
                                # kernels go first.
                                import torch
                                _hi = torch.cuda.Stream.priority_range()[1]
                                _par_hooks = dict(cuda_stream=torch.cuda.Stream(priority=_hi))
                            view_tracks = await self._run_view_tracking(
                                mask_tracker, view, track_kwargs,
                                _frame_detect_fn,
                                progress_cb,
                                **_par_hooks,
                            )
                            self.tracker_raw[view.name] = view_tracks

                            await safe_send_status(
                                f"[{self.tracker_tag}] View '{view.name}': tracking complete.",
                                (base_pct + span_pct) if _par is None
                                else _par.progress.update(view.name, 1.0),
                            )
                        except TrackStopped:
                            # User stop — NOT a tracker failure. The finally below
                            # releases this view's caps/tempdir; re-raise so the
                            # process_video handler ends the job as a clean stop
                            # rather than a degraded "no tracks" warning.
                            raise
                        except Exception as e:
                            print(f"  [{self.tracker_tag}] Error during propagation for view {view.name}: {e}")
                            # Full traceback: a bare ``KeyError: 76`` (the
                            # 2026-07-20 multiplex crash) is undiagnosable
                            # from the message alone.
                            import traceback as _tb
                            _tb.print_exc()
                            # A dead view means a mostly-empty overlay for that
                            # camera; without this warning the job still reports
                            # "completed" and the gap reads as a tracker bug
                            # (it has been a VRAM OOM all three times so far).
                            await self._warn_degraded(
                                self.tracker_tag.lower(),
                                f"View '{view.name}' produced no tracks "
                                f"({type(e).__name__}): {e}",
                            )
                        finally:
                            for _state in _detect_caps:
                                if _state.get("cap") is not None:
                                    _state["cap"].release()
                            tmp_dir_obj.cleanup()
                    # Phase boundary: after each view's propagation. A stop set
                    # DURING propagation already raised TrackStopped above; this
                    # catches one set in the window after track() returned so we
                    # never start seeding/propagating the next view.
                    self._raise_if_stopped()

                if not self._sam3_extra_trackers:
                    for view_idx, view in enumerate(self.views):
                        await _track_one_view(view_idx, view, mask_tracker)
                else:
                    # sam3_parallel_views: releases the extra predictors itself
                    # (self._sam3_extra_trackers) on every exit path.
                    await self._track_views_parallel(
                        _track_one_view,
                        [mask_tracker] + list(self._sam3_extra_trackers),
                        EXPORT_PCT)

                if not self.tracker_raw:
                    await self._warn_degraded(
                        self.tracker_tag.lower(),
                        "No views produced tracklets — falling back to Kalman tracking.",
                    )
                    self.use_mask_tracker = False
                else:
                    self.fused_registry = self._build_fused_registry()

                # Every tracklet the analysis loop will ever read is already
                # in self.tracker_raw (CPU); the SAM predictor weights and any
                # session state are dead VRAM from here on. Drop the last
                # reference so the cache release below can actually hand the
                # memory to the vLLM server (empty_cache cannot free live
                # tensors).
                # The finished load task still holds its result tuple, tracker
                # included: without dropping it too the predictor stays on the
                # GPU through the whole analysis loop.
                del mask_tracker, model_load_task
                # Staggered jobs: hand the SAM phase to the next job only now, so
                # the cache release in _release_sam_phase returns the predictor's
                # VRAM too and that job's free-VRAM probe sees it.
                self._release_sam_phase()

                if self.config.hardneg_mine:
                    try:
                        events = self.identity_diagnostics._events
                        n = await asyncio.to_thread(
                            mine_hard_negatives, events, str(self.video_path),
                            self._view_mine_info,
                            str(UPLOAD_DIR / f"hard_negatives_{self.job_id}"))
                        print(f"  [hardneg] mined {n} frames")
                    except Exception as e:
                        print(f"  [hardneg] mining failed (non-fatal): {e}")
            # -------------------------------------

            # Tracking precompute is done; the analysis loop (and the early
            # OCR pass just below) issue bumper reads, so bring the vLLM
            # server back now. On failure the read path falls back to the
            # in-process Qwen reader — degraded speed, not a dead job.
            self._raise_if_stopped()  # phase boundary: before vLLM startup
            if self._needs_vllm_ready():
                from web import vllm_lifecycle
                # Tracking leaves the CUDA caching allocator holding a large
                # RESERVED pool (observed 14.5GiB cached over ~4GiB live);
                # torch never returns it to the OS on its own, so vLLM's
                # ~10.6GB preallocation can't fit until we release the cache.
                try:
                    import gc
                    import torch
                    # Break any reference cycles inside the dropped tracker
                    # so its CUDA tensors are truly unreferenced before the
                    # cache is returned to the OS.
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                        free_gb = torch.cuda.mem_get_info(0)[0] / 2**30
                        print(f"  [{self.tracker_tag}] released CUDA cache "
                              f"before vLLM start ({free_gb:.1f} GB free)")
                except Exception as e:
                    print(f"  [vllm] cache release failed: {e}")
                await self._send_ws({
                    "type": "status", "status": "processing",
                    "message": "Starting vLLM reader for the analysis phase (~90s model load)…",
                    "progress": 55.0,
                })
                started = await vllm_lifecycle.ensure_started(
                    should_stop=lambda: self._stopped)
                # ensure_started returns early (False) on stop; distinguish a
                # user stop from a genuine startup failure so we don't waste a
                # degradation warning on a job we're about to end.
                self._raise_if_stopped()  # phase boundary: after vLLM startup
                if not started:
                    # The server never came up. Switch this job to the
                    # in-process reader for the rest of the run so every read
                    # batch skips the doomed vLLM round-trip (and its
                    # connection-refused fallback) entirely.
                    self.team_reader = "local"
                    await self._warn_degraded(
                        "vllm",
                        "vLLM reader did not come up after tracking; bumper "
                        "reads fall back to the slower in-process model.",
                    )

            from web import judge_lifecycle
            if (judge_lifecycle.is_local_jev_url()
                    and (self.team_reader == "jev" or getattr(self.config, "window_labels", False))):
                self._raise_if_stopped()
                try:
                    import gc
                    import torch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                except Exception as e:
                    print(f"  [frc_judge] cache release failed: {e}")
                await self._send_ws({
                    "type": "status", "status": "processing",
                    "message": "Starting local Gemma 4 FRC Judge for bumper & lineup reads…",
                    "progress": 55.0,
                })
                j_started = await judge_lifecycle.ensure_started(
                    should_stop=lambda: self._stopped)
                self._raise_if_stopped()
                if not j_started:
                    await self._warn_degraded(
                        "frc_judge",
                        "Local Gemma 4 FRC Judge did not come up after tracking; "
                        "bumper & lineup reads may fail.",
                    )

            # bumper_color_read (default off: no-op, nothing decoded): build the
            # static-colour background once, before the early seed update.
            await self._setup_bumper_colour_read()

            # Early vision OCR pass at the autonomous start when timer gating succeeds.
            # Seeds the field tracker's slots from this frame so VLM reads bind to
            # slot ids (the same identity the main loop uses).
            early_ocr_source_frame = prompt_source_frame
            # The main per-frame loop doesn't advance self._current_frame
            # until it starts (below), so without this the early pass would
            # log/gate against a stale frame 0 (record_vlm_read diagnostics
            # and the det_gated_vlm_reads archive lookup both key off this).
            self._current_frame = early_ocr_source_frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, early_ocr_source_frame)
            ret, early_ocr_frame = cap.read()
            if ret and self.match_teams:
                print(f"  Early vision OCR on frame {early_ocr_source_frame}...")
                early_overhead = early_ocr_frame[:self.overhead_height, :]
                u_model, u_schema, u_imgsz = self._select_unified_detector("main")
                if u_model is not None:
                    results = _predict_det(
                        u_model, early_overhead, conf=DET_CONF_THRESHOLD,
                        imgsz=u_imgsz,
                    )
                    robots, _u_wholes, _balls, _hubs = u_schema.split_unified(
                        sv.Detections.from_ultralytics(results)
                    )
                    robots = [
                        robot for robot in robots
                        if plausible_bumper_box(robot[0])
                    ]
                elif self.bumper_model is not None:
                    results = self.bumper_model(
                        early_overhead, conf=DET_CONF_THRESHOLD, verbose=False
                    )[0]
                    robots, _balls, _hubs = self.det_schema.split(
                        sv.Detections.from_ultralytics(results)
                    )
                    robots = [
                        robot for robot in robots
                        if plausible_bumper_box(robot[0])
                    ]
                else:
                    results = _predict_det(
                        self.model, early_overhead, conf=DET_CONF_THRESHOLD,
                        imgsz=getattr(self, "main_det_imgsz", None),
                    )
                    detections = sv.Detections.from_ultralytics(results)
                    robots = [
                        (
                            tuple(detections.xyxy[i]),
                            None,
                            (
                                float(detections.confidence[i])
                                if detections.confidence is not None
                                else 1.0
                            ),
                        )
                        for i in range(len(detections))
                        if detections.class_id[i] == 1
                    ]
                early_person_results = self.person_model(
                    early_overhead,
                    classes=[0],
                    conf=DET_CONF_THRESHOLD,
                    verbose=False,
                )[0]
                early_person_dets = sv.Detections.from_ultralytics(
                    early_person_results
                )
                early_person_boxes = [
                    tuple(early_person_dets.xyxy[i])
                    for i in range(len(early_person_dets))
                ]
                robots = reject_person_candidates(
                    robots,
                    early_person_boxes,
                    PERSON_ROBOT_REJECT_COVERAGE,
                )
                early_boxes = [np.asarray(box) for box, _color, _conf in robots]
                early_colors = [color for _box, color, _conf in robots]
                main_view = next((v for v in self.views if v.name == "main"), None)
                if main_view:
                    filtered_early_boxes = []
                    filtered_early_colors = []
                    for box, color in zip(early_boxes, early_colors):
                        if not self._below_robot_tracking_top(
                            main_view, box, early_overhead.shape[0]
                        ):
                            continue
                        cx = (box[0] + box[2]) / 2.0
                        cy = (box[1] + box[3]) / 2.0
                        is_masked = False
                        for (mx, my, mw, mh) in main_view.masks:
                            if mx <= cx <= mx + mw and my <= cy <= my + mh:
                                is_masked = True
                                break
                        if not is_masked:
                            filtered_early_boxes.append(box)
                            filtered_early_colors.append(color)
                    early_boxes = filtered_early_boxes
                    early_colors = filtered_early_colors
                early_rejected = []
                early_field_dets = to_field_detections(
                    early_boxes,
                    self.calib,
                    self.field_dims,
                    colors=early_colors,
                    frame_shape=early_overhead.shape,
                    rejected_out=early_rejected,
                    frac_backstop=self.config.det_frac_backstop,
                    ground_offset_m=self.config.ground_center_offset_m,
                )
                if early_rejected:
                    self.hard_neg_logger.maybe_log(
                        early_overhead, [d.box for d in early_field_dets],
                        early_rejected, view_name="main",
                        frame_num=early_ocr_source_frame,
                    )
                early_dt = self.frame_skip / (self.video_fps or 30.0)
                # bumper_color_read: every early det is main-backed (box set).
                self._apply_bumper_colour_read(
                    early_field_dets, early_ocr_frame, early=True,
                    frame_num=early_ocr_source_frame)
                early_outs = self.field_tracker.update(early_field_dets, {}, early_dt, frame_num=early_ocr_source_frame)
                if TRACKER_TRACE:
                    # Replay input (scripts/replay_field_tracker.py): this
                    # update seeds slots before the first traced loop frame.
                    self._tracker_trace_early = {
                        "frame": early_ocr_source_frame, "dt": float(early_dt),
                        "dets": [{
                            "pos": [round(float(d.pos[0]), 4), round(float(d.pos[1]), 4)],
                            "has_main_box": d.box is not None,
                            "color": d.color, "tid": d.track_id,
                        } for d in early_field_dets]}
                from web.field.fusion import FusedObservation
                early_fused = [FusedObservation(detection=d, evidence=[]) for d in early_field_dets]
                await self._sync_identity_registry_frame(
                    early_fused, [], early_outs, log_frame_num=early_ocr_source_frame)
                early_robots = []
                for t in early_outs:
                    if t.state != "visible" or t.box is None:
                        continue
                    robot = self._get_or_create_slot_track(t.slot_id)
                    robot.alliance = t.alliance
                    robot.field_position = t.pos
                    cx = (t.box[0] + t.box[2]) / 2.0
                    cy = (t.box[1] + t.box[3]) / 2.0
                    robot.last_position = (float(cx), float(cy))
                    early_robots.append((t.slot_id, t.box))
                if early_robots:
                    self.vision_identify_robots(
                        early_overhead,
                        early_robots,
                        boxes_are_bumpers=self.bumper_model is not None,
                        crop_frame=early_ocr_source_frame,
                    )
                    await self._maybe_warn_clef_unavailable()

            first_processing_frame = self.processing_ranges[0][0]
            last_processing_frame = self.processing_ranges[-1][1]
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_processing_frame)

            frame_num = first_processing_frame
            processed_frame_num = 0
            # Joint identity assignment cadence: IDENTITY_INTERVAL processed
            # frames (3 s) at the 5 fps reference -> the tracking fps.
            _identity_interval = max(1, self._scale_frames(IDENTITY_INTERVAL))
            analysis_frame_set = {
                frame
                for start, end in self.processing_ranges
                for frame in range(start, end + 1, self.frame_skip)
            }
            # Record auto paths from the true start (scoreboard indicator or
            # clock-lag estimate), not the late clock start_frame, so the
            # starting positions and first motion are kept.
            auto_core = next(
                (
                    (p.get("true_start_frame", p["start_frame"]), p["end_frame"])
                    for p in self.match_periods
                    if p["label"] == "auto"
                ),
                None,
            )
            previous_processed_source_frame = None
            self._inference_start_time = time.time()

            _loop_t0 = time.perf_counter()
            # stream_analysis prefetch cache (None with the knob OFF: every
            # site below then takes its original inline path).
            _pf = self._analysis_prefetch
            _MISS = _PREFETCH_MISS
            _prev_raw_frame = None
            _prev_raw_fn = -2
            _prev2_raw_frame = None     # fi-2: launch-detector fallback when fi-1 is a copy of fi
            _prev2_raw_fn = -3
            while True:
                with self._stage("loop.decode"):
                    ret, frame = cap.read()
                if not ret:
                    break
                if frame_num > last_processing_frame:
                    break
                
                if frame_num not in analysis_frame_set:
                    if (frame_num + 1) in analysis_frame_set or (frame_num + 2) in analysis_frame_set:
                        _prev2_raw_frame, _prev2_raw_fn = _prev_raw_frame, _prev_raw_fn
                        _prev_raw_frame = frame
                        _prev_raw_fn = frame_num
                    ab = getattr(self, "_airborne_ball_tracker", None)
                    if ab is not None:
                        _t_raw = float(frame_num) / float(self.video_fps or 30.0)
                        if ab.is_high_hz_active(_t_raw):
                            with self._stage("loop.airborne_60hz"):
                                self._step_airborne_high_hz(frame_num, frame)
                        else:
                            self._high_hz_ring.append((frame_num, frame))
                    frame_num += 1
                    continue

                self._evidence_frame = frame_num
                if _pf is not None:
                    _pf.note_loop_frame(frame_num)

                if (
                    previous_processed_source_frame is not None
                    and frame_num - previous_processed_source_frame > self.frame_skip * 2
                ):
                    self.ball_trajectories.clear()
                    self.recent_ball_detections.clear()
                    self._ball_score_cooldown.clear()
                    print(
                        f"  [timer] resumed processing at frame {frame_num}; "
                        "reset transient ball state across skipped gap"
                    )
                
                # Crop overhead portion
                overhead_frame = frame[:self.overhead_height, :]
                
                # Existing 3-class YOLO intentionally feeds fuel/hub detection
                # and their HUD annotations; robots come from the bumper model.
                with self._stage("loop.yolo_main"):
                    detections = _pf.take_main(frame_num) if _pf is not None else _MISS
                    if detections is _MISS:
                        results = _predict_det(
                            self.model, overhead_frame, conf=DET_CONF_THRESHOLD,
                            imgsz=getattr(self, "main_det_imgsz", None),
                        )
                        detections = sv.Detections.from_ultralytics(results)
                
                # Update hub positions (alliance assignment is static from setup)
                self.update_hub_positions(detections)
                
                # ---- Multi-camera field-space tracking ----
                # Views that feed fusion / tracking / identity at this frame: a
                # corner past its active_until_frame (2025 endgame re-tile) is
                # left out of detections, mask evidence, crops and occlusion.
                frame_views = self._frame_views(frame_num)
                per_camera = {}            # cam_name -> [(FieldDetection, crop_b64), ...]
                person_boxes_by_cam = {}   # cam_name -> [boxes] in that cam's pixels
                person_evidence_boxes_by_cam = {}
                
                with self._stage("loop.evidence_build"):
                    # clef_multiframe: lazy crops also carry their source so
                    # the crop buffer can cut the raw band crop (see _LazyCrop).
                    _mf_src = self._clef_mf_enabled()
                    if self.use_mask_tracker:
                        export_scale = self.sam3_export_scale
                        for view in frame_views:
                            paired = []
                            view_raw = self.tracker_raw.get(view.name, {})
                            # Per-view index space: a decimated corner view has no
                            # entry for dropped frames -> clean gap (same as
                            # occlusion), never a stale-box reuse.
                            local_idx = self.tracker_view_source_to_local.get(
                                view.name, {}).get(frame_num)
                        
                            view_frame = view.extract(frame)
                            cal = view.calibration
                            # SAM tracked a top-cropped view; add the excluded rows back
                            # so box y-coords are in full-crop space (what cal/masks expect).
                            top_crop_frac = (getattr(cal, "robot_track_top_crop", 0.0) or 0.0) if ROBOT_TRACK_TOP_CROP_ENABLED else 0.0
                            tracker_y_offset = int(view_frame.shape[0] * top_crop_frac) if top_crop_frac > 0 else 0
                        
                            # Prepare small frame for DINOv2 embedding if robot_embedder is loaded
                            small_frame = None
                            if self.robot_embedder is not None:
                                new_w = int(view_frame.shape[1] * export_scale)
                                new_h = int(view_frame.shape[0] * export_scale)
                                small_frame = cv2.resize(view_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

                            with self._stage("loop.person_det"):
                                person_boxes_all = (
                                    _pf.take_person(frame_num, view.name)
                                    if _pf is not None else _MISS)
                                if person_boxes_all is _MISS:
                                    person_results = self.person_model(
                                        view_frame,
                                        classes=[0],
                                        conf=DET_CONF_THRESHOLD,
                                        verbose=False,
                                    )[0]
                                    pdets = sv.Detections.from_ultralytics(person_results)
                                    person_boxes_all = [
                                        tuple(pdets.xyxy[i]) for i in range(len(pdets))
                                    ]

                            embed_candidates = []
                            for obj_id, info in view_raw.get(local_idx, {}).items():
                                x1, y1, x2, y2 = info["box"]  # 0.5x top-cropped coords
                                fx1, fy1, fx2, fy2 = (x1 / export_scale, y1 / export_scale + tracker_y_offset,
                                                      x2 / export_scale, y2 / export_scale + tracker_y_offset)
                                cx = (fx1 + fx2) / 2.0
                                cy = (fy1 + fy2) / 2.0
                                is_masked = False
                                for (mx, my, mw, mh) in view.masks:
                                    if mx <= cx <= mx + mw and my <= cy <= my + mh:
                                        is_masked = True
                                        break
                                if is_masked:
                                    continue
                                full_box = (fx1, fy1, fx2, fy2)
                                if not reject_person_candidates(
                                    [(full_box, None)],
                                    person_boxes_all,
                                    PERSON_ROBOT_REJECT_COVERAGE,
                                ):
                                    continue
                                # No blocked_zones here: these are tracked masks
                                # (post-seeding evidence); zones gate seeding only.
                                if not filter_field_robot_boxes(
                                    [full_box],
                                    cal,
                                    self.field_dims,
                                    frame_shape=view_frame.shape,
                                    frac_backstop=self.config.det_frac_backstop,
                                    ground_offset_m=self.config.ground_center_offset_m,
                                ):
                                    continue
                                # ground_uv picks the mask's carpet-contact
                                # footprint as the ray origin instead of the
                                # box bottom-center when config.mask_footprint_pos
                                # is on: an extended intake/arm stretches the box
                                # and shifts its bottom-center off the robot's
                                # actual contact. It falls back to the box
                                # bottom-center when there's no mask (selective
                                # mode's TBD-only entries, mask=None) or the
                                # config knob is off. The mask is in 0.5x
                                # top-cropped coords (same space as the box), so
                                # transform the returned point -> full-res
                                # exactly as the box is transformed above.
                                mu, mv = ground_uv(
                                    (x1, y1, x2, y2), info.get("mask"),
                                    self.config.mask_footprint_pos,
                                )
                                uv = (mu / export_scale,
                                      mv / export_scale + tracker_y_offset)
                                # ground_center_offset_m: the contact point is
                                # the robot's NEAR edge from this camera; push
                                # to the footprint centre (no-op when 0).
                                xy = push_from_camera(
                                    cal, cal.image_to_field(uv),
                                    self.config.ground_center_offset_m)
                                corner_weight = corner_detection_weight(
                                    _cam_of(view), xy, self.field_dims
                                )
                                if corner_weight <= 0.0:
                                    continue
                            
                                color = (
                                    self.tracker_obj_color.get(view.name, {}).get(obj_id)
                                    or "unknown"
                                )

                                box_s = None
                                sub_mask = None
                                if small_frame is not None:
                                    # small_frame is the full-crop at 0.5x; index it with the
                                    # offset-corrected box scaled back to 0.5x (== raw box when
                                    # no top-crop is configured).
                                    box_s = (fx1 * export_scale, fy1 * export_scale,
                                             fx2 * export_scale, fy2 * export_scale)
                                    # SAM mask is in raw 0.5x top-cropped coords (same space
                                    # as info["box"]); slice the box region out as a box-local
                                    # mask so the signature covers the robot, not the field.
                                    mask2d = info.get("mask")
                                    if mask2d is not None:
                                        sub_mask = mask2d[int(y1):int(y2), int(x1):int(x2)]
                                        if sub_mask.size == 0:
                                            sub_mask = None
                                # 8th slot: THIS object's evidence (payload:
                                # tracker_prob / det_conf). The FieldDetection
                                # loop below must not read the leaked loop
                                # variable ``info`` (= the view's LAST object,
                                # so every detection got one object's values).
                                embed_candidates.append(
                                    (obj_id, full_box, xy, corner_weight, color,
                                     box_s, sub_mask, info.get("evidence") or {}))

                            # One DINOv2 forward pass for every robot in this view
                            # (embed() is embed_batch([box])[0], so semantics match).
                            det_embeds = [None] * len(embed_candidates)
                            if small_frame is not None and embed_candidates:
                                with self._stage("loop.embed"):
                                    if getattr(self.robot_embedder, "backend", "dinov3") == "s4":
                                        # S4's own crop rule: unmasked, box + 10%
                                        # pad on the FULL-RES view frame (what
                                        # the harvester crops were cut from).
                                        det_embeds = self.robot_embedder.embed_batch(
                                            view_frame,
                                            [c[1] for c in embed_candidates])
                                    else:
                                        det_embeds = self.robot_embedder.embed_batch(
                                            small_frame,
                                            [c[5] for c in embed_candidates],
                                            masks=[c[6] for c in embed_candidates])

                            for (obj_id, full_box, xy, corner_weight, color, box_s,
                                 sub_mask, evidence), det_embed in zip(embed_candidates, det_embeds):
                                robot_crop_b64 = None
                                if small_frame is not None:
                                    robot_crop_b64 = self._masked_robot_crop_b64(
                                        small_frame, box_s, sub_mask)

                                det = FieldDetection(
                                    pos=xy,
                                    color=color,
                                    box=full_box,
                                    score=corner_weight,
                                    track_id=obj_id,
                                    embedding=det_embed,
                                    robot_crop_b64=robot_crop_b64,
                                    # Payload only: SAM per-object confidence for
                                    # this frame (None on the legacy detector path).
                                    tracker_prob=evidence.get("tracker_prob"),
                                    # Payload only: detector box confidence of
                                    # the TBD measurement (selective path only).
                                    det_conf=evidence.get("det_conf"),
                                )

                                # Defer the JPEG encode; only top-K chosen crops resolve.
                                def _enc(_f=view_frame, _b=det.box):
                                    cb = self._bumper_crop_b64(_f, _b, enforce_floor=False)
                                    return cb[0] if cb is not None else None
                                paired.append((det, _LazyCrop(
                                    _enc, src=(view_frame, det.box, False)
                                    if _mf_src else None)))


                            person_boxes = field_adjacent_persons(person_boxes_all, cal, self.field_dims)
                        
                            per_camera[view.name] = paired
                            person_boxes_by_cam[view.name] = person_boxes
                            person_evidence_boxes_by_cam[view.name] = person_boxes_all
                    else:
                        for view in frame_views:
                            # overhead YOLO = main-camera pixels (any main slice)
                            pre = detections if _is_main_cam(view) else None
                            paired, pboxes, raw_pboxes = self._detect_view(
                                view,
                                frame,
                                precomputed_dets=pre,
                                frame_num=frame_num,
                            )
                            per_camera[view.name] = paired
                            person_boxes_by_cam[view.name] = pboxes
                            person_evidence_boxes_by_cam[view.name] = raw_pboxes

                with self._stage("loop.fuse_track"):
                    weights = {v.name: (CORNER_VOTE_WEIGHT if not _is_main_cam(v) else 1.0)
                               for v in frame_views}
                    camera_centers = {
                        v.name: v.calibration.camera_center
                        for v in frame_views
                        if v.calibration.camera_center is not None
                    }

                    def _hub_blocks_camera(camera_name, field_pos):
                        center = camera_centers.get(camera_name)
                        return center is not None and any(
                            occluded_by_hub(center, prism, field_pos)
                            for prism in self.hub_prisms
                        )

                    fused = fuse_detections(
                        per_camera,
                        weights=weights,
                        is_hub_occluded=_hub_blocks_camera,
                        camera_centers=(
                            {name: (float(c[0]), float(c[1]))
                             for name, c in camera_centers.items()}
                            if self.config.fuse_ray_gate else None),
                        ray_cross_m=self.config.fuse_ray_cross_m,
                    )   # list[FusedObservation]

                    # Cross-view merge rate is the health signal for multi-camera
                    # identity: silent fusion failure looks like per-view identity
                    # disagreement downstream (split fused tracks, slot churn).
                    if frame_num - getattr(self, "_last_fusion_log", -(10 ** 9)) >= 600:
                        self._last_fusion_log = frame_num
                        _multi = sum(
                            1 for o in fused if len({m[0] for m in o.members}) > 1)
                        print(f"  [fusion] frame {frame_num}: {len(fused)} fused obs, "
                              f"{_multi} cross-view, "
                              f"{sum(len(d) for d in per_camera.values())} raw dets")
                
                    ev_list = []
                    if self.use_mask_tracker:
                        ev_list = self.fused_registry.assign(fused)
                        # A fused track_id is one physical robot; collapse any same-id
                        # split (e.g. a duplicate corner-camera mask whose projection
                        # slid away) into one observation so it can't seed a phantom
                        # slot (the B1<->B3 churn). Corner identity/bearing evidence is
                        # unioned in, and a lone corner obs (main occluded) still
                        # carries the track — so hand-off between cameras is preserved.
                        _split_m = float(getattr(self.fused_registry, "split_far_m", 0.0))
                        fused, ev_list = merge_same_id_observations(
                            fused, ev_list, main_guard=self.config.merge_main_guard,
                            max_merge_m=_split_m,
                            on_split=(self.fused_registry.split_off
                                      if _split_m > 0 else None))

                    field_dets = [obs.detection for obs in fused]
                    if TRACKER_TRACE and getattr(self, "_bc_ready", False):
                        _trace_pipe_col = [d.color for d in field_dets]
                    # bumper_color_read: re-read main-backed fused detections'
                    # colour from this frame's main view (in place: the fused
                    # obs, tracker, frame evidence and trace see the same
                    # value). After fused_registry.assign — the registry's own
                    # id matching still uses the pipeline colour.
                    if getattr(self, "_bc_ready", False):
                        with self._stage("loop.bumper_colour"):
                            self._apply_bumper_colour_read(field_dets, frame,
                                                           frame_num=frame_num)
                    dt = self.frame_skip / (self.video_fps or 30.0)
                    portals = (self._portal_state
                               if self.config.occlusion_portal else None)
                    if TRACKER_TRACE:
                        # Exact replay inputs (scripts/replay_field_tracker.py):
                        # the occlusion flags this update consumes, dt, portals.
                        _trace_occ = {int(sid): bool((v or {}).get("view_occluded"))
                                      for sid, v in (self._view_flags or {}).items()}
                        # blind_zone_coast: blind flags + the tracker's zone
                        # (re-traced whenever it changes) for an exact replay.
                        _trace_blind = sorted(
                            int(sid) for sid, v in (self._view_flags or {}).items()
                            if (v or {}).get("blind"))
                        _bz = getattr(self.field_tracker, "blind_zone", None)
                        _trace_bz = None
                        if _bz is not None and _bz is not getattr(self, "_trace_bz_last", None):
                            self._trace_bz_last = _bz
                            _trace_bz = _bz.summary()
                        _trace_portals = ({int(sid): [float(x) for x in p]
                                           for sid, p in portals.items()}
                                          if portals else None)
                    track_outs = self.field_tracker.update(
                        field_dets, self._view_flags, dt, portals=portals,
                        frame_num=frame_num)
                    if TRACKER_TRACE:
                        ft = self.field_tracker
                        self._tracker_trace = getattr(self, "_tracker_trace", [])
                        _trace_rec = {
                            "frame": frame_num,
                            "dt": float(dt),
                            "occ": _trace_occ,
                            **({"occ_blind": _trace_blind} if _trace_blind else {}),
                            **({"blind_zone": _trace_bz} if _trace_bz is not None else {}),
                            "portals": _trace_portals,
                            "fused": [{
                                "pos": [round(float(o.detection.pos[0]), 4),
                                        round(float(o.detection.pos[1]), 4)],
                                "cams": sorted({m[0] for m in o.members}),
                                "has_main_box": o.detection.box is not None,
                                "color": o.detection.color,
                                "tid": o.track_id,
                                # bumper_color_read on: the pre-read colour.
                                **({"color_pipe": _trace_pipe_col[_oi]}
                                   if getattr(self, "_bc_ready", False) else {}),
                            } for _oi, o in enumerate(fused)],
                            "tracks": [{
                                "slot": t.slot_id, "label": self._slot_label(t.slot_id),
                                "pos": [round(float(t.pos[0]), 4), round(float(t.pos[1]), 4)],
                                "state": t.state, "corner_only": t.corner_only,
                            } for t in track_outs],
                            "det_to_slot": {int(k): int(v) for k, v in ft.last_det_to_slot.items()},
                            "events": [dict(e) for e in ft.binding_events],
                            # colourless_stationary_gate: fused det indices
                            # excluded from this update (key absent when off).
                            **({"gated": list(ft.last_gated_det_indices)}
                               if getattr(ft, "colourless_stationary_gate", False)
                               else {}),
                            # fused_split_far: this frame's far-split counts
                            # (keys unbound / obs split off; absent when off).
                            **({"fused_split": dict(self.fused_registry.last_frame_split)}
                               if self.use_mask_tracker and float(getattr(
                                   self.fused_registry, "split_far_m", 0.0)) > 0
                               else {}),
                            # Raw per-camera detections BEFORE fusion — shows whether a
                            # robot vanished from detection itself (SAM3 gave up / occluded /
                            # left frame) vs was detected but lost in fusion/tracking.
                            "raw": {cam: [{
                                "pos": [round(float(d.pos[0]), 4), round(float(d.pos[1]), 4)],
                                "color": d.color, "has_box": d.box is not None,
                                "tid": d.track_id, "score": round(float(d.score or 1.0), 2),
                            } for (d, _crop) in dets] for cam, dets in per_camera.items()},
                        }
                        if not self._tracker_trace:
                            # First record: tracker construction + the untraced
                            # early-OCR update, so a replay starts from the
                            # same state (scripts/replay_field_tracker.py).
                            _trace_rec["tracker_cfg"] = ft.config_dict()
                            _trace_rec["early"] = getattr(
                                self, "_tracker_trace_early", None)
                        self._tracker_trace.append(_trace_rec)
                    try:
                        self._record_frame_evidence(
                            fused,
                            frame_num,
                            person_evidence_boxes_by_cam.get(
                                self._main_view_name_at(frame_num), []),
                        )
                    except Exception as e:
                        await self._warn_degraded(
                            "frame_evidence",
                            f"Frame evidence recording failed ({e}); backward "
                            f"re-resolution will be incomplete for this run.",
                        )
                    await self._sync_identity_registry_frame(
                        fused, ev_list, track_outs,
                        main_person_boxes=person_evidence_boxes_by_cam.get(
                            self._main_view_name_at(frame_num), []),
                        log_frame_num=frame_num)

                    # 5. Resolve occlusion from every posed camera and merge: a track
                    #    is occluded only if occluded in ALL posed cameras.
                    occ_input = [{"slot_id": t.slot_id, "pos": t.pos, "box": t.box}
                                 for t in track_outs]
                    posed = [v for v in frame_views
                             if v.calibration.camera_center is not None]
                    self._occ_by_cam = {
                        v.name: resolve_occlusion(
                            v.calibration, occ_input,
                            person_boxes_by_cam.get(v.name, []), self.hub_prisms,
                            out_of_view=self._blind_out_of_view(posed, v))
                        for v in posed
                    }
                    self._occ = _merge_occlusion(list(self._occ_by_cam.values()))
                    self._view_flags = self._occ   # feed forward to next frame's tracker

                    if self.config.occlusion_portal:
                        self._update_portals(track_outs, dt)

                    # 6. Sync RobotTracks by slot_id and build the box list for HUD/VLM.
                    # Mirror each slot's fused-track appearance embedding (kept in the
                    # FusedTrackRegistry, keyed by fused id) onto its RobotTrack. Without
                    # this the per-slot appearance_embedding stays None on the field path,
                    # so the appearance gallery never deposits or queries anything.
                    slot_to_embedding = {}
                    slot_to_robot_crop = {}  # slot -> latest masked whole-robot crop (main cam)
                    fresh_emb_slots = set()  # slots whose embedding was refreshed THIS frame
                    if self.use_mask_tracker and self.field_tracker is not None:
                        for tid, slot in self.field_tracker._id_to_slot.items():
                            emb = self.fused_registry.get_embedding(tid)
                            if emb is not None:
                                slot_to_embedding[slot] = emb
                        fresh_emb_slots = self._fresh_embedding_slots(fused)
                        # Mirror the main-camera robot crop behind that embedding so the
                        # gallery / replay-review UI can show the whole robot.
                        for obs in fused:
                            if obs.track_id is None:
                                continue
                            slot = self.field_tracker._id_to_slot.get(obs.track_id)
                            if slot is None:
                                continue
                            for cam, det_id in obs.members:
                                if not _is_main_cam(cam):
                                    continue
                                md = next((d for (d, _) in per_camera.get(cam, [])
                                           if d.track_id == det_id), None)
                                if md is not None and md.robot_crop_b64:
                                    slot_to_robot_crop[slot] = md.robot_crop_b64
                                break

                tracked_robot_boxes = []  # (slot_id, box) for visible tracks
                for t in track_outs:
                    robot = self._get_or_create_slot_track(t.slot_id)
                    robot.alliance = t.alliance  # slot (bumper-color) alliance wins
                    robot.field_position = t.pos  # field meters, for consumers that want it
                    robot.last_tracker_prob = t.tracker_prob
                    _emb = slot_to_embedding.get(t.slot_id)
                    if _emb is not None:
                        robot.appearance_embedding = _emb
                        if t.slot_id in fresh_emb_slots:
                            robot.last_embedding_frame = frame_num
                    _crop = slot_to_robot_crop.get(t.slot_id)
                    if _crop:
                        robot.appearance_crop_b64 = _crop
                    if t.state == "visible" and t.box is not None:
                        cx = (t.box[0] + t.box[2]) / 2.0
                        cy = (t.box[1] + t.box[3]) / 2.0
                        robot.last_position = (float(cx), float(cy))  # pixel space (scoring)
                        robot.positions_history.append((processed_frame_num, float(cx), float(cy)))
                        robot.last_seen_frame = frame_num
                        tracked_robot_boxes.append((t.slot_id, t.box))
                        if auto_core and auto_core[0] <= frame_num <= auto_core[1]:
                            # Per-sample quality signals (payload only). `_occ` is
                            # the merged occlusion dict keyed by slot_id; it may be
                            # one frame stale (background-task schedule) — an honest
                            # approximation for path-quality metrics. Store the
                            # occlusion cause string when the bumper is occluded,
                            # else None; tracker_prob is the SAM confidence of the
                            # detection that measured this slot (None if absent),
                            # det_conf the detector box confidence behind it.
                            # Visible-only branch, so both are this frame's.
                            _occ_slot = (self._occ or {}).get(t.slot_id) or {}
                            _tp = t.tracker_prob
                            _dc = t.det_conf
                            self.autonomous_paths[self._slot_label(t.slot_id)].append({
                                "frame_num": frame_num,
                                "timestamp": round(
                                    frame_num / (self.video_fps or 1.0), 4
                                ),
                                "field_pos": [
                                    round(float(t.pos[0]), 4),
                                    round(float(t.pos[1]), 4),
                                ],
                                "corner_only": bool(t.corner_only),
                                "occluded": (_occ_slot.get("cause")
                                             if _occ_slot.get("bumper_occluded")
                                             else None),
                                "tracker_prob": (round(float(_tp), 4)
                                                 if _tp is not None else None),
                                "det_conf": (round(float(_dc), 4)
                                             if _dc is not None else None),
                            })
                    # Coasting tracks keep their stale last_position untouched.

                if self._clef_mf_enabled():
                    # Multi-frame Clef reads: buffer this frame's raw band
                    # crops per identity, AFTER the identity<->slot mapping
                    # and occlusion flags for this frame are settled and
                    # BEFORE the read is scheduled (the newest buffered frame
                    # is then the read's own crop frame).
                    with self._stage("loop.crop_buffer"):
                        try:
                            self._clef_mf_push(fused, frame_num)
                        except Exception as e:
                            # Optional feature: never kill the job. Start the
                            # buffer over (no stale continuity assumptions).
                            if not getattr(self, "_mf_push_warned", False):
                                self._mf_push_warned = True
                                print(f"  [clef-mf] crop-buffer push failed ({e!r}); "
                                      "buffer reset, reads fall back to single crops "
                                      "until it refills")
                            self._crop_buffer = None
                            self._mf_state = None

                with self._stage("loop.vlm"):
                    # VLM — read bumper numbers on a time interval. Qwen3-VL is LOCAL and
                    # free, so there's no per-match call cap (the old 20-call budget was a
                    # paid-API leftover). We schedule VLM reads per-identity based on match seconds.
                    # The clock is the source-video seconds of THIS frame (frame_num):
                    # the read pass stamps its crop frame (= this frame_num) in the
                    # same units, and _current_frame still holds the previous
                    # processed frame here (assigned at loop END), one stride stale.
                    # VLM_READ_CLOCK_FIX=0 restores processed_frame_num/fps.
                    current_match_time = self._read_clock_sec(frame_num, processed_frame_num)
                    due_priorities = self._collect_due_vlm_reads(current_match_time)
                    if bool(fused) and len(due_priorities) > 0:
                        # Single-flight background schedule (see the method): the
                        # read pass no longer blocks frame processing — it runs
                        # as an event-loop task while the loop keeps decoding.
                        # _current_frame is assigned at loop END, so here it
                        # still holds the previous processed frame; frame_num is
                        # the frame `fused`'s crops were cut from and the key
                        # _identity_log uses.
                        self._schedule_vlm_pass(
                            fused, due_priorities, crop_frame=frame_num)

                    if getattr(self.config, "equipment_adjudicate", False):
                        # Position history feeds track_is_static; only paid
                        # for when the adjudication knob is on.
                        for ident in self.identity_registry.get_active_identities():
                            _st = self._get_slot_track_if_exists(ident.active_slot)
                            _p = getattr(_st, "field_position", None)
                            if _p is not None:
                                self._ident_pos_history.setdefault(
                                    ident.identity_id,
                                    deque(maxlen=self._scale_frames(600))
                                ).append((current_match_time, float(_p[0]), float(_p[1])))
                        self._maybe_schedule_adjudication(current_match_time)

                with self._stage("loop.drift_monitor"):
                    if (self._drift_monitor is not None and not self._drift_warned
                            and self._drift_monitor.due(current_match_time)):
                        # camera_segments: the main slice active at this frame
                        # with its own calibration (none in a main gap).
                        main_view = self._main_view_at(frame_num)
                        _drift_cal = self._main_calib_at(frame_num)
                        if main_view is not None and _drift_cal is not None:
                            main_crop = main_view.extract(frame)
                            detected = detect_tags(main_crop)
                            err_m, ntags = tag_alignment_error(_drift_cal, detected, self.field_model)
                            self._drift_monitor.record(current_match_time, err_m, ntags)
                            if self._drift_monitor.drifted:
                                self._drift_warned = True
                                if self.match_key:
                                    field_store.record_drift(self.event_key, self.camera,
                                                             self.match_key, err_m,
                                                             self._calib_version_id)
                                await self._warn_degraded(
                                    "calib_drift",
                                    f"Calibration drifted mid-match (~{err_m:.2f} m at "
                                    f"t={current_match_time:.0f}s): positions after this point "
                                    "are suspect; recalibrate before the next match.")

                if processed_frame_num % _identity_interval == 0:
                    self.assign_teams_from_votes()
                    self.audit_overturn_confirmations()
                    # Cadence is by processed index, but the row is stamped with
                    # the SOURCE frame like every other diagnostic row and
                    # _identity_log (last_seen/last_embedding are source frames).
                    self._emit_diagnostic_snapshot(frame_num)

                # Ball trajectory tracking — link ball detections across frames
                # and detect when balls enter hubs (with trajectory-based shooter ID)
                self.update_ball_trajectories(detections, processed_frame_num)
                
                # OCR AUTHORITATIVE SCORING:
                # a single valid OCR read (close to previous read) becomes the score.
                # Trajectories are used only for per-robot attribution.
                with self._stage("loop.ocr"):
                    if processed_frame_num >= 10 and processed_frame_num % OCR_FRAME_INTERVAL == 0:
                        if processed_frame_num <= 20:
                            print(f"  [DEBUG] OCR regions: {self.ocr_regions}")
                            print(f"  [DEBUG] overhead_frame shape: {overhead_frame.shape}")
                        for alliance in ["blue", "red"]:
                            ocr_val = (_pf.take_ocr(frame_num, alliance)
                                       if _pf is not None else _MISS)
                            if ocr_val is _MISS:
                                ocr_val = self.ocr_score(overhead_frame, alliance)
                            if processed_frame_num <= 50:
                                print(f"  [DEBUG] OCR {alliance}: {ocr_val}")
                            ocr_val = self._score_ocr[alliance].accept(
                                ocr_val, frame_num / self.video_fps)
                            if ocr_val is not None:
                                current = self.alliance_scores[alliance]
                                if ocr_val != current:
                                    if ocr_val > current:
                                        # OCR says we undercounted — add missing goals and attribute.
                                        missing = ocr_val - current
                                        timestamp = frame_num / self.video_fps
                                        if not self._attribute_ocr_delta(
                                            alliance, missing, frame_num, processed_frame_num, timestamp
                                        ):
                                            for _ in range(missing):
                                                self.attribute_score(alliance, processed_frame_num, timestamp)
                                        self.alliance_scores[alliance] = ocr_val
                                        print(f"  OCR authoritative [{alliance}]: {current} -> {ocr_val} (+{missing} attributed)")
                                    elif ocr_val < current:
                                        # OCR says we overcounted — adjust down immediately.
                                        self.alliance_scores[alliance] = ocr_val
                                        self._adjust_robot_scores_down(alliance, ocr_val)
                                        print(f"  OCR authoritative [{alliance}]: {current} -> {ocr_val} (corrected down)")
                
                with self._stage("loop.floor_fuel"):
                    self._step_floor_fuel(
                        frame_num, frame, tracked_robot_boxes, per_camera, track_outs,
                        prev_frame=(_prev_raw_frame if _prev_raw_fn == frame_num - 1 else None),
                        prev2_frame=(_prev2_raw_frame if _prev2_raw_fn == frame_num - 2 else None),
                    )
                if getattr(self, "_floor_fuel_err_pending", None):
                    await self._flush_floor_fuel_warnings()
                if (frame_num + 1) in analysis_frame_set or (frame_num + 2) in analysis_frame_set:
                    _prev2_raw_frame, _prev2_raw_fn = _prev_raw_frame, _prev_raw_fn
                    _prev_raw_frame = frame.copy()
                    _prev_raw_fn = frame_num
                else:
                    _prev_raw_frame = _prev2_raw_frame = None
                    _prev_raw_fn, _prev2_raw_fn = -2, -3

                with self._stage("loop.hud"):
                    # hud_post_render: what is drawn is also recorded (draw list).
                    _draw_line = {} if self._replay_draw_list else None
                    annotated_frame = self._live_hud(
                        overhead_frame, frame, detections, tracked_robot_boxes,
                        track_outs, per_camera, fused, frame_num, draw_line=_draw_line)

                with self._stage("loop.replay"):
                    # --- Replay recording: capture the composited HUD frame + metadata
                    try:
                        if not self._replay.is_open:
                            eff_fps = (self.video_fps / self.frame_skip) if (self.video_fps and self.frame_skip) else 8.0
                            self._replay.open_lazy(annotated_frame, eff_fps, REPLAYS_DIR / self.job_id)
                        self._replay.add_frame(annotated_frame, {
                            "frame_num": frame_num,
                            "scores": dict(self.alliance_scores),
                            "robots": [
                                {
                                    "slot": self._slot_label(t.slot_id),
                                    "alliance": t.alliance,
                                    "team_number": self._get_display_team_number(self._get_or_create_slot_track(t.slot_id)),
                                    "confirmed": self._get_or_create_slot_track(t.slot_id).team_number_confirmed,
                                    "field_pos": [float(t.pos[0]), float(t.pos[1])] if t.pos is not None else None,
                                    # Payload: per-point model confidence. A
                                    # coasting point has no measurement (TrackOut
                                    # keeps the last one's values), so both are
                                    # None unless visible.
                                    "state": t.state,
                                    **_replay_confs(t),
                                }
                                for t in track_outs if t.state != "empty"
                            ],
                        }, draw=_draw_line)
                    except Exception as e:
                        print(f"[replay] frame record error: {e}")

                # Stream frame data via the latest-only queue: build display
                # rows and encode only when a send is due, and never wait on
                # the client.
                with self._stage("loop.ws_emit"):
                    if self.websocket and self._frame_stream_due(time.perf_counter()):
                        robots_data = self._canonical_robot_rows()
                        events_data = self._recent_events_data()
                        _, buffer = cv2.imencode(
                            '.jpg', annotated_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, self.config.frame_stream_jpeg_quality])
                        frame_b64 = base64.b64encode(buffer).decode('utf-8')
                        # Only stream the VLM crops on frames where a fresh batch exists,
                        # to avoid resending the same images every frame.
                        ocr_crops_payload = self.last_ocr_crops if self._ocr_crops_dirty else None
                        self._ocr_crops_dirty = False
                        self._enqueue_frame_payload(jsonify({
                            "type": "frame",
                            "frame_num": frame_num,
                            "processed_frame_num": processed_frame_num,
                            "total_frames": self.total_frames,
                            "fps": self.video_fps,
                            "frame_data": frame_b64,
                            "backend": self.tracking_backend,
                            "scores": self.alliance_scores,
                            "robots": robots_data,
                            "scoring_events": events_data,
                            "ocr_crops": ocr_crops_payload,
                            "vlm_status": self.vlm_status,
                        }))

                self._current_frame = frame_num
                previous_processed_source_frame = frame_num

                if self._stopped:
                    break

                if self._paused:
                    self._pause_frame = self._current_frame
                    loop = asyncio.get_running_loop()
                    last_status_sent = 0.0
                    while self._paused and not self._stopped:
                        now = loop.time()
                        if self.websocket and (now - last_status_sent >= 1.0):
                            self._enqueue_ws("status", {
                                "type": "status",
                                "status": "paused",
                                "frame_num": self._pause_frame
                            })
                            last_status_sent = now
                        await asyncio.sleep(0.1)

                    if self._stopped:
                        break
                
                frame_num += 1
                processed_frame_num += 1
            
            # stream_analysis: stop the prefetch worker and record its hit
            # stats (no-op when the knob is OFF).
            await self._finish_analysis_prefetch()

            # Drain the in-flight background VLM pass (if any) BEFORE finalizing:
            # its votes must land before assign_teams_from_votes/finalization
            # runs. Awaited, not cancelled — reached on normal break and on the
            # self._stopped break above.
            await self._drain_vlm_task()

            _adj = self._adjudicate_task
            if _adj is not None:
                try:
                    if not _adj.done():
                        await _adj
                    elif _adj.exception():
                        print(f"  Adjudication pass failed (drain): {_adj.exception()}")
                except Exception as e:
                    print(f"  Adjudication pass failed (drain): {e}")
                finally:
                    self._adjudicate_task = None

            # Clef reads/tokens/cost into timings (+ one summary line) before
            # the complete payload is built. No-op for other readers.
            self._finalize_clef_usage()
            # bumper_color_read counters (no-op when the knob is off).
            self._finalize_bumper_colour_stats()

            # Fold the per-stage accumulators into timings as flat "loop.<stage>"
            # keys (survive the end-of-job round pass) and print one hot-path line.
            # The parts of one floor_fuel step ("loop.floor_fuel/<part>": the
            # job's own sections plus the trackers' tracker.* / launch.* keys)
            # sit inside loop.floor_fuel and get their own line.
            for _k, _v in (getattr(self, "_floor_fuel_perf", None) or {}).items():
                self._loop_stage_s["loop.floor_fuel/" + _k] += _v
            for _k, _v in sorted(self._loop_stage_s.items(), key=lambda kv: -kv[1]):
                self.timings[_k] = round(_v, 2)
            if self._loop_stage_s:
                _tot = time.perf_counter() - _loop_t0
                _top = {k: v for k, v in self._loop_stage_s.items() if "/" not in k}
                _acct = sum(v for k, v in _top.items()
                            if k not in ("loop.person_det", "loop.embed", "loop.crop_encode",
                                         "loop.bumper_colour"))  # nested inside evidence_build / fuse_track
                print("  [profile] analysis loop stages (s): "
                      + ", ".join(f"{k.split('.',1)[1]}={v:.1f}" for k, v in sorted(_top.items(), key=lambda kv: -kv[1]))
                      + f" | accounted {_acct:.1f}/{_tot:.1f}s")
                _ff = {k.split("/", 1)[1]: v for k, v in self._loop_stage_s.items()
                       if k.startswith("loop.floor_fuel/")}
                if _ff:
                    print("  [profile] floor_fuel parts (s): "
                          + ", ".join(f"{k}={v:.1f}" for k, v in sorted(_ff.items(), key=lambda kv: -kv[1])))
            self.timings["analysis_loop"] = round(time.perf_counter() - _loop_t0, 2)
            self.timings["total"] = round(time.perf_counter() - self._proc_t0, 2)
            self.detection_archive.close()
            self.status = "completed"

            # Offline RTS smoothing of autonomous_paths. Placed here — after the
            # tracking loop, before the WS "complete" send — so the post-match
            # summary the client receives and the persisted replay artifact are
            # smoothed from one place (no client-vs-meta.json divergence);
            # per-frame live rendering during the loop stayed causal. The later
            # gated _reresolve_replay_frames/filter_paths_by_dropped pass
            # composes correctly: it filters the already-smoothed dict in
            # place, so dropped ranges still get removed, interpolated samples
            # included.
            if self.config.rts_smooth and self.field_tracker is not None:
                # Offline pass: never let a smoothing failure kill a job that
                # already finished tracking.
                try:
                    from web.field.smoother import (Q_ACCEL, smooth_history,
                                                    apply_smoothed_paths)
                    stats = apply_smoothed_paths(
                        self.autonomous_paths,
                        # Same process noise as the live slots' KF (fps-
                        # relative; Q_ACCEL at 5 fps).
                        smooth_history(self.field_tracker.history,
                                       q=getattr(self.field_tracker, "kf_q", Q_ACCEL)),
                        self._slot_label,
                        self.video_fps or 1.0)
                    print(f"  [rts] smoothed autonomous_paths "
                          f"(label: replaced, inserted): {stats}")
                except Exception as e:
                    print(f"  [rts] smoothing failed, exporting causal paths: {e}")

            # Deliver any in-flight frame before the complete message.
            await self._stop_ws_senders(drain=True)
            await self._send_ws(jsonify({
                "type": "complete",
                "total_frames": self.total_frames,
                "robots": self._canonical_robot_rows(),
                "scoring_events": self._recent_events_data(),
                "final_scores": self.alliance_scores,
                "periods": self.match_periods,
                "autonomous_paths": dict(self.autonomous_paths),
                "processing_sec": self.timings.get("total"),
                "timings": self.timings,
                "degradation_warnings": getattr(self, "degradation_warnings", []),
                # A/B provenance: every knob that differed from the code default.
                "config": self.config.non_defaults(),
                "corner_calibration": getattr(self, "_corner_calib_outcomes", {}),
            }))
        
        except (JobStopped, TrackStopped):
            # User pressed STOP before the analysis loop began (every
            # _raise_if_stopped poll and the tracker's TrackStopped fire only
            # in the pre-loop phases; the analysis loop itself stops via its
            # own `if self._stopped: break`, which finalizes with partial
            # results and never raises). Terminal `error` state with the
            # standard error message, same websocket path as other job errors.
            # The finally below still runs all cleanup.
            self.status = "error"
            self.error = "Stopped by user"
            print("  process_video: stopped by user before the analysis loop")
            await self._send_ws({
                "type": "error",
                "error": self.error,
            })
        except Exception as e:
            self.status = "error"
            self.error = str(e)
            import traceback
            print(f"ERROR in process_video: {e}")
            print(traceback.format_exc())
            await self._send_ws({
                "type": "error",
                "error": str(e)
            })
        finally:
            # Defensive drain for the exception path (the normal path already
            # drained before finalizing): don't orphan an in-flight background
            # VLM task. Idempotent — a no-op once _vlm_task is None.
            try:
                await self._drain_vlm_task()
            except Exception:
                pass
            # Same idea for the observe-only adjudication task: don't let an
            # exception-triggered teardown orphan it. This is the failure
            # path, so we cancel rather than await (awaiting could block
            # teardown up to the 120s HTTP timeout).
            try:
                _adj = self._adjudicate_task
                if _adj is not None:
                    if not _adj.done():
                        _adj.cancel()
                    else:
                        exc = _adj.exception()
                        if exc is not None:
                            print(f"  Adjudication pass failed (teardown): {exc}")
            except Exception:
                pass
            finally:
                self._adjudicate_task = None
            # Leave the GPU clean for whatever runs next: the vLLM server is
            # only needed during this job's analysis phase, and the next
            # job's tracking would have to stop it anyway.
            if getattr(self.config, "vllm_phase_exclusive", False):
                try:
                    from web import vllm_lifecycle
                    await vllm_lifecycle.ensure_stopped()
                except Exception as e:
                    print(f"  [vllm] post-job stop failed: {e}")
            if getattr(self.config, "judge_phase_exclusive", True):
                try:
                    from web import judge_lifecycle
                    if judge_lifecycle.is_local_jev_url():
                        await judge_lifecycle.ensure_stopped()
                except Exception as e:
                    print(f"  [frc_judge] post-job stop failed: {e}")
            try:
                await self._stop_ws_senders(drain=False)
            except Exception:
                pass
            try:
                self.diagnostic.close()
            except Exception:
                pass
            try:
                self.detection_archive.close()
            except Exception:
                pass
            self._close_log_file()
            if cap is not None:
                cap.release()
            # stream_analysis worker: a stop/error before the loop finished
            # must not leave it decoding + detecting in the background.
            _pf_left = getattr(self, "_analysis_prefetch", None)
            if _pf_left is not None:
                _pf_left.cancel()
                _pf_left.clear()
            # Sweep per-view frame-export tempdirs a mid-phase stop (or any
            # exception) left behind: the per-view propagation loop only cleans
            # the view it just finished, so a JobStopped/TrackStopped raised
            # during export or an early view would otherwise strand the rest
            # for GC-time finalizers. cleanup() on an already-cleaned dir is a
            # no-op failure we swallow.
            for _vd in (getattr(self, "_view_export_dirs", None) or {}).values():
                try:
                    _vd.cleanup()
                except Exception:
                    pass
            self._view_export_dirs = None
            # sam3_parallel_views: drop extra predictors a mid-phase stop or
            # exception left resident (normal runs already cleared them).
            self._sam3_extra_trackers = []
            # Clef usage for errored/stopped runs that never reached the
            # success-path call (idempotent; no-op for other readers).
            try:
                self._finalize_clef_usage()
            except Exception as e:
                print(f"  [clef] usage summary failed: {e}")
            try:
                self._finalize_bumper_colour_stats()
            except Exception as e:
                print(f"  [bumper-colour] summary failed: {e}")
            # Finalize processing timings (covers partial/errored runs the success
            # path never reached) and round to 2 decimals for display/storage.
            timings = getattr(self, "timings", {}) or {}
            if "total" not in timings and getattr(self, "_proc_t0", None) is not None:
                timings["total"] = round(time.perf_counter() - self._proc_t0, 2)
            timings = {k: round(v, 2) for k, v in timings.items()}
            self.timings = timings
            try:
                _churn_line, _churn = self._identity_churn_summary()
                print(f"  {_churn_line}")
                self.identity_diagnostics.gauge("identity_churn", _churn)
            except Exception as e:
                print(f"  [identity] churn summary failed: {e}")
            try:
                self._record_fused_ids_summary()
            except Exception as e:
                print(f"  [fused-ids] summary failed: {e}")
            try:
                rec = getattr(self, "_replay", None)
                if rec is not None and rec.is_open:
                    status = "complete" if self.status == "completed" else "partial"
                    from web.field.identity_resolve import label_share as _label_share
                    blue_teams = [self.robot_tracks[s].team_number for s in sorted(self.robot_tracks)
                                  if self.robot_tracks[s].alliance == "blue"]
                    red_teams = [self.robot_tracks[s].team_number for s in sorted(self.robot_tracks)
                                 if self.robot_tracks[s].alliance == "red"]
                    summary = {
                        "match_label": Path(str(self.video_path)).stem,
                        "blue_score": self.alliance_scores.get("blue", 0),
                        "red_score": self.alliance_scores.get("red", 0),
                        "robots": [r for f in rec.frames[:1] for r in f["robots"]],
                        "processing_sec": timings.get("total"),
                        "timings": timings,
                        "periods": self.match_periods,
                        "processing_ranges": self.processing_ranges,
                        "timer_gate_fallback": self.timer_gate_fallback,
                        "timer_gate_fallback_reason": self.timer_gate_fallback_reason,
                        "autonomous_paths": dict(self.autonomous_paths),
                        # Provenance for the offline tools (event-lineup spec 5b):
                        # config = non-default knobs, stopped, calibration_version.
                        **self._replay_provenance(),
                    }
                    if self._replay_draw_list:
                        try:
                            summary["hud_static"] = self._hud_static()
                        except Exception as e:
                            print(f"[hud-render] hud_static not recorded: {e}")
                    self.identity_diagnostics.gauge(
                        "identity_count", len(self.identity_registry.identities)
                    )
                    self.identity_diagnostics.gauge(
                        "unresolved_occlusion_groups",
                        len(self.co_occlusion_tracker.get_active_events()),
                    )
                    self.identity_diagnostics.gauge(
                        "deferred_attributions", len(self.deferred_attributions)
                    )
                    if BACKWARD_CONFIRM_ENABLED:
                        try:
                            self._reresolve_replay_frames()
                            # Re-resolution may have dropped phantom/alien path
                            # segments; refresh the snapshot built before it ran.
                            summary["autonomous_paths"] = dict(self.autonomous_paths)
                            # Whole-match per-slot labels (global resolve) replace
                            # the every-track-ever team lists (qm11: 575 entries).
                            _fsm = getattr(self, "_final_slot_meta", None)
                            if _fsm:
                                blue_teams = [_fsm.get(s, {}).get("team_number") for s in range(3)]
                                red_teams = [_fsm.get(s, {}).get("team_number") for s in range(3, 6)]
                                # Per-slot label + how strongly the evidence
                                # backs it (share of the slot's team score)
                                # and the runner-up, for the review list.
                                _sls = getattr(self, "_slot_label_scores", None) or {}
                                summary["slot_labels"] = [
                                    {"slot": s, "slot_label": self._slot_label(s),
                                     "team_number": _fsm.get(s, {}).get("team_number"),
                                     **_label_share(_sls.get(s),
                                                    _fsm.get(s, {}).get("team_number"))}
                                    for s in range(6)]
                        except Exception as e:
                            print(f"[backward-confirm] re-resolution skipped: {e}")
                    # window_labels knob: its own guard, so a failure here is
                    # never reported as (or undoes) the re-resolve above.
                    try:
                        await self._apply_window_labels(rec, summary, timings)
                    except Exception as e:
                        print(f"[window-labels] skipped: {e}")
                    # label_fill knob: the last naming pass, on the final
                    # labels (before fuel attribution reads them). Own guard.
                    try:
                        self._apply_label_fill(rec, summary)
                    except Exception as e:
                        print(f"[label-fill] skipped: {e}")
                    # announcer knob: after window labels (which has usually
                    # started the local judge already); never raises, a failure
                    # is a degradation warning that rides with the replay.
                    try:
                        await self._apply_announcer(status, summary, timings)
                    except Exception as e:
                        print(f"[announcer] skipped: {e}")
                    if TRACKER_TRACE and getattr(self, "_tracker_trace", None):
                        try:
                            Path("/tmp/frc-tracker-trace.json").write_text(
                                json.dumps(self._tracker_trace))
                            print(f"[tracker-trace] wrote {len(self._tracker_trace)} "
                                  "frames -> /tmp/frc-tracker-trace.json")
                        except Exception as e:
                            print(f"[tracker-trace] write failed: {e}")
                    self._save_floor_fuel(REPLAYS_DIR / self.job_id, summary,
                                          replay_frames=rec.frames)
                    # output_center_push_m: LAST position edit before meta.json,
                    # after identity, window labels and fuel attribution (those
                    # join replay rows with raw live positions).
                    try:
                        self._apply_output_center_push(rec, summary)
                    except Exception as e:
                        print(f"[output-push] skipped: {e}")
                    # Every degradation warning rides with the replay, the
                    # post-job ones included (window labels runs after the
                    # "complete" message went out), so a batch or a later
                    # review can see a run that only looks clean.
                    summary["degradation_warnings"] = [
                        dict(w) for w in (getattr(self, "degradation_warnings", None) or [])]
                    artifacts = rec.finalize(
                        status=status,
                        summary=summary,
                        diagnostics=getattr(self, "identity_diagnostics", None),
                    )
                    import json as _json
                    from datetime import datetime as _dt
                    await database.insert_replay({
                        "id": self.job_id,
                        "created_at": _dt.now().isoformat(timespec="seconds"),
                        "label": Path(str(self.video_path)).stem,
                        "event_key": self.event_key, "match_key": self.match_key, "comp_level": None,
                        "blue_score": self.alliance_scores.get("blue", 0),
                        "red_score": self.alliance_scores.get("red", 0),
                        "blue_teams": _json.dumps(blue_teams),
                        "red_teams": _json.dumps(red_teams),
                        "source_video_path": str(self.video_path),
                        "processing_sec": timings.get("total"),
                        "timings": _json.dumps(timings),
                        **artifacts,
                        **self._replay_row_render_fields(),
                    })
                    print(f"[replay] saved replay {self.job_id}: {artifacts['frame_count']} frames, status={status}")
                    # robot_height_sidecar: needs the closed draw log (rec.finalize);
                    # off the event loop, swallows its own errors.
                    try:
                        await asyncio.to_thread(self._save_robot_height_sidecar,
                                                REPLAYS_DIR / self.job_id, status, rec.frames)
                    except Exception as e:
                        print(f"[robot-height] sidecar failed (job unaffected): {e}")
                    # RoboRecon auto-push is scheduled once the identity rows +
                    # segments are saved (below): the scouting loader reads the
                    # segments and its fingerprint-keyed cache would otherwise
                    # keep a load without them.
                    self._roborecon_push_pending = bool(status == "complete" and self.match_key)
                    # gdrive_upload: upload once the identity rows exist (below),
                    # since the per-match export reads them.
                    try:
                        self._gdrive_after_finalize = (
                            status == "complete" and bool(self.match_key)
                            and bool(getattr(self.config, "gdrive_upload", False)))
                        self._gdrive_video_path = artifacts.get("video_path")
                    except Exception as e:
                        self._gdrive_after_finalize = False
                        print(f"[gdrive] upload not queued: {e}")
                    # hud_post_render: render once the identity rows exist (below).
                    self._replay_render_pending = bool(self._replay_draw_list)
            except Exception as e:
                print(f"[replay] finalize error: {e}")
            try:
                if self._pending_gallery_rows:
                    await database.insert_gallery_exemplars(self._pending_gallery_rows)
                    print(f"  Appearance gallery: persisted {len(self._pending_gallery_rows)} "
                          f"new exemplars for {self.event_key}")
                    self._pending_gallery_rows = []
            except Exception as e:
                print(f"  Appearance gallery flush failed ({e})")
            try:
                identity_rows = []
                crop_rows = []
                from web.field.identity_resolve import label_share as _label_share
                _sls = getattr(self, "_slot_label_scores", None)
                for slot_id, identity_id in self._canonical_identity_slots().items():
                    robot = self.robot_tracks.get(identity_id)
                    if robot is None:
                        continue
                    crops = self._slot_crops.get(identity_id, [])
                    # Global-resolve override (empty when knob off -> falls back
                    # to the live value, byte-identical to legacy behavior).
                    _team = getattr(self, "_resolved_team_by_slot", {}).get(
                        identity_id, robot.team_number)
                    identity_rows.append({
                        "job_id": self.job_id, "identity_id": identity_id, "slot": slot_id,
                        "slot_label": self._slot_label(slot_id),
                        "alliance": robot.alliance,
                        "team_number": _team,
                        "confirmed": int(bool(getattr(self, "_resolved_confirmed_by_slot", {}).get(
                            identity_id, robot.team_number_confirmed))),
                        "source": self._slot_source.get(identity_id, "ocr"),
                        "confidence": (crops[0]["quality"] if crops else None),
                        # Label share of the slot's whole-match team score +
                        # runner-up (NULL without the global resolve).
                        **(_label_share(_sls.get(slot_id), _team) if _sls is not None else {}),
                    })
                    for c in crops:
                        has_embedding = c["embedding"] is not None
                        crop_rows.append({
                            "job_id": self.job_id, "identity_id": identity_id,
                            "legibility": c["quality"],
                            "embedding": (np.asarray(c["embedding"], dtype=np.float32).tobytes()
                                          if has_embedding else None),
                            "image": _thumbnail_bytes(c.get("robot_crop_b64") or c["crop_b64"]),
                            # Tag with the model that produced this vector (None
                            # alongside a None embedding — nothing to mismatch).
                            "embed_model": ((getattr(getattr(self, "robot_embedder", None),
                                                      "model_name", None)
                                             or self._embed_model_tag())
                                            if has_embedding else None),
                        })
                await database.upsert_match_robot_identities(identity_rows)
                await database.insert_match_robot_crops(crop_rows)
            except Exception as e:
                print(f"  Match-identity capture failed ({e})")
            # window_labels (when it ran) replaces the segment-resolve rows;
            # its rows are contiguous, with source window_digits /
            # window_lineup / window_none. label_fill has already cut its
            # fills out of the unnamed rows (source label_fill_<mode>).
            segs = getattr(self, "_window_segments", None) or getattr(self, "_slot_segments", None)
            if segs:
                # identity_swap_resolve / identity_segment_resolve: per-slot
                # team segments (the whole-match match_robot_identity rows
                # above are unchanged). ``source`` (read / stitched / none) is
                # only set by the segment resolve.
                try:
                    await database.replace_match_identity_segments(self.job_id, [
                        {"slot": sid, "slot_label": self._slot_label(sid),
                         "start_frame": sg["start_frame"], "end_frame": sg["end_frame"],
                         "team_number": sg["team_number"], "confirmed": sg["confirmed"],
                         "score": sg["score"], "source": sg.get("source")}
                        for sid, rows in sorted(segs.items()) for sg in rows])
                except Exception as e:
                    print(f"  [identity-segments] segment persist failed ({e})")
            self._schedule_roborecon_push()
            # Before the render is queued: _queue_hud_render clears
            # _replay_render_pending, which decides where the video comes from.
            self._schedule_gdrive_upload()
            await self._queue_hud_render()

    def _schedule_gdrive_upload(self) -> None:
        """gdrive_upload knob: queue the match file + event export upload
        (and, with gdrive_upload_video, the HUD video: now when it already
        exists, else once its post-render finishes). Background, never raises."""
        if not getattr(self, "_gdrive_after_finalize", False):
            return
        self._gdrive_after_finalize = False
        try:
            from web import gdrive_upload
            if not gdrive_upload.schedule_match(self.event_key, self.match_key):
                return
            print(f"[gdrive] upload queued for {self.event_key}/{self.match_key}")
            if getattr(self.config, "gdrive_upload_video", False):
                if getattr(self, "_replay_render_pending", False):
                    gdrive_upload.expect_video_after_render(
                        self.job_id, self.event_key, self.match_key)
                else:
                    gdrive_upload.schedule_video(self.event_key, self.match_key,
                                                 getattr(self, "_gdrive_video_path", None))
        except Exception as e:
            print(f"[gdrive] upload not queued: {e}")

    def _replay_row_render_fields(self) -> dict:
        """hud_post_render: the replay row is inserted already ``queued``, so
        the viewer shows "Rendering…" at once and a server that dies before
        the queue picks it up leaves a row the startup sweep re-enqueues.
        Knob off: nothing (render_status stays NULL, the row is unchanged)."""
        return {"render_status": "queued"} if getattr(self, "_replay_draw_list", False) else {}

    def _schedule_roborecon_push(self) -> None:
        """RoboRecon auto-push (opt-in via ROBORECON_AUTO_PUSH; background
        thread): scheduled once the replay row AND the identity rows/segments
        are saved, since the scouting loader reads the segments and caches the
        load on a fingerprint the segment write doesn't change. Never raises."""
        if not getattr(self, "_roborecon_push_pending", False):
            return
        self._roborecon_push_pending = False
        try:
            from web.scouting import autopush as _autopush
            if _autopush.schedule(self.event_key):
                print(f"[roborecon] auto-push queued for {self.event_key}")
        except Exception as e:
            print(f"[roborecon] auto-push not queued: {e}")

    async def _queue_hud_render(self) -> None:
        """hud_post_render: queue the HUD render once the replay row and the
        identity rows are written. Runs after the complete message was sent;
        a failure to queue is logged and recorded as render_failed, never
        raised."""
        if not getattr(self, "_replay_render_pending", False):
            return
        self._replay_render_pending = False
        try:
            if await enqueue_render(self.job_id):
                print(f"[hud-render] queued {self.job_id}")
        except Exception as e:
            print(f"[hud-render] could not queue the render: {e}")
            try:
                await database.set_render_status(self.job_id, "render_failed",
                                                 f"could not queue the render: {e}")
            except Exception as e2:
                print(f"[hud-render] could not record the queue failure: {e2}")


# --- HUD post-render queue (docs/superpowers/specs/2026-11-10-hud-post-render-design.md) ---
# One global queue and one worker: renders run one at a time, each in its own
# `python -m web.hud_render` subprocess, so a render never competes with the
# next job's analysis loop for the GIL. The subprocess records rendering /
# rendered / render_failed itself; the worker only catches a crash.
_render_queue: Optional[asyncio.Queue] = None
_render_queue_loop = None
_render_worker_task = None
_render_inflight: set = set()     # replay ids queued or running in this process
RENDER_BUSY_MESSAGE = "a render is running — re-render again when it finishes"


def _render_command(replay_id: str) -> list:
    return [sys.executable, "-m", "web.hud_render", replay_id, "--db", str(database.DB_PATH)]


RENDER_KILL_GRACE_S = 60.0          # the renderer's own deadline normally ends it first


def _render_timeout_s(row) -> float:
    """The render deadline: hud_render.render_timeout_s (0.5 s x frame_count
    clamped to [600, 3600] s; 1800 s for a missing / bad count). Passed to the
    renderer as --deadline-s; the worker kills it RENDER_KILL_GRACE_S later."""
    return hud_render.render_timeout_s(row)


def _render_pgid(proc) -> Optional[int]:
    """The renderer's process group, captured right after spawn (it runs in
    its own session, so this is its pid); None when it cannot be read."""
    try:
        return os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, OSError):
        return None


def _kill_render(proc, pgid: Optional[int]) -> None:
    """Kill the renderer and its ffmpeg. Never signals a process already
    reaped (its pid / pgid may have been reused): only the pgid captured at
    spawn, only while ``proc`` is un-reaped; else just ``proc.kill()``."""
    import signal as _signal
    if proc.returncode is not None:
        return
    if pgid is not None:
        try:
            os.killpg(pgid, _signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


async def _run_render(replay_id: str) -> None:
    try:
        timeout = _render_timeout_s(await database.get_replay(replay_id))
    except Exception as e:          # a DB error must not strand the row at queued
        print(f"[hud-render] {replay_id}: could not read the row for its timeout ({e})")
        timeout = hud_render.RENDER_TIMEOUT_DEFAULT_S
    try:
        proc = await asyncio.create_subprocess_exec(
            *_render_command(replay_id), "--deadline-s", f"{timeout:g}",
            cwd=str(PROJECT_ROOT),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        pgid = _render_pgid(proc)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(),
                                            timeout + RENDER_KILL_GRACE_S)
        except asyncio.TimeoutError:
            _kill_render(proc, pgid)
            await proc.wait()
            await database.set_render_status(replay_id, "render_failed",
                                             f"timeout after {timeout:g} s")
            print(f"[hud-render] {replay_id}: render_failed (timeout after {timeout:g} s)")
            try:
                failed_row = await database.get_replay(replay_id)
            except Exception:
                failed_row = None
            _gdrive_render_done(replay_id, "render_failed", None, failed_row)
            return
        rc = proc.returncode
        tail = " | ".join((out or b"").decode(errors="replace").strip().splitlines()[-3:])
    except Exception as e:
        rc, tail = None, f"{type(e).__name__}: {e}"
    row = await database.get_replay(replay_id)
    if row is None:
        return
    status = row.get("render_status")
    if status in ("queued", "rendering"):
        out_dir = Path(row["meta_path"]).parent if row.get("meta_path") else None
        if out_dir is None or hud_render.lock_holder(out_dir) is None:
            status = "render_failed"
            await database.set_render_status(replay_id, status,
                                             f"renderer exited {rc}: {tail[-300:]}")
    print(f"[hud-render] {replay_id}: {status}")
    # The renderer wrote the final video_path into the row read above.
    _gdrive_render_done(replay_id, status, row.get("video_path"), row)


def _gdrive_render_done(replay_id: str, status, video_path, row=None) -> None:
    """gdrive_upload_video: hand a finished render's video to the uploader (a
    no-op unless the job registered it or the replay's recorded knobs, read
    from ``row``'s meta.json, ask for it). Never raises."""
    try:
        from web import gdrive_upload
        gdrive_upload.on_render_done(replay_id, status, video_path, row)
    except Exception as e:
        print(f"[gdrive] {replay_id}: video not queued: {e}")


async def _render_worker(q: asyncio.Queue) -> None:
    while True:
        replay_id = await q.get()
        try:
            await _run_render(replay_id)
        except Exception as e:
            print(f"[hud-render] worker error on {replay_id}: {e}")
        finally:
            _render_inflight.discard(replay_id)
            q.task_done()


def _render_queue_get() -> asyncio.Queue:
    """The render queue, with its worker, on the running event loop."""
    global _render_queue, _render_queue_loop, _render_worker_task
    loop = asyncio.get_running_loop()
    if _render_queue is None or _render_queue_loop is not loop:
        _render_queue, _render_queue_loop = asyncio.Queue(), loop
        _render_worker_task = loop.create_task(_render_worker(_render_queue))
    return _render_queue


async def enqueue_render(replay_id: str) -> bool:
    """Queue a HUD render (render_status = queued). False when this replay
    is already queued or rendering in this process."""
    if replay_id in _render_inflight:
        return False
    _render_inflight.add(replay_id)
    try:
        await database.set_render_status(replay_id, "queued", None)
        _render_queue_get().put_nowait(replay_id)
    except Exception:
        _render_inflight.discard(replay_id)
        raise
    return True


async def _sweep_stale_renders() -> dict:
    """Startup: renders a dead server left behind. ``queued`` rows are
    re-enqueued; ``rendering`` rows whose render.lock no process holds become
    render_failed ("server restarted"). A row whose lock is held (the
    back-fill script) is left alone. Returns {"requeued": n, "failed": m}."""
    out = {"requeued": 0, "failed": 0}
    for row in await database.list_replays_by_render_status(("queued", "rendering")):
        out_dir = Path(row["meta_path"]).parent if row.get("meta_path") else None
        if out_dir is not None and hud_render.lock_holder(out_dir) is not None:
            continue
        if row.get("render_status") == "queued":
            if await enqueue_render(row["id"]):
                out["requeued"] += 1
            continue
        await database.set_render_status(row["id"], "render_failed", "server restarted")
        out["failed"] += 1
    return out


@app.on_event("startup")
async def startup():
    """Initialize database on startup."""
    from database import init_db
    await init_db()
    _conflict = _staggering_reader_conflict()
    if _conflict:
        print(f"  [queue] WARNING: staggered jobs are on, but the bumper reader is {_conflict}: "
              "one job's tracking stops the reader while another job's analysis needs it. "
              "Use a hosted reader, or keep the reader loaded (needs a >=40 GB GPU).")
    # Size torch's intra-op pool to min(physical cores, CPUs this container can
    # really use) -- cgroup quota on RunPod; undoes an import-time pin to 1.
    # Once per process, early, before job worker threads init OpenMP pools.
    try:
        from web.cpu_budget import configure_torch_threads
        print(f"[startup] {configure_torch_threads()}")
    except Exception as e:
        print(f"[startup] cpu budget check failed: {e}")
    try:
        swept = await _sweep_stale_renders()
        if swept["requeued"] or swept["failed"]:
            print(f"[hud-render] startup: {swept['requeued']} queued render(s) re-enqueued, "
                  f"{swept['failed']} interrupted render(s) marked render_failed")
    except Exception as e:
        print(f"[hud-render] startup sweep failed: {e}")


@app.get("/")
async def index():
    """Serve frontend"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/calibrate")
async def calibrate_page():
    return FileResponse(STATIC_DIR / "calibrate.html")


@app.get("/scouting")
async def scouting_page():
    return FileResponse(STATIC_DIR / "scouting.html")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # Browsers ask for /favicon.ico on their own; pages link the SVG (brand/favicon.svg).
    return FileResponse(STATIC_DIR / "brand" / "favicon.ico", media_type="image/x-icon")


app.include_router(scouting_router)


@app.get("/api/job/active")
async def active_job():
    """The currently running/queued job, if any.

    A page reload loses the job id, so the UI calls this on load to rejoin a
    running match (the websocket reattach path streams without re-running).
    """
    for job_id in reversed(jobs):
        job = jobs[job_id]
        if job.status not in ("completed", "error"):
            return {
                "job_id": job_id,
                "status": job.status,
                "started_at": getattr(job, "started_at", None),
                "match_key": getattr(job, "match_key", None),
                "progress": getattr(job, "last_progress", None),
                "message": getattr(job, "last_message", None),
                "jev_usd": round(clef_reader.process_spend_usd("jev")
                                 - getattr(job, "_jev_usd_at_start", 0.0), 4),
            }
    return {"job_id": None}


@app.get("/api/gdrive/status")
def gdrive_status():
    """Google Drive upload config (no folder id echoed) + uploads in flight
    and the last result per event (web/gdrive_upload.py)."""
    from web import gdrive_upload
    return gdrive_upload.status()


@app.get("/api/settings")
async def get_settings():
    """Every registered knob with metadata and current resolution.

    `effective`/`source` reflect what the NEXT submitted job will use
    (per-job config_json still wins); `launch_value` is what a server
    restart returns to. Runtime overrides are in-memory by design.
    """
    return {"knobs": job_config_registry.describe_knobs()}


@app.post("/api/settings")
async def set_setting(body: dict):
    """Set (or clear, with value=null) one runtime knob override.

    Applies to jobs submitted after the change; the currently running job
    keeps the config it was created with.
    """
    name = body.get("name")
    if not name:
        return JSONResponse(status_code=400, content={"error": "missing 'name'"})
    try:
        job_config_registry.set_runtime_override(name, body.get("value"))
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    canonical = job_config_registry.canonical_knob_name(name)
    knob = next(k for k in job_config_registry.describe_knobs()
                if k["name"] == canonical)
    return {"ok": True, "knob": knob}


@app.post("/api/settings/reset")
async def reset_settings():
    """Clear every runtime override, returning to the launch profile."""
    job_config_registry.reset_runtime_overrides()
    return {"ok": True}


@app.get("/api/debug/tasks")
async def debug_tasks():
    """Stack of every live asyncio task.

    Diagnostic hook for event-loop hangs: a job that stalls with the log
    frozen, all OS threads idle and the loop still serving requests is a
    coroutine awaiting something that never resolves — py-spy can't see
    which one, this can. Hit it from a browser/curl while the hang is live.
    """
    out = []
    for task in asyncio.all_tasks():
        frames = [
            f"{f.f_code.co_filename}:{f.f_lineno} {f.f_code.co_name}"
            for f in task.get_stack(limit=30)
        ]
        out.append({
            "name": task.get_name(),
            "done": task.done(),
            "stack": frames,
        })
    return {"tasks": out}


@app.get("/api/status")
async def status():
    """Return model and system status"""
    latest_job = jobs[next(reversed(jobs))] if jobs else None
    # Snapshot taken at job init: finished jobs drop bumper_model (_release_gpu).
    bumper_classes = (
        getattr(latest_job, "bumper_class_names", None)
        if latest_job is not None else None
    )
    return {
        "model": (
            f"{MODEL_PATH.parent.parent.name}@{_infer_det_imgsz(MODEL_PATH, 'FRC_MAIN_DET_IMGSZ') or 640} main + "
            f"{CORNER_MODEL_PATH.parent.parent.name}@{_infer_det_imgsz(CORNER_MODEL_PATH, 'FRC_CORNER_DET_IMGSZ') or 640} corners"
            if CORNER_MODEL_PATH is not None
            else f"{MODEL_PATH.parent.parent.name} + {BUMPER_MODEL_PATH.parent.parent.name}"
        ),
        "model_path": {
            "fuel_hub_model": str(MODEL_PATH),
            "bumper_model": str(BUMPER_MODEL_PATH),
            "corner_model": str(CORNER_MODEL_PATH) if CORNER_MODEL_PATH is not None else None,
        },
        "model_classes": {
            "fuel_hub_model": {0: "fuel_ball", 1: "robot", 2: "hub_opening"},
            "bumper_model": bumper_classes,
        },
        "status": "ready",
        "has_event": current_event is not None,
        "event_key": current_event['event_key'] if current_event else None,
        "event_name": current_event['event_name'] if current_event else None,
    }


@app.post("/api/ocr-regions")
async def set_ocr_regions(request: Request):
    """Set custom OCR regions for score reading. 
    Coordinates are in the overhead crop coordinate space (1920x723 for 1080p).
    Body keys: red_center, blue_center, and optional match_clock."""
    global custom_ocr_regions
    body = await request.json()
    # Build locally, assign once: a running job reads this global between
    # awaits and must never observe a partially-built region dict.
    regions_update = {}
    for key in ["red_center", "blue_center", "match_clock"]:
        if key in body:
            coords = body[key]
            regions_update[key] = (int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]))
    custom_ocr_regions = regions_update

    # Persist to database for this event
    if current_event:
        from database import save_ocr_regions
        await save_ocr_regions(current_event['event_key'], custom_ocr_regions)
    
    return {"status": "ok", "regions": custom_ocr_regions}

@app.get("/api/ocr-regions")
async def get_ocr_regions():
    """Get current OCR regions."""
    regions = {**OCR_REGIONS_1080P, **(custom_ocr_regions or {})}
    return {"regions": {k: list(v) for k, v in regions.items()}, "custom": custom_ocr_regions is not None}


@app.post("/api/calibration/zones")
async def set_static_zones(request: Request):
    """Save static-structure zones for an event: field-coordinate rectangles
    (meters) marking known field elements the detector false-positives on. A
    detection inside a zone can never SEED a new robot track.
    Body: {"event": "<key>", "zones": [[xmin, ymin, xmax, ymax], ...]}"""
    body = await request.json()
    event_key = body.get("event") or (current_event['event_key'] if current_event else None)
    if not event_key:
        return JSONResponse(status_code=400,
                            content={"error": "No event — load an event or pass 'event'."})
    rects = []
    for rect in body.get("zones", []):
        if len(rect) != 4:
            return JSONResponse(status_code=400,
                                content={"error": "each zone must be [xmin, ymin, xmax, ymax]"})
        rects.append(tuple(float(v) for v in rect))
    save_zones(event_key, rects)
    return {"status": "ok", "event": event_key, "zones": [list(r) for r in rects]}


@app.get("/api/calibration/zones")
async def get_static_zones(event: Optional[str] = None):
    """Get static-structure zones for an event (falls back to the loaded event)."""
    event_key = event or (current_event['event_key'] if current_event else None)
    if not event_key:
        return {"zones": []}
    return {"event": event_key, "zones": [list(r) for r in load_zones(event_key)]}

@app.post("/api/hub-positions")
async def set_hub_positions(request: Request):
    """Set hub positions for the current event. Static for entire event.
    Body: {"blue": [x, y], "red": [x, y]} in overhead crop coordinates."""
    global event_hub_positions
    body = await request.json()
    event_hub_positions = {}
    for key in ["blue", "red"]:
        if key in body and body[key]:
            event_hub_positions[key] = [int(body[key][0]), int(body[key][1])]
    
    if current_event:
        from database import save_hub_positions
        await save_hub_positions(current_event['event_key'], event_hub_positions)
    
    return {"status": "ok", "positions": event_hub_positions}

@app.get("/api/hub-positions")
async def get_hub_positions_api():
    """Get current hub positions."""
    return {"positions": event_hub_positions, "has_positions": event_hub_positions is not None}

@app.post("/api/grab-frame")
async def grab_frame(request: Request):
    """Grab a single frame from a YouTube video for OCR region setup.
    Auto-picks a video from the loaded event if no URL provided.
    Uses ffmpeg to extract a frame directly from the stream URL — no full download.
    Returns the overhead crop as a base64 JPEG."""
    import subprocess
    
    body = await request.json()
    url = body.get("url", "")
    timestamp = body.get("timestamp", 60)  # Default 60 seconds in (mid-match)
    
    # Auto-pick a YouTube URL from the current event if none provided
    if not url and current_event:
        for m in current_event.get('matches', []):
            if m.get('video_key'):
                url = f"https://www.youtube.com/watch?v={m['video_key']}"
                break
    
    if not url:
        return JSONResponse(status_code=400, content={"error": "No video available — no matches with YouTube URLs found"})
    
    job_id = str(uuid.uuid4())[:8]
    frame_path = UPLOAD_DIR / f"frame_{job_id}.jpg"
    
    try:
        # Get direct stream URL from yt-dlp (no download)
        ydl_opts = {
            # Highest-res video up to 1080p, any codec — ext=mp4 was capping this at
            # ~480p (high-res YouTube streams are VP9/AV1, not mp4). Video-only here
            # since we only extract a single frame via ffmpeg.
            'format': 'bestvideo[height<=1080]/best[height<=1080]/bestvideo/best',
            'format_sort': ['res:1080', 'vcodec:h264'],
            'quiet': True,
        }
        with yt_dlp.YoutubeDL(with_ytdlp_cookies(ydl_opts)) as ydl:
            info = ydl.extract_info(url, download=False)
            stream_url = info.get('url')
            if not stream_url:
                # Fallback: get from requested_formats (merged format)
                for fmt in info.get('requested_formats', []):
                    if fmt.get('vcodec') != 'none':
                        stream_url = fmt['url']
                        break
        
        if not stream_url:
            return JSONResponse(status_code=400, content={"error": "Could not resolve video stream URL"})
        
        # Extract single frame with ffmpeg — fast seek to timestamp
        result = subprocess.run([
            'ffmpeg', '-ss', str(timestamp), '-i', stream_url,
            '-frames:v', '1', '-q:v', '2',
            str(frame_path), '-y'
        ], capture_output=True, timeout=30)
        
        if not frame_path.exists():
            stderr = result.stderr.decode('utf-8', errors='replace')[-500:]
            return JSONResponse(status_code=400, content={"error": f"ffmpeg failed to extract frame: {stderr}"})
        
        # Read frame
        frame = cv2.imread(str(frame_path))
        if frame is None:
            return JSONResponse(status_code=400, content={"error": "Could not read extracted frame"})
        
        # Crop to overhead
        h = frame.shape[0]
        overhead = frame[:int(h * OVERHEAD_CROP_RATIO), :]
        
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', overhead, [cv2.IMWRITE_JPEG_QUALITY, 90])
        frame_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Clean up
        frame_path.unlink(missing_ok=True)
        
        return {
            "frame": frame_b64,
            "width": overhead.shape[1],
            "height": overhead.shape[0]
        }
    except subprocess.TimeoutExpired:
        frame_path.unlink(missing_ok=True)
        return JSONResponse(status_code=500, content={"error": "Frame extraction timed out"})
    except Exception as e:
        frame_path.unlink(missing_ok=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


# ---------------------------------------------------------------------------
# Calibration endpoints
# ---------------------------------------------------------------------------

@app.get("/api/calibration")
async def get_calibration(event: str, camera: str = "main"):
    cal = field_store.load(event, camera)
    return {
        "has_calibration": cal is not None,
        "rms_error": cal.rms_error if cal else None,
        "masks": cal.masks if (cal and hasattr(cal, "masks")) else [],
        "robot_track_top_crop": getattr(cal, "robot_track_top_crop", 0.0) if cal else 0.0,
    }


@app.post("/api/calibration/masks")
async def save_calibration_masks(request: Request):
    """Body: {event, camera?, masks: [[x,y,w,h], ...]}."""
    body = await request.json()
    event = body["event"]
    camera = body.get("camera", "main")
    masks = body.get("masks", [])

    version_id = body.get("version_id")
    versions = field_store.load_versions(event, camera)
    if not versions:
        # No calibration yet — create a default base version (mirrors today's
        # "no calibration -> default" branch).
        cal = CameraCalibration(image_size=(1920, 1080), field_season=_event_layout(event) or "",
                                mode="pinhole")
        cal.masks = [tuple(m) for m in masks]
        field_store.save_version(event, camera, cal, start_match=None,
                                 source=_version_source(event, camera))
        return {"status": "ok", "masks": cal.masks}
    target = next((v for v in versions if v["version_id"] == version_id), None) if version_id else None
    if target is None:
        target = max(versions, key=lambda v: v.get("created_at") or "")
    cal = target["calibration"]
    cal.masks = [tuple(m) for m in masks]
    field_store.update_version(event, camera, target["version_id"], cal)
    return {"status": "ok", "masks": cal.masks}


@app.post("/api/calibration/robot-track-top-crop")
async def save_robot_track_top_crop(request: Request):
    """Body: {event, camera?, robot_track_top_crop: float}.

    Fraction (0.0–0.5) of the top of this view excluded from the SAM robot
    tracking pass — robots cannot be in the airspace above the field.  Stored
    per camera/event; preserves any existing calibration (masks, intrinsics).
    """
    body = await request.json()
    event = body["event"]
    camera = body.get("camera", "main")
    crop = max(0.0, min(0.5, float(body.get("robot_track_top_crop", 0.0))))

    version_id = body.get("version_id")
    versions = field_store.load_versions(event, camera)
    if not versions:
        cal = CameraCalibration(image_size=(1920, 1080), field_season=_event_layout(event) or "",
                                mode="pinhole")
        cal.robot_track_top_crop = crop
        field_store.save_version(event, camera, cal, start_match=None,
                                 source=_version_source(event, camera))
        return {"status": "ok", "robot_track_top_crop": cal.robot_track_top_crop}
    target = next((v for v in versions if v["version_id"] == version_id), None) if version_id else None
    if target is None:
        target = max(versions, key=lambda v: v.get("created_at") or "")
    cal = target["calibration"]
    cal.robot_track_top_crop = crop
    field_store.update_version(event, camera, target["version_id"], cal)
    return {"status": "ok", "robot_track_top_crop": cal.robot_track_top_crop}


def _decode_b64_image(b64: str):
    """Base64 (optionally data-URL) JPEG/PNG -> BGR ndarray."""
    if "," in b64 and b64.strip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


@app.post("/api/calibration/manual")
async def calibration_manual(request: Request):
    """Solve POSE from human-clicked points against saved intrinsics.
    Body: {event, camera?, points: [{u, v, x, y, z}, ...]}."""
    body = await request.json()
    event = body["event"]; camera = body.get("camera", "main")
    base = field_store.load(event, camera)   # most-recent cal: intrinsics + lens mode
    if base is None or base.K is None:
        return JSONResponse(status_code=400, content={
            "error": "No saved intrinsics — run auto calibration first."})
    K, D, intr_mode = base.K, np.asarray(base.D).reshape(-1), base.mode
    pts = body.get("points", [])
    if len(pts) < 2:
        return JSONResponse(status_code=400, content={
            "error": "Need at least 2 clicked points."})
    corr = {f"pt{i}": (np.array([[p["u"], p["v"]]], float),
                       np.array([[p["x"], p["y"], p["z"]]], float))
            for i, p in enumerate(pts)}
    start_match = body.get("start_match")
    label = body.get("label")
    prev = select_epoch(field_store.load_versions(event, camera), start_match)
    existing = prev["calibration"] if prev else None
    image_size = existing.image_size if existing else tuple(body.get("image_size", (1920, 1080)))
    season = (existing.field_season if existing
              else body.get("season") or _event_layout(event) or "")
    try:
        cal = Calibrator.solve_pose(corr, K=K, D=D, image_size=image_size,
                                    field_season=season, mode=intr_mode)
    except CalibrationError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    if existing is not None:
        cal.masks = existing.masks
        cal.robot_track_top_crop = existing.robot_track_top_crop
    field_store.save_version(event, camera, cal, start_match=start_match, label=label,
                             source=_version_source(event, camera, {"method": "manual"}))
    return {"status": "ok", "rms_error": cal.rms_error}


@app.post("/api/calibration/auto")
async def calibration_auto(request: Request):
    """Solve POSE from AprilTags detected in supplied frames, against saved
    intrinsics. Body: {event, camera?, season?, frames: [b64,...], image_size?}.
    Frames are pre-grabbed (e.g. via /api/grab-frame)."""
    body = await request.json()
    event = body["event"]; camera = body.get("camera", "main")
    season = body.get("season") or _event_layout(event)
    if not season:
        return JSONResponse(status_code=400, content={"error": _no_layout_error(event)})
    base = field_store.load(event, camera)   # most-recent cal: intrinsics + lens mode
    if base is None or base.K is None:
        return JSONResponse(status_code=400, content={
            "error": "No intrinsics — import or run multi-viewpoint "
                     "intrinsics calibration first."})
    K, D, intr_mode = base.K, np.asarray(base.D).reshape(-1), base.mode
    fm = FieldModel.load(season)
    frames = body.get("frames", [])
    if not frames:
        return JSONResponse(status_code=400, content={"error": "No frames supplied."})
    image_size = None
    corr = {}
    for b64 in frames:
        img = _decode_b64_image(b64)
        if img is None:
            continue
        image_size = (img.shape[1], img.shape[0])
        for tid, corners_2d in detect_tags(img).items():
            if tid in fm.tags and tid not in corr:
                # corners_2d: detector order [TR, TL, BL, BR] (Task 3).
                # corners_3d: FieldModel order (Task 2). >>> CORNER-ORDER ALIGNMENT <<<
                # If real-frame RMS is high, fix the index mapping HERE (one place)
                # — validate during Task 10 manual calibration by watching rms_error.
                corr[tid] = (corners_2d, fm.tag_corners_3d(tid))
    try:
        cal = Calibrator.solve_pose(corr, K=K, D=D,
                                    image_size=image_size or (1920, 1080),
                                    field_season=season, mode=intr_mode)
    except CalibrationError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    start_match = body.get("start_match")
    label = body.get("label")
    prev = select_epoch(field_store.load_versions(event, camera), start_match)
    if prev is not None:
        cal.masks = prev["calibration"].masks
        cal.robot_track_top_crop = prev["calibration"].robot_track_top_crop
    field_store.save_version(event, camera, cal, start_match=start_match, label=label,
                             source=_version_source(event, camera, {"method": "pose_auto"}))
    return {"status": "ok", "rms_error": cal.rms_error, "n_tags": len(corr)}


# Stream URLs resolved for calibration frame grabs, keyed by YouTube video id.
# yt-dlp resolution takes seconds; URLs stay valid for hours, cache for 10 min.
_calib_stream_cache: dict = {}


def _match_stream_url(match_key: str):
    """Resolve a direct video stream URL for one of the loaded event's matches.
    Returns (stream_url, None) on success or (None, error_message)."""
    if not current_event:
        return None, "No event loaded — load the event first."
    m = next((mm for mm in current_event.get('matches', [])
              if mm.get('key') == match_key), None)
    if m is None:
        return None, f"Match '{match_key}' is not in the loaded event."
    vk = m.get('video_key')
    if not vk:
        return None, f"Match '{match_key}' has no YouTube video on TBA."
    cached = _calib_stream_cache.get(vk)
    if cached and cached[1] > time.time():
        return cached[0], None
    ydl_opts = {
        'format': 'bestvideo[height<=1080]/best[height<=1080]/bestvideo/best',
        'format_sort': ['res:1080', 'vcodec:h264'],
        'quiet': True,
    }
    try:
        with yt_dlp.YoutubeDL(with_ytdlp_cookies(ydl_opts)) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vk}",
                                    download=False)
        stream_url = info.get('url')
        if not stream_url:
            for fmt in info.get('requested_formats', []):
                if fmt.get('vcodec') != 'none':
                    stream_url = fmt['url']
                    break
        if not stream_url:
            return None, "Could not resolve a video stream URL for the match."
        _calib_stream_cache[vk] = (stream_url, time.time() + 600)
        return stream_url, None
    except Exception as e:
        return None, f"Stream resolve failed: {e}"


# ------------------------------------------------------- calibration video picker
# /calibrate can grab frames from any local video the user picks (not only the
# selected match's footage), so a sim render / offseason upload can be checked by
# hand. Readable videos: the footage dirs (auto_calibrate.FOOTAGE_DIRS =
# data/test_footage, data/videos — any file, any depth) and main-page uploads
# (web/uploads/video_<md5>.<ext> only — that dir also holds calibration JSON etc.).
# Every check compares RESOLVED paths: in a worktree data/test_footage and
# web/uploads are symlinks into the main checkout, and a symlink inside a footage
# dir pointing elsewhere must not escape.
CALIB_VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm")
_CALIB_UPLOAD_VIDEO_RE = re.compile(r"^video_[0-9a-f]{32}\.(mp4|mov|mkv|webm)$", re.I)
CALIB_VIDEO_UPLOAD_MAX_BYTES = 8 * 1024 ** 3


def _calib_footage_dirs() -> tuple:
    return tuple(Path(d) for d in auto_calibrate.FOOTAGE_DIRS)


def _calib_rel_path(p: Path) -> str:
    """Repo-relative path string for ``p`` (absolute when outside the repo)."""
    try:
        return Path(p).relative_to(Path(PROJECT_ROOT).absolute()).as_posix()
    except ValueError:
        return str(p)


def _resolve_calib_video_path(raw):
    """(resolved Path, None) when ``raw`` names a video the calibrate page may read,
    else (None, error). Relative paths are taken from the repo root."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return None, "bad video_path"
    if "://" in raw:
        return None, "video_path outside allowed directory"
    p = Path(raw.strip())
    if not p.is_absolute():
        p = Path(PROJECT_ROOT).absolute() / p
    try:
        cand = p.resolve()
    except (OSError, RuntimeError):
        return None, "bad video_path"
    allowed = False
    for d in _calib_footage_dirs():
        try:
            cand.relative_to(d.resolve())
            allowed = True
            break
        except (ValueError, OSError):
            continue
    if not allowed and cand.parent == UPLOAD_DIR.resolve() \
            and _CALIB_UPLOAD_VIDEO_RE.match(cand.name):
        allowed = True
    if not allowed:
        return None, "video_path outside allowed directory"
    if cand.suffix.lower() not in CALIB_VIDEO_SUFFIXES:
        return None, "unsupported video extension"
    return cand, None


def _calib_video_entry(p: Path, source: str, event: Optional[str]) -> Optional[dict]:
    try:
        st = p.stat()
    except OSError:
        return None
    if st.st_size <= 0:
        return None
    mk = p.stem if auto_calibrate.valid_match_key(p.stem) else None
    return {"path": _calib_rel_path(p), "name": p.name, "dir": p.parent.name,
            "source": source, "size": int(st.st_size), "mtime": float(st.st_mtime),
            "match_key": mk,
            "event_match": bool(mk and event and mk.startswith(f"{event}_")),
            # the file the match dropdown itself reads for this match (local_video_for)
            "match_default": False, "label": None}


def _list_calib_videos(event: Optional[str], upload_rows=()) -> list:
    """Every selectable video, the event's matches first (match order), then the
    rest newest first. ``upload_rows``: replay rows (source_video_path, match_key,
    label) used to label main-page uploads, newest first."""
    from web.field.match_order import match_sort_key
    out, seen = [], set()
    for d in _calib_footage_dirs():
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.name.startswith(".") or p.suffix.lower() not in CALIB_VIDEO_SUFFIXES:
                continue
            if not p.is_file():
                continue
            try:
                key = p.resolve()
            except OSError:
                continue
            if key in seen:
                continue
            seen.add(key)
            e = _calib_video_entry(p, "footage", event)
            if e is None:
                continue
            if e["match_key"]:
                dflt = auto_calibrate.local_video_for(e["match_key"])
                e["match_default"] = dflt is not None and dflt.resolve() == key
            out.append(e)
    # main-page uploads: content-addressed names, labelled from the replays table
    labels: dict = {}
    for row in upload_rows or ():
        name = Path(str(row.get("source_video_path") or "")).name
        if not _CALIB_UPLOAD_VIDEO_RE.match(name):
            continue
        cur = labels.get(name)
        if cur is None or (not cur.get("match_key") and row.get("match_key")):
            labels[name] = row
    if UPLOAD_DIR.is_dir():
        for p in UPLOAD_DIR.iterdir():
            if not _CALIB_UPLOAD_VIDEO_RE.match(p.name) or not p.is_file():
                continue
            e = _calib_video_entry(p, "upload", event)
            if e is None:
                continue
            row = labels.get(p.name)
            if row:
                mk = row.get("match_key")
                if auto_calibrate.valid_match_key(mk):
                    e["match_key"] = mk
                    e["event_match"] = bool(event and mk.startswith(f"{event}_"))
                lab = row.get("label") or None
                e["label"] = lab if lab and lab != p.stem else None
            out.append(e)
    ev = [e for e in out if e["event_match"]]
    rest = [e for e in out if not e["event_match"]]
    ev.sort(key=lambda e: (match_sort_key(e["match_key"]), not e["match_default"],
                           e["source"] != "footage", -e["mtime"]))
    rest.sort(key=lambda e: -e["mtime"])
    return ev + rest


@app.get("/api/calibration/videos")
async def calibration_videos(event: Optional[str] = None):
    """Local videos the calibrate page can grab frames from (``video_path`` on the
    frame / refine-tag / solve-tags routes): {videos: [{path (repo-relative), name,
    dir, source ("footage" | "upload"), size, mtime, match_key, event_match,
    match_default, label}], upload_dir}. ``match_default``: this is the file the
    match dropdown reads for match_key (local footage wins over the TBA stream)."""
    try:
        rows = await database.replay_source_videos()
    except Exception as e:                      # labels are a nicety, never fatal
        print(f"  [calib-videos] replay labels unavailable: {e}")
        rows = []
    videos = await asyncio.to_thread(_list_calib_videos, (event or "").strip() or None, rows)
    return {"videos": videos,
            "upload_dir": _calib_rel_path(Path(auto_calibrate.DOWNLOAD_DIR))}


def _sanitize_calib_video_name(filename: str, match_key: Optional[str]):
    """(safe file name, None) or (None, error) for an uploaded calibration video."""
    base = Path(str(filename or "").replace("\\", "/")).name
    suffix = Path(base).suffix.lower()
    if suffix not in CALIB_VIDEO_SUFFIXES:
        return None, ("unsupported video extension (allowed: "
                      + ", ".join(CALIB_VIDEO_SUFFIXES) + ")")
    if match_key:
        if not auto_calibrate.valid_match_key(match_key):
            return None, f"invalid match key '{match_key}'"
        return f"{match_key}{suffix}", None
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(base).stem).strip("_-")[:120]
    return f"{stem or 'video'}{suffix}", None


@app.post("/api/calibration/videos/upload")
async def calibration_video_upload(request: Request,
                                   file: UploadFile = File(...),
                                   match_key: Optional[str] = Form(None),
                                   force: bool = Form(False)):
    """Save an uploaded video into data/test_footage/ for /calibrate. The name is
    sanitised (``match_key`` given: renamed to <match_key>.<ext>, so an .mp4 becomes
    that match's local footage). 409 when the file exists unless ``force``. Streams
    to a hidden .part file and renames once the video is known to decode.

    CSRF guard: a plain multipart form POST needs no CORS preflight, so any web
    page could otherwise write (or, with ``force``, overwrite) pipeline footage.
    Requiring a custom header forces a preflight, which this app (no CORS
    middleware) never grants to other origins."""
    if request.headers.get("x-frc-calibrate") != "1":
        return JSONResponse(status_code=403, content={"error": "missing X-FRC-Calibrate header"})
    mk = (match_key or "").strip() or None
    name, err = _sanitize_calib_video_name(file.filename, mk)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    dest_dir = Path(auto_calibrate.DOWNLOAD_DIR)
    dest = dest_dir / name
    try:
        dest.resolve().relative_to(dest_dir.resolve())
    except ValueError:                           # unreachable after sanitising
        return JSONResponse(status_code=400, content={"error": "bad file name"})
    if dest.exists() and not force:
        return JSONResponse(status_code=409, content={
            "error": f"{_calib_rel_path(dest)} already exists", "exists": True,
            "path": _calib_rel_path(dest)})

    def _store():
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest_dir / f".{name}.{uuid.uuid4().hex[:8]}.part"
        try:
            n = 0
            with open(tmp, "wb") as f:
                while True:
                    chunk = file.file.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > CALIB_VIDEO_UPLOAD_MAX_BYTES:
                        return None, "file too large"
                    f.write(chunk)
            if n == 0:
                return None, "empty file"
            cap = cv2.VideoCapture(str(tmp))
            try:
                ok = cap.isOpened() and cap.read()[0]
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            finally:
                cap.release()
            if not ok:
                return None, "not a readable video (OpenCV could not decode a frame)"
            os.replace(tmp, dest)
            return {"size": n, "fps": round(fps, 3),
                    "duration_s": round(frames / fps, 2) if fps else None}, None
        finally:
            tmp.unlink(missing_ok=True)

    meta, err = await asyncio.to_thread(_store)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    default = auto_calibrate.local_video_for(mk) if mk else None
    return {"status": "ok", "path": _calib_rel_path(dest), "name": name,
            "match_key": mk if mk else (dest.stem if auto_calibrate.valid_match_key(dest.stem)
                                        else None),
            "match_default": bool(default is not None
                                  and default.resolve() == dest.resolve()),
            **meta}


def _read_composite_frame(body: dict, info: Optional[dict] = None):
    """Read the full composite frame a calibration request refers to.
    Source precedence: video_path (a video the user picked on /calibrate; restricted
    by ``_resolve_calib_video_path`` to the footage dirs / main-page uploads) >
    match_key (the loaded event's YouTube video for that match, single-frame ffmpeg
    extract — needed when recalibrating a moved camera against footage from that
    match) > CALIB_TEST_VIDEO. Local match footage
    (data/test_footage|videos/<match_key>.mp4) is preferred over the stream.
    ``body.aggregate`` (local sources only): return the temporal median of the frames
    at 1 s steps within ts +/- 15 s instead of one frame; ``info["aggregated"]`` is
    set when that happened.
    Returns (frame_bgr, None) on success or (None, error_message)."""
    aggregate = bool(body.get("aggregate"))
    import subprocess
    ts = float(body.get("timestamp", 75))
    match_key = body.get("match_key")
    # An explicitly picked video wins over the match's footage: the user chose it to
    # check the calibration against (the epoch's start match is independent of it).
    raw = body.get("video_path")
    if raw:
        path, err = _resolve_calib_video_path(raw)
        if err:
            return None, err
        if not path.is_file():
            return None, "video not found"
        return _read_local_video_frame(path, ts, aggregate, info)
    # Local footage for the match (data/test_footage/<key>.mp4 or data/videos/<key>.mp4)
    # wins over resolving a YouTube stream: same timestamps, no yt-dlp (which 403s).
    local = auto_calibrate.local_video_for(match_key) if match_key else None
    if local is not None:
        return _read_local_video_frame(local, ts, aggregate, info)
    if match_key:
        stream_url, err = _match_stream_url(match_key)
        if err:
            return None, err
        frame_path = UPLOAD_DIR / f"calib_frame_{uuid.uuid4().hex[:8]}.jpg"
        try:
            subprocess.run(['ffmpeg', '-ss', str(ts), '-i', stream_url,
                            '-frames:v', '1', '-q:v', '2', str(frame_path), '-y'],
                           capture_output=True, timeout=45)
            frame = cv2.imread(str(frame_path)) if frame_path.exists() else None
        except subprocess.TimeoutExpired:
            return None, "Frame extraction from the match video timed out."
        finally:
            frame_path.unlink(missing_ok=True)
        if frame is None:
            return None, "ffmpeg could not extract a frame from the match video."
        return frame, None
    path = CALIB_TEST_VIDEO
    if not path.exists():
        return None, "video not found"
    return _read_local_video_frame(path, ts, aggregate, info)


_calib_median_cache: dict = {}
_calib_median_lock = threading.Lock()
CALIB_MEDIAN_TTL_S = 600.0
CALIB_MEDIAN_HALF_S = 15.0


def _median_local_frame(path, ts: float):
    """Temporal median of the FULL composite frame over 1 s steps in [ts-15, ts+15]
    (clamped to the video) — robots/balls/people in front of a tag vanish. Cached
    ~10 min per (file, ts) so refine-tag reuses the frame /frame returned (the cache
    is per source, not per camera: every camera crops the same composite)."""
    key = (str(Path(path).resolve()), round(float(ts), 2))
    now = time.time()
    with _calib_median_lock:
        for k in [k for k, v in _calib_median_cache.items() if v[0] < now]:
            _calib_median_cache.pop(k, None)
        hit = _calib_median_cache.get(key)
        if hit is not None:
            return hit[1], None
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps if n > 0 else ts
    frames = []
    try:
        t = max(0.0, ts - CALIB_MEDIAN_HALF_S)
        t_end = min(dur, ts + CALIB_MEDIAN_HALF_S)
        while t <= t_end + 1e-6:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, fr = cap.read()
            if ok and fr is not None and (not frames or fr.shape == frames[0].shape):
                frames.append(fr)
            t += 1.0
    finally:
        cap.release()
    if not frames:
        return None, "could not read frames for the median"
    med = auto_calibrate.median_of_frames(frames)
    with _calib_median_lock:
        if len(_calib_median_cache) >= 8:
            _calib_median_cache.pop(min(_calib_median_cache,
                                        key=lambda k: _calib_median_cache[k][0]), None)
        _calib_median_cache[key] = (now + CALIB_MEDIAN_TTL_S, med)
    return med, None


def _read_local_video_frame(path, ts: float, aggregate: bool = False, info=None):
    """(frame_bgr, None) at ``ts`` seconds of a local video, or (None, error).
    ``aggregate``: the temporal median of nearby frames instead (``_median_local_frame``)."""
    if aggregate:
        frame, err = _median_local_frame(path, ts)
        if frame is not None and info is not None:
            info["aggregated"] = True
        return frame, err
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None, "could not read frame"
    return frame, None


@app.get("/api/calibration/versions")
async def get_calibration_versions(event: str, camera: str = "main"):
    """Calibration version metadata for (event, camera), oldest first."""
    versions = field_store.load_versions(event, camera)
    return {"versions": [
        {"version_id": v["version_id"], "start_match": v["start_match"],
         "label": v["label"], "created_at": v["created_at"],
         "rms_error": getattr(v["calibration"], "rms_error", None),
         "mode": getattr(v["calibration"], "mode", None)}
        for v in versions]}


@app.get("/api/calibration/drift")
async def get_calibration_drift(event: str):
    """Failed drift-check records for the event, keyed camera -> match_key.
    Each entry gains ``recalibrated``: True once a DIFFERENT epoch now covers
    that match (a new version was anchored at/before it), so the UI can stop
    flagging it without waiting for the match to be reprocessed."""
    raw = field_store.load_drift(event)
    out = {}
    for camera, entries in raw.items():
        versions = field_store.load_versions(event, camera)
        cam_out = {}
        for mk, rec in entries.items():
            cover = select_epoch(versions, mk)
            # A staged auto-fix awaiting approval lets the UI offer approve/reject
            # for this match instead of only manual recalibration.
            pending = field_store.load_pending_autofix(event, camera, mk)
            cam_out[mk] = {**rec, "recalibrated":
                           bool(cover and cover["version_id"] != rec.get("epoch")),
                           "autofix_pending": pending is not None}
        out[camera] = cam_out
    return {"drift": out}


@app.get("/api/calibration/autofix")
async def get_calibration_autofix(event: str, camera: str = "main",
                                  match: str | None = None):
    """The staged automatic pose re-solve awaiting approval for ``match`` (or None).

    Returned when the in-match drift check recovered a plausible pose by re-solving
    against the fixed lens (see web.field.pose_autofix). The operator reviews it via
    the preview overlay and then approves (promotes to a new epoch) or rejects
    (falls back to manual recalibration)."""
    if not match:
        return {"autofix": None}
    pending = field_store.load_pending_autofix(event, camera, match)
    if pending is None:
        return {"autofix": None}
    return {"autofix": {"summary": pending.get("summary"),
                        "base_epoch": pending.get("base_epoch"),
                        "created_at": pending.get("created_at")}}


@app.post("/api/calibration/autofix/preview")
async def calibration_autofix_preview(request: Request):
    """Render the staged auto-fix over an example frame for human review.

    Body: {event, camera?, match_key, timestamp?}. Draws the reprojected field
    wireframe under the re-solved pose plus every auto-detected AprilTag (its
    detected corners in green, the model tag reprojected under the fix in cyan) so
    a good fix shows green boxes sitting on cyan boxes. Returns {overlay: b64,
    width, height, summary}."""
    body = await request.json()
    event = body["event"]; camera = body.get("camera", "main")
    match_key = body.get("match_key")
    pending = field_store.load_pending_autofix(event, camera, match_key)
    if pending is None:
        return JSONResponse(status_code=400, content={
            "error": "no pending auto-fix for this match"})
    cal = pending["calibration"]
    # Read the example frame from the drifted match's footage by default. An explicit
    # video_path (local file / manual override) wins so the preview isn't blocked when
    # the match's remote video is unavailable.
    frame_body = dict(body)
    if frame_body.get("video_path"):
        frame_body.pop("match_key", None)
    else:
        frame_body["match_key"] = match_key
    frame, err = await asyncio.to_thread(_read_composite_frame, frame_body)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    cl = _auto_calib_layout(event).get(camera)
    if cl is None:
        return JSONResponse(status_code=400, content={"error": f"unknown camera '{camera}'"})
    cx, cy, cw, ch = cl.crop
    main = frame[cy:cy + ch, cx:cx + cw].copy()
    for (mx, my, mw_, mh_) in (cal.masks or cl.masks):
        main[my:my + mh_, mx:mx + mw_] = 0
    season = cal.field_season or _event_layout(event)
    if not season:
        return JSONResponse(status_code=400, content={"error": _no_layout_error(event)})
    fm = FieldModel.load(season)
    try:
        _draw_field_overlay(main, cal, fm)
        for tid, corners in detect_tags(main).items():
            if tid not in fm.tags:
                continue
            pts = np.asarray(corners, float).reshape(-1, 2)
            cv2.polylines(main, [pts.astype(np.int32)], True, (0, 255, 0), 2)
            # model tag reprojected under the re-solved pose (should hug the green);
            # skipped unless every corner is visible (not behind / folded by the lens)
            proj, vis = cal.project_checked(fm.tag_corners_3d(tid), margin_px=None)
            if np.all(vis):
                cv2.polylines(main, [proj.astype(np.int32)], True, (255, 255, 0), 1)
    except Exception as e:
        print(f"  [autofix] preview overlay draw failed: {e}")
    okj, buf = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not okj:
        return JSONResponse(status_code=500, content={"error": "jpeg encode failed"})
    return {"overlay": base64.b64encode(buf.tobytes()).decode(),
            "width": int(main.shape[1]), "height": int(main.shape[0]),
            "summary": pending.get("summary")}


@app.post("/api/calibration/autofix/approve")
async def calibration_autofix_approve(request: Request):
    """Adopt the staged auto-fix: promote it to a NEW calibration version anchored
    at the drifted match (so it applies from that match onward, earlier matches
    keep their old epoch), carry the base epoch's masks/crop settings, then clear
    the drift record and the pending fix. Body: {event, camera?, match_key, label?}."""
    body = await request.json()
    event = body["event"]; camera = body.get("camera", "main")
    match_key = body.get("match_key")
    pending = field_store.load_pending_autofix(event, camera, match_key)
    if pending is None:
        return JSONResponse(status_code=400, content={
            "error": "no pending auto-fix for this match"})
    cal = pending["calibration"]
    # Carry the covering epoch's manual settings (masks, robot-track crop) so the
    # auto-fix only changes the pose, not the operator's per-camera tuning.
    prev = select_epoch(field_store.load_versions(event, camera), match_key)
    existing = prev["calibration"] if prev else None
    if existing is not None:
        cal.masks = existing.masks
        cal.robot_track_top_crop = existing.robot_track_top_crop
    version_id = field_store.save_version(
        event, camera, cal, start_match=match_key,
        label=body.get("label") or "auto-fix (pose re-solve)",
        source=_version_source(event, camera, {
            "autofix": True, "base_epoch": pending.get("base_epoch"),
            "summary": pending.get("summary")}))
    if match_key:
        field_store.clear_drift(event, camera, match_key)
        field_store.clear_pending_autofix(event, camera, match_key)
    return {"status": "ok", "version_id": version_id, "start_match": match_key,
            "rms_error": getattr(cal, "rms_error", None)}


@app.post("/api/calibration/autofix/reject")
async def calibration_autofix_reject(request: Request):
    """Discard the staged auto-fix without adopting it. The drift record is LEFT in
    place so the match stays flagged (❌) for manual recalibration. Returns a
    ``redirect`` to the calibrate page pre-scoped to this match/camera.
    Body: {event, camera?, match_key}."""
    body = await request.json()
    event = body["event"]; camera = body.get("camera", "main")
    match_key = body.get("match_key")
    field_store.clear_pending_autofix(event, camera, match_key)
    q = f"?match={match_key}&camera={camera}" if match_key else f"?camera={camera}"
    return {"status": "ok", "redirect": f"/calibrate{q}"}


# --- Auto-calibration on event load ------------------------------------------
# Spec: docs/superpowers/specs/2026-11-10-auto-calibration-review-design.md.
# One background asyncio task per event; the heavy per-camera work runs in a worker
# thread. Results are REVIEW records (field_store.*_auto_record) — nothing becomes a
# calibration version until the operator confirms it (or saves a manual solve).

_auto_calib_tasks: Dict[str, "asyncio.Task"] = {}
# Fallback tag layout only where no event is known; an event's own season comes
# from web.field.season (its key's year / override).
_AUTO_CALIB_SEASON = field_season_mod.DEFAULT_LAYOUT


def _event_season(event: Optional[str]):
    """The field season ``event`` is played on (web.field.season): its override,
    else its key's year; no event -> the 2026 default."""
    return field_season_mod.season_for_event(event)


def _event_layout(event: Optional[str]) -> Optional[str]:
    """Tag-layout stem for ``event`` — None when its season has no AprilTags."""
    return _event_season(event).tag_layout


def _no_layout_error(event: Optional[str]) -> str:
    return field_season_mod.no_layout_reason(_event_season(event))


def _auto_calib_layout(event: Optional[str]):
    """The composite layout for ``event``: its own record when usable (status
    auto/confirmed — layouts differ between events), else the global default."""
    return load_layout(event_key=event) if event else load_layout()


def _version_source(event: Optional[str], camera: str, source: Optional[dict] = None) -> dict:
    """``source`` for a new calibration version plus ``crop``: the crop (composite
    px) it was solved in. Calibrations are crop-local pixels, so the crop origin is
    part of every calibration — the layout step refuses to move it under them."""
    out = dict(source or {})
    cl = _auto_calib_layout(event).get(camera)
    if cl is not None and not out.get("crop"):
        out["crop"] = [int(v) for v in cl.crop]
    return out


_layout_locks: Dict[str, "asyncio.Lock"] = {}


def _layout_lock(event: str) -> "asyncio.Lock":
    """Serialises writes of an event's layout record (detection, manual save)."""
    lock = _layout_locks.get(event)
    if lock is None:
        lock = _layout_locks[event] = asyncio.Lock()
    return lock


def _auto_calib_running(event: str) -> bool:
    t = _auto_calib_tasks.get(event)
    return t is not None and not t.done()


def _auto_calib_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _auto_calib_mark_manual(event: str, camera: str, version_id: str) -> None:
    """A manual solve-tags save resolves a ready/failed auto record for the camera."""
    try:
        rec = field_store.load_auto_record(event, camera)
        # an operator-accepted epoch ("Confirm good") is superseded by the new version
        if rec and (rec.get("status") in ("ready", "failed")
                    or rec.get("method") == auto_calibrate.OPERATOR_CONFIRM_METHOD):
            field_store.update_auto_record(
                event, camera, status="confirmed", reason="corrected manually",
                resolved_version=version_id, resolved_at=_auto_calib_now())
    except Exception as e:
        print(f"[auto-calib] could not mark {event}/{camera} corrected: {e}")


def _auto_calib_judge():
    """Jev / local Gemma FRC Judge tag-kind judge for the undecoded-tag locator,
    or None when neither JEV_URL (local judge) nor JEV_TYPESAFE_API_TOKEN is set."""
    from web import judge_lifecycle
    if not os.environ.get("JEV_TYPESAFE_API_TOKEN") and not judge_lifecycle.is_local_jev_url():
        return None
    try:
        from web.field import tag_locator
        sess = jev_reader.JevSession()
        if not sess.available:
            return None
        return tag_locator.make_jev_judge(sess)
    except Exception as e:
        print(f"[auto-calib] Jev judge unavailable: {e}")
        return None


def _auto_calib_endgame_clock(video, season) -> Optional[dict]:
    """When the endgame starts in ``video`` (video seconds), from the same match-clock
    OCR scan a processing job runs (and shares its content-keyed cache file):
    ``auto_calibrate.endgame_start_from_clock`` on the countdowns
    ``compute_active_windows`` finds. None when no countdown was read."""
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or total <= 0 or width <= 0 or height <= 0:
        return None
    overhead_height = int(height * OVERHEAD_CROP_RATIO)
    region = scale_ocr_regions(width, overhead_height).get("match_clock")
    sample_step = max(1, int(round(fps * MATCH_CLOCK_SAMPLE_SECONDS)))
    cache = clock_scan_cache_path(video, sample_step, overhead_height)
    try:
        samples = [(int(i), None if v is None else int(v))
                   for i, v in json.loads(cache.read_text())]
    except (OSError, ValueError):
        samples = scan_clock_samples(video, total, sample_step, overhead_height,
                                     lambda o: read_match_clock_roi(o, region))
        try:
            cache.write_text(json.dumps(samples))
        except OSError:
            pass
    _, periods, _, _ = compute_active_windows(samples, fps, total, auto_s=season.auto_s,
                                              teleop_s=season.teleop_s)
    return auto_calibrate.endgame_start_from_clock(samples, fps, periods, season)


def _auto_calib_endgame_window(event: str, camera: str, match_key: str, path, cl, cfg,
                               season, detect) -> dict:
    """The pre-endgame cutoff for ``path`` (season.endgame_layout_switch): the match
    clock, else a camera move found over the full window, else the conservative
    estimate (``auto_calibrate.endgame_cutoff``). Adds ``match``."""
    from web.field import camera_motion
    clock = None
    try:
        clock = _auto_calib_endgame_clock(path, season)
    except Exception as e:
        print(f"[auto-calib] {event}/{camera}: match-clock scan on {match_key} failed: {e}")
    move_t = None
    if not clock:
        try:
            mot = camera_motion.detect_camera_move(path, cl.crop, cfg.window, detect)
            if mot["moved"]:
                move_t = mot["t_s"]
        except Exception as e:
            print(f"[auto-calib] {event}/{camera}: motion check on {match_key} failed: {e}")
    eg = auto_calibrate.endgame_cutoff(season, cfg.window, clock=clock, move_t=move_t)
    eg["match"] = match_key
    print(f"[auto-calib] {event}/{camera}: {match_key} endgame cutoff {eg['cutoff_s']:.1f} s "
          f"({eg['method']})")
    return eg


def _auto_calib_pick_steady(event: str, camera: str, match_key: str, video, cl, cfg,
                            matches=(), season=None):
    """(match_key, video, moved_notes, endgame) for this camera: the reference match
    unless the camera was re-aimed DURING it — one calibration cannot fit both
    framings — in which case the first later match (local footage first, then a
    download) where it held still. ``moved_notes`` lists every match it moved on.

    ``season.endgame_layout_switch`` (2025): the broadcast re-tiles the camera row at
    the endgame, so the motion check (and the caller's calibration) runs only BEFORE
    the endgame and ``endgame`` is that match's cutoff dict
    (``_auto_calib_endgame_window``); a move inside that window still rejects the
    match. Otherwise ``endgame`` is None and the whole window is checked."""
    from web.field import camera_motion
    detect = auto_calibrate.make_detect_fn()
    switch = bool(getattr(season, "endgame_layout_switch", False))
    notes = []
    cands = auto_calibrate.later_reference_videos(
        event, matches, match_key, downloader=auto_calibrate.download_match_video)
    for mk, path in [(match_key, video), *cands]:
        window, eg = cfg.window, None
        if switch:
            eg = _auto_calib_endgame_window(event, camera, mk, path, cl, cfg, season, detect)
            window = (cfg.window[0], eg["cutoff_s"])
        try:
            mot = camera_motion.detect_camera_move(path, cl.crop, window, detect)
        except Exception as e:
            print(f"[auto-calib] {event}/{camera}: motion check on {mk} failed: {e}")
            return mk, path, notes, eg
        if not mot["moved"]:
            return mk, path, notes, eg
        notes.append({"match": mk, "t_s": mot["t_s"], "shift_px": mot["shift_px"]})
        print(f"[auto-calib] {event}/{camera}: {camera_motion.describe(mot)} on {mk} — "
              f"trying a later match")
    # no steady match found: report on the reference
    eg = (_auto_calib_endgame_window(event, camera, match_key, video, cl, cfg, season, detect)
          if switch else None)
    return match_key, video, notes, eg


def _auto_calib_cfg(camera: str, fm) -> "auto_calibrate.AutoCalibConfig":
    """The auto-calibration config for ``camera``. Corners are held to the same gate
    as the job-time per-match corner check (corner_check_max_m), not main's looser
    drift gate: a corner "verified" at 0.48 m (2026hop qm4) is not usable."""
    gate = (CALIB_DRIFT_MAX_M if camera == "main"
            else min(CALIB_DRIFT_MAX_M, float(JobConfig().corner_check_max_m)))
    # verify_min_tags mirrors the job's per-match check (CALIB_CHECK_MIN_TAGS tags
    # under the same gate): verifying an existing epoch on 2-tag frames is what the
    # job itself accepts, so the review card must not call that epoch failed.
    return auto_calibrate.AutoCalibConfig(
        min_tags=3, check_min_tags=CALIB_CHECK_MIN_TAGS,
        verify_min_tags=CALIB_CHECK_MIN_TAGS, drift_max_m=gate,
        field_season=getattr(fm, "season", "") or _AUTO_CALIB_SEASON)


def _auto_calib_joint(event: str, cams: list, run_records: dict, layout: dict, fm,
                      run_match: str, run_video) -> None:
    """Worker-thread body of the joint-lens pass: corners that each failed (or came
    out near their lens fold) on their own lens get ONE lens fitted to all their
    tags from this run (``auto_calibrate.run_joint``). A camera's record becomes the
    joint one only when that validates (ready); otherwise its own record stays, with
    the joint failure noted. Updates ``run_records`` and the stored records."""
    inputs, cfgs = {}, {}
    for cam in cams:
        rec = run_records[cam]
        cfg = _auto_calib_cfg(cam, fm)
        eg = rec.get("endgame_cutoff")
        if eg and eg.get("cutoff_s") is not None:
            cfg = dataclass_replace(cfg, window=(cfg.window[0], float(eg["cutoff_s"])))
        mk = rec.get("match_key")
        video = run_video if mk == run_match else auto_calibrate.local_video_for(mk or "")
        median = None
        fp = field_store.auto_frame_path(event, cam)
        if rec.get("frame") and fp.is_file():
            median = cv2.imread(str(fp))
        cl = layout.get(cam)
        inputs[cam] = {"record": rec, "video": video, "median": median,
                       "masks": cl.masks if cl is not None else ()}
        cfgs[cam] = cfg
    try:
        results = auto_calibrate.run_joint(inputs, fm, cfgs)
    except CalibrationError as e:
        for cam in cams:
            rec = dict(run_records[cam])
            rec["reason"] = (f"{rec.get('reason', '')} [joint lens with "
                             f"{', '.join(c for c in cams if c != cam)} failed: {e}]")
            field_store.save_auto_record(event, cam, rec)
            run_records[cam] = rec
        return
    for cam, res in results.items():
        rec = auto_calibrate.adopt_joint(run_records[cam], res.record)
        if rec.get("method") == auto_calibrate.JOINT_METHOD and res.overlay is not None:
            rec["preview"] = field_store.save_auto_preview(
                event, cam, auto_calibrate.encode_jpeg(res.overlay))
        field_store.save_auto_record(event, cam, rec)
        run_records[cam] = rec
        print(f"[auto-calib] {event}/{cam}: joint lens -> {rec['status']} "
              f"({rec.get('method')}) — {rec.get('reason')}")


def _auto_calibrate_camera(event: str, camera: str, match_key: str, video,
                           cl, fm, matches=(), lenders=()) -> dict:
    """Worker-thread body for one camera: solve/verify, persist record + overlay.
    ``lenders``: sibling corner lenses for a failed full solve (``run_camera``)."""
    cfg = _auto_calib_cfg(camera, fm)
    ref_key = match_key
    season = field_season_mod.season_for_layout(cfg.field_season)
    match_key, video, moved, endgame = _auto_calib_pick_steady(
        event, camera, match_key, video, cl, cfg, matches, season=season)
    if endgame is not None:
        # calibrate on the pre-endgame framing only (aggregate, median, validation)
        cfg = dataclass_replace(cfg, window=(cfg.window[0], float(endgame["cutoff_s"])))
    versions = field_store.load_versions(event, camera)
    epoch = select_epoch(versions, match_key) if versions else None
    masks = (epoch["calibration"].masks if epoch is not None and epoch["calibration"].masks
             else cl.masks)
    res = auto_calibrate.run_camera(video, match_key, camera, cl.crop, fm, versions,
                                    cfg=cfg, masks=masks, judge=_auto_calib_judge(),
                                    lenders=list(lenders))
    rec = res.record
    if endgame is not None:
        how = {"match_clock": "match clock", "match_clock_auto": "auto clock + match length",
               "camera_move": "detected layout switch", "estimate": "match-length estimate"
               }.get(endgame["method"], endgame["method"])
        rec["endgame_cutoff"] = dict(endgame)
        rec["reason"] = (f"{rec.get('reason', '')}; tags taken before the endgame layout "
                         f"switch only (cutoff {endgame['cutoff_s']:.1f} s on "
                         f"{endgame['match']}, from the {how})")
    if moved:
        rec["moved_mid_match"] = moved
        where = ", ".join(f"{n['match']} (~{n['t_s']:.0f} s, {n['shift_px']:.0f} px)"
                          for n in moved)
        if match_key != ref_key:
            note = f"camera moved mid-match on {where} — calibrated on {match_key} instead"
        else:
            note = (f"camera moved mid-match on {where} and no steady later match was "
                    f"found — check carefully")
            if rec.get("status") in ("ready", "verified"):
                rec["status"] = "failed"
        rec["reason"] = f"{note}; {rec.get('reason', '')}"
    rec["crop"] = [int(v) for v in cl.crop]      # the crop this candidate is solved in
    rec["preview"] = None
    rec["frame"] = None
    if res.overlay is not None:
        rec["preview"] = field_store.save_auto_preview(
            event, camera, auto_calibrate.encode_jpeg(res.overlay))
    if res.median is not None:
        rec["frame"] = field_store.save_auto_frame(
            event, camera, auto_calibrate.encode_jpeg(res.median))
    field_store.save_auto_record(event, camera, rec)
    return rec


async def _run_auto_calibrate(event: str, matches: list, cameras=None,
                              force: bool = False) -> None:
    """Auto-calibrate every (or the given) layout camera of ``event`` sequentially.
    Skips cameras whose record is ready/verified/confirmed unless ``force``. One
    camera failing never stops the others; every failure lands in its record."""
    layout = _auto_calib_layout(event)
    # Every camera the default OR the event layout knows: one the event's broadcast
    # turns out not to have still gets a (failed) record saying so.
    names = list(cameras or dict.fromkeys(list(layout) + list(load_layout())))
    todo = []
    for cam in names:
        why = auto_calibrate.skip_reason(field_store.load_auto_record(event, cam), force)
        if why:
            print(f"[auto-calib] {event}/{cam}: {why} — skipped")
            continue
        todo.append(cam)
    if not todo:
        return
    season = _event_season(event)
    if not season.tag_layout:
        # A field with no AprilTag layout (<= 2022, or a year we have no data for):
        # nothing to solve against — never silently fall back to the 2026 field.
        reason = field_season_mod.no_layout_reason(season)
        print(f"[auto-calib] {event}: {reason}")
        for cam in todo:
            field_store.save_auto_record(event, cam,
                                         auto_calibrate.new_record("failed", reason))
        return
    for cam in todo:
        field_store.save_auto_record(event, cam, auto_calibrate.new_record(
            "running", "queued — finding reference footage"))
    print(f"[auto-calib] {event}: cameras {todo} (force={force}, field "
          f"{season.tag_layout})")
    try:
        match_key, video = await asyncio.to_thread(
            auto_calibrate.resolve_reference_video, event, matches,
            downloader=auto_calibrate.download_match_video)
    except Exception as e:
        reason = (str(e) if isinstance(e, auto_calibrate.AutoCalibError)
                  else f"reference footage failed: {e}")
        print(f"[auto-calib] {event}: {reason}")
        for cam in todo:
            field_store.save_auto_record(event, cam,
                                         auto_calibrate.new_record("failed", reason))
        return
    print(f"[auto-calib] {event}: reference match {match_key} ({video})")
    # Layout step (once per event, before any camera): detect this broadcast's
    # composite tiling unless the event already has a layout record.
    try:
        async with _layout_lock(event):
            await asyncio.to_thread(auto_calibrate.ensure_event_layout, event, video)
    except Exception as e:
        print(f"[auto-calib] {event}: layout detection failed ({e}) — using the "
              f"existing/default layout")
    layout = _auto_calib_layout(event)
    fm = FieldModel.load(season.tag_layout)
    from web.field import lens_borrow
    run_records = {}       # this run's results: a ready corner can lend its lens

    def lenders_for(cam):
        return lens_borrow.find_lenders(
            cam, list(layout), lambda c: field_store.load_versions(event, c), match_key,
            run_records)

    async def run_one(cam, lenders):
        field_store.save_auto_record(event, cam, auto_calibrate.new_record(
            "running", f"aggregating AprilTags on {match_key}"
            + (f" (lens from {lenders[0].camera})" if lenders and cam in run_records
               else ""), match_key=match_key))
        t0 = time.time()
        try:
            rec = await asyncio.to_thread(_auto_calibrate_camera, event, cam,
                                          match_key, video, layout[cam], fm, matches,
                                          lenders)
            print(f"[auto-calib] {event}/{cam}: {rec['status']} ({rec.get('method')}) "
                  f"in {time.time() - t0:.0f}s — {rec.get('reason')}")
            run_records[cam] = rec
        except Exception as e:
            import traceback
            traceback.print_exc()
            reason = (str(e) if isinstance(e, auto_calibrate.AutoCalibError)
                      else f"{type(e).__name__}: {e}")
            print(f"[auto-calib] {event}/{cam}: failed — {reason}")
            field_store.save_auto_record(event, cam, auto_calibrate.new_record(
                "failed", reason, match_key=match_key))

    for cam in todo:
        if cam not in layout:
            field_store.save_auto_record(event, cam, auto_calibrate.new_record(
                "failed", "camera not present in this event's broadcast layout",
                match_key=match_key))
            print(f"[auto-calib] {event}/{cam}: not in the event layout — skipped")
            continue
        await run_one(cam, lenders_for(cam))
    # Second pass: a corner that failed before a sibling became ready retries with
    # that sibling's lens (only failures retry; a camera that solved stays as is).
    for cam in todo:
        if cam in layout:
            lenders = lenders_for(cam)
            if lens_borrow.should_retry(run_records.get(cam), cam, lenders):
                print(f"[auto-calib] {event}/{cam}: retrying with a lens from "
                      f"{', '.join(l.camera for l in lenders)}")
                await run_one(cam, lenders)
    # Joint pass: two or more corners that each failed (or came out near their lens
    # fold) on their own share ONE lens fitted to all their tags. Corner cameras of
    # a broadcast are identical units; ~5 tags each can't pin a lens, both can.
    joint_cams = [c for c in todo if c in layout
                  and auto_calibrate.joint_candidate(run_records.get(c), c)]
    if len(joint_cams) >= 2:
        print(f"[auto-calib] {event}: joint lens over {', '.join(joint_cams)}")
        try:
            await asyncio.to_thread(_auto_calib_joint, event, joint_cams, run_records,
                                    layout, fm, match_key, video)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[auto-calib] {event}: joint lens pass crashed: {e}")


def _auto_calib_task_done(event: str, task) -> None:
    if _auto_calib_tasks.get(event) is task:
        _auto_calib_tasks.pop(event, None)
    if not task.cancelled() and task.exception() is not None:
        print(f"[auto-calib] {event}: run crashed: {task.exception()!r}")


def _schedule_auto_calibrate(event: str, matches, cameras=None,
                             force: bool = False) -> bool:
    """Start the background run for ``event``. Returns False (and starts nothing) if
    one is already in progress. Must be called from the event loop."""
    if _auto_calib_running(event):
        return False
    task = asyncio.get_running_loop().create_task(
        _run_auto_calibrate(event, list(matches or []), cameras, force))
    _auto_calib_tasks[event] = task
    task.add_done_callback(lambda t, e=event: _auto_calib_task_done(e, t))
    return True


def _auto_calib_public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "calibration"}


@app.get("/api/calibration/auto/status")
async def calibration_auto_status(event: str):
    """{event, running, cameras: {cam: record-without-calibration}}; cameras with no
    record are omitted. A ``running`` record with no live task (server restarted
    mid-run) is reported — and persisted — as failed so the page stops polling."""
    running = _auto_calib_running(event)
    cams = {}
    for cam in _auto_calib_layout(event):
        rec = field_store.load_auto_record(event, cam)
        if rec is None:
            continue
        if rec.get("status") == "running" and not running:
            rec = field_store.update_auto_record(
                event, cam, status="failed",
                reason="interrupted (server restarted mid-run) — re-run") or rec
        cams[cam] = _auto_calib_public(rec)
    return {"event": event, "running": running, "cameras": cams}


def _predicted_tags(cal, fm, image_size) -> dict:
    """{tag id: [u, v]} — where each field tag facing the camera should appear (crop
    px) under ``cal``. The calibrate page draws these so the operator can place an
    undecoded tag with ONE click near its label."""
    from web.field import tag_locator as _tl
    out = {}
    for tid in fm.tags:
        try:
            p = _tl.predict_tag(cal, fm, tid, tuple(image_size))
        except Exception:
            p = None
        if p is not None:
            out[str(int(tid))] = [round(float(p[0][0]), 1), round(float(p[0][1]), 1)]
    return out


@app.get("/api/calibration/predicted-tags")
async def calibration_predicted_tags(event: str, camera: str = "main"):
    """Predicted tag positions under the camera's auto-calibration candidate (ready or
    failed), for one-click placement in the manual editor. {tags, crop, status} or
    {tags: {}} when there is no candidate."""
    rec = field_store.load_auto_record(event, camera)
    if not rec or not rec.get("calibration"):
        return {"tags": {}, "crop": None, "status": rec.get("status") if rec else None}
    cal = CameraCalibration.from_json(rec["calibration"])
    season = cal.field_season or _event_layout(event)
    if not season:
        return {"tags": {}, "crop": rec.get("crop"), "status": rec.get("status")}
    fm = FieldModel.load(season)
    size = cal.image_size or (rec.get("crop") or [0, 0, 1920, 1080])[2:4]
    return {"tags": _predicted_tags(cal, fm, size), "crop": rec.get("crop"),
            "status": rec.get("status")}


@app.get("/api/calibration/auto/preview")
async def calibration_auto_preview(event: str, camera: str = "main"):
    """The auto-calibration overlay JPEG for (event, camera); 404 if none."""
    rec = field_store.load_auto_record(event, camera)
    path = field_store.auto_preview_path(event, camera)
    if not rec or not rec.get("preview") or not path.is_file():
        return JSONResponse(status_code=404, content={"error": "no auto-calibration preview"})
    return FileResponse(str(path), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/calibration/auto/frame")
async def calibration_auto_frame(event: str, camera: str = "main"):
    """The raw temporal-median camera frame (no overlay) for (event, camera); 404 if none."""
    rec = field_store.load_auto_record(event, camera)
    path = field_store.auto_frame_path(event, camera)
    if not rec or not rec.get("frame") or not path.is_file():
        return JSONResponse(status_code=404, content={"error": "no auto-calibration frame"})
    return FileResponse(str(path), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


@app.post("/api/calibration/auto/run")
async def calibration_auto_run(request: Request):
    """(Re)start auto-calibration. Body: {event, camera?, force?}. ``force`` also
    re-runs ready/verified/confirmed records. 409 while a run is in progress."""
    body = await request.json()
    event = body.get("event")
    if not event:
        return JSONResponse(status_code=400, content={"error": "event is required"})
    camera = body.get("camera")
    layout = _auto_calib_layout(event)
    if camera and camera not in layout:
        return JSONResponse(status_code=400, content={"error": f"unknown camera '{camera}'"})
    if _auto_calib_running(event):
        return JSONResponse(status_code=409, content={
            "error": f"auto-calibration already running for {event}"})
    matches = (current_event.get("matches") or []
               if current_event and current_event.get("event_key") == event else [])
    cameras = [camera] if camera else list(layout)
    _schedule_auto_calibrate(event, matches, cameras, bool(body.get("force")))
    return {"status": "started", "event": event, "cameras": cameras,
            "force": bool(body.get("force"))}


@app.post("/api/calibration/auto/confirm")
async def calibration_auto_confirm(request: Request):
    """Promote a ``ready`` auto-calibration to a new version. start_match is None if
    the camera had no versions, else the reference match; masks + top crop carry
    from the covering epoch. Body: {event, camera}."""
    body = await request.json()
    event = body.get("event"); camera = body.get("camera", "main")
    rec = field_store.load_auto_record(event, camera) if event else None
    if rec is None:
        return JSONResponse(status_code=404, content={"error": "no auto-calibration record"})
    if rec.get("status") != "ready" or not rec.get("calibration"):
        return JSONResponse(status_code=400, content={
            "error": f"only a ready auto-calibration can be confirmed "
                     f"(status: {rec.get('status')})"})
    cur = _auto_calib_layout(event).get(camera)
    run_crop = rec.get("crop")
    if run_crop and (cur is None or max(abs(int(run_crop[0]) - cur.crop[0]),
                                        abs(int(run_crop[1]) - cur.crop[1]))
                     > auto_calibrate.LAYOUT_ORIGIN_TOL_PX):
        now = list(cur.crop) if cur is not None else None
        return JSONResponse(status_code=409, content={
            "error": f"the broadcast layout changed since this run (solved in crop "
                     f"{list(run_crop)}, now {now}) — re-run auto-calibration"})
    cal = CameraCalibration.from_json(rec["calibration"])
    match_key = rec.get("match_key")
    versions = field_store.load_versions(event, camera)
    start_match = match_key if versions else None
    prev = select_epoch(versions, match_key) if versions else None
    if prev is not None:
        cal.masks = prev["calibration"].masks
        cal.robot_track_top_crop = prev["calibration"].robot_track_top_crop
    version_id = field_store.save_version(
        event, camera, cal, start_match=start_match, label="auto (confirmed)",
        source=_version_source(event, camera, {
            "auto_tags": rec.get("auto_tags") or {},
            "manual_tags": rec.get("manual_tags") or [],
            "holdout_ids": [], "timestamp": rec.get("timestamp"),
            "match_key": match_key, "method": "auto",
            "metrics": rec.get("metrics"),
            **{k: rec[k] for k in ("lens_from", "lens_version_id", "lens_kind",
                                   "lens_partner", "lens_partners", "joint")
               if rec.get(k)},
            "crop": list(run_crop) if run_crop else (list(cur.crop) if cur else None)}))
    rec = field_store.update_auto_record(
        event, camera, status="confirmed",
        reason=f"confirmed ({rec.get('method')}) — version {version_id}",
        resolved_version=version_id, resolved_at=_auto_calib_now())
    print(f"[auto-calib] {event}/{camera}: confirmed -> version {version_id} "
          f"(start_match={start_match})")
    try:   # confirming a calibration also confirms the layout it was solved in
        from web.field import composite_layout as _cl
        lrec = _cl.load_event_layout_record(event)
        if lrec and lrec.get("status") == "auto":
            _cl.save_event_layout(event, lrec, status="confirmed",
                                  source=lrec.get("source") or "detect",
                                  **{k: lrec[k] for k in ("reason", "detected") if k in lrec})
    except Exception as e:
        print(f"[auto-calib] {event}: could not promote the layout record: {e}")
    return {"status": "ok", "version_id": version_id, "start_match": start_match,
            "record": _auto_calib_public(rec)}


@app.post("/api/calibration/auto/dismiss")
async def calibration_auto_dismiss(request: Request):
    """Mark the auto record failed ("dismissed — calibrate manually"). Body: {event, camera}."""
    body = await request.json()
    event = body.get("event"); camera = body.get("camera", "main")
    rec = field_store.load_auto_record(event, camera) if event else None
    if rec is None:
        return JSONResponse(status_code=404, content={"error": "no auto-calibration record"})
    if rec.get("status") == "running" and _auto_calib_running(event):
        return JSONResponse(status_code=409, content={
            "error": "auto-calibration is still running for this camera"})
    rec = field_store.update_auto_record(event, camera, status="failed",
                                         reason="dismissed — calibrate manually")
    return {"status": "ok", "record": _auto_calib_public(rec)}


def _json_content_type(request: Request) -> bool:
    """True when the request body is declared application/json. A cross-site page
    can only send that with a CORS preflight, which this app never grants (no CORS
    middleware) — so a JSON-only state-changing route needs no extra CSRF token."""
    ct = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    return ct == "application/json"


@app.post("/api/calibration/auto/accept")
async def calibration_auto_accept(request: Request):
    """"Confirm good": the operator says the camera's EXISTING epoch (the record's
    ``epoch``) looks right although the auto run came out failed / ready. Marks the
    record ``confirmed`` (settled: a later event load never re-runs it; Re-run /
    force still does) WITHOUT saving a calibration version; metrics, overlay and the
    auto run's verdict stay on the record. Body (application/json only — the CSRF
    guard): {event, camera}."""
    if not _json_content_type(request):
        return JSONResponse(status_code=415, content={
            "error": "Content-Type must be application/json"})
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"error": "body must be an object"})
    event = body.get("event"); camera = body.get("camera", "main")
    rec = field_store.load_auto_record(event, camera) if event else None
    if rec is None:
        return JSONResponse(status_code=404, content={"error": "no auto-calibration record"})
    st = rec.get("status")
    if st == "running":
        return JSONResponse(status_code=409, content={
            "error": "auto-calibration is still running for this camera"})
    if st not in ("failed", "ready"):
        return JSONResponse(status_code=400, content={
            "error": f"only a failed or ready record can be confirmed as is (status: {st})"})
    epoch = rec.get("epoch")
    if not epoch:
        return JSONResponse(status_code=400, content={
            "error": "this camera has no existing calibration epoch to keep — "
                     "correct it manually or re-run"})
    versions = field_store.load_versions(event, camera)
    if not any(v.get("version_id") == epoch for v in versions):
        return JSONResponse(status_code=409, content={
            "error": f"epoch {epoch} no longer exists — re-run auto-calibration"})
    cur = select_epoch(versions, rec.get("match_key"))
    if cur is not None and cur.get("version_id") != epoch:
        return JSONResponse(status_code=409, content={
            "error": f"{rec.get('match_key')} is now covered by version "
                     f"{cur.get('version_id')}, not epoch {epoch} — re-run auto-calibration"})
    now = _auto_calib_now()
    prior = rec.get("reason") or ""
    rec = field_store.update_auto_record(
        event, camera, status="confirmed", method=auto_calibrate.OPERATOR_CONFIRM_METHOD,
        reason=(f"operator confirmed epoch {epoch} looks right — kept as is, no new "
                f"version saved (auto run said {st}"
                + (f" ({rec.get('method')}): {prior}" if prior else f" ({rec.get('method')})")
                + ")"),
        resolved_at=now,
        operator_confirmed={"epoch": epoch, "at": now, "from_status": st,
                            "from_method": rec.get("method")})
    print(f"[auto-calib] {event}/{camera}: operator confirmed epoch {epoch} (was {st})")
    return {"status": "ok", "epoch": epoch, "record": _auto_calib_public(rec)}


# --- Per-match corner calibration log ----------------------------------------

@app.get("/api/calibration/per-match")
async def calibration_per_match(event: str):
    """{event, cameras: {camera: {match_key: entry}}} — what the job-time corner step
    did per match (kept / adopted / dropped / failed_kept / rejected)."""
    cams = {}
    for cam in dict.fromkeys(list(_auto_calib_layout(event)) + list(load_layout())):
        log = field_store.load_permatch_log(event, cam)
        if log:
            cams[cam] = log
    return {"event": event, "cameras": cams}


@app.get("/api/calibration/per-match/preview")
async def calibration_per_match_preview(event: str, camera: str, match: str):
    """Overlay JPEG (on the match's median frame) for one per-match entry; 404 if none."""
    e = field_store.load_permatch_log(event, camera).get(match)
    p = field_store.permatch_preview_path(event, camera, match)
    if not e or not e.get("preview") or not p.is_file():
        return JSONResponse(status_code=404, content={"error": "no per-match preview"})
    return FileResponse(str(p), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/calibration/per-match/reject")
async def calibration_per_match_reject(request: Request):
    """Operator rejects a match's per-match corner result. An adopted version is
    flagged rejected (load_versions / select_epoch then ignore it) and later jobs on
    this match never re-adopt (the corner is dropped unless its covering epoch
    checks out). Body: {event, camera, match}."""
    body = await request.json()
    event, camera, match = body.get("event"), body.get("camera"), body.get("match")
    e = field_store.load_permatch_log(event, camera).get(match) if event and camera else None
    if not e:
        return JSONResponse(status_code=404, content={"error": "no per-match entry"})
    if e.get("status") == "rejected":
        return {"status": "ok", "entry": e}
    vid = e.get("version_id")
    if vid:
        field_store.set_version_rejected(event, camera, vid, True)
    e = field_store.update_permatch_entry(
        event, camera, match, status="rejected", prev_status=e.get("status"),
        rejected_version=vid, rejected_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(f"[corner-calib] {event}/{camera} {match}: rejected by operator (version {vid})")
    return {"status": "ok", "entry": e}


@app.post("/api/calibration/per-match/restore")
async def calibration_per_match_restore(request: Request):
    """Undo a reject: un-flag the version and restore the entry's previous status.
    Body: {event, camera, match}."""
    body = await request.json()
    event, camera, match = body.get("event"), body.get("camera"), body.get("match")
    e = field_store.load_permatch_log(event, camera).get(match) if event and camera else None
    if not e:
        return JSONResponse(status_code=404, content={"error": "no per-match entry"})
    if e.get("status") != "rejected":
        return {"status": "ok", "entry": e}
    vid = e.get("rejected_version")
    if vid:
        field_store.set_version_rejected(event, camera, vid, False)
    prev = e.get("prev_status") or ("adopted" if vid else e.get("job_outcome") or "kept")
    e = field_store.update_permatch_entry(event, camera, match, status=prev,
                                          version_id=vid or e.get("version_id"),
                                          rejected_at=None)
    return {"status": "ok", "entry": e}


# --- Per-event broadcast layout ----------------------------------------------

def _layout_payload(event: str) -> dict:
    from web.field import composite_layout as _cl
    rec = _cl.load_event_layout_record(event)
    eff = _auto_calib_layout(event)
    frame_size = (rec or {}).get("frame_size") or [1920, 1080]
    if rec is not None:
        rec = {k: v for k, v in rec.items() if k != "diag"}
    return {"event": event, "record": rec,
            "effective": {"cameras": {n: {"crop": list(c.crop),
                                          "masks": [list(m) for m in c.masks]}
                                      for n, c in eff.items()}},
            "frame_size": frame_size,
            "has_preview": _cl.event_layout_preview_path(event).is_file()}


@app.get("/api/calibration/layout")
async def calibration_layout(event: str):
    """{event, record (event layout record without diag, or null), effective
    layout (cameras with crop + masks, what load_layout(event_key) returns),
    frame_size, has_preview}."""
    return _layout_payload(event)


@app.get("/api/calibration/layout/preview")
async def calibration_layout_preview(event: str):
    """JPEG of the composite median frame with the layout's crops + masks; 404 if none."""
    from web.field import composite_layout as _cl
    p = _cl.event_layout_preview_path(event)
    if not p.is_file():
        return JSONResponse(status_code=404, content={"error": "no layout preview"})
    return FileResponse(str(p), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _layout_reference_video(event: str):
    """Footage for the layout drawing canvas: the layout record's diag.video when it
    is a file under the footage dirs, else the event's local reference match. Never
    a caller-supplied path."""
    from web.field import composite_layout as _cl
    roots = [Path(d).resolve() for d in (*auto_calibrate.FOOTAGE_DIRS,
                                         auto_calibrate.DOWNLOAD_DIR)]
    rec = _cl.load_event_layout_record(event) or {}
    vid = (rec.get("diag") or {}).get("video")
    if vid:
        try:
            p = Path(vid).resolve()
            if p.is_file() and any(r == p.parent or r in p.parents for r in roots):
                return p
        except (OSError, ValueError):
            pass
    matches = (current_event.get("matches") or []
               if current_event and current_event.get("event_key") == event else [])
    try:
        _mk, path, _dl = auto_calibrate.pick_reference_match(event, matches)
    except Exception:
        return None
    return Path(path) if path else None


@app.get("/api/calibration/layout/frame")
async def calibration_layout_frame(event: str, t: float = 60.0, saved: bool = False):
    """Full-resolution composite JPEG (no crops drawn) of the event's reference
    footage at ``t`` seconds (clamped to the duration), for drawing the layout by
    hand. ``X-Video-Duration`` / ``X-Video-Time`` headers carry the duration and the
    time actually used. ``saved=true`` (or no footage) serves the saved median frame;
    404 when there is nothing."""
    from web.field import composite_layout as _cl
    if not event or _cl._safe(event) != event:
        return JSONResponse(status_code=400, content={"error": "bad event key"})
    hdr = {"Cache-Control": "no-store"}
    video = None if saved else _layout_reference_video(event)
    if video is not None:
        def _grab():
            cap = cv2.VideoCapture(str(video))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                dur = (n / fps) if n > 0 else 0.0
                tt = max(0.0, min(float(t), max(0.0, dur - 1.0 / fps))) if dur else max(0.0, float(t))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt * fps))
                ok, fr = cap.read()
                return (fr if ok else None), dur, tt
            finally:
                cap.release()
        frame, dur, tt = await asyncio.to_thread(_grab)
        if frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                return Response(buf.tobytes(), media_type="image/jpeg", headers={
                    **hdr, "X-Video-Duration": f"{dur:.2f}", "X-Video-Time": f"{tt:.2f}",
                    "X-Frame-Source": "video"})
    fp = auto_calibrate.layout_frame_path(event)
    if fp.is_file():
        return FileResponse(str(fp), media_type="image/jpeg",
                            headers={**hdr, "X-Video-Duration": "0", "X-Video-Time": "0",
                                     "X-Frame-Source": "saved"})
    return JSONResponse(status_code=404, content={"error": "no footage or saved frame"})


@app.post("/api/calibration/layout")
async def calibration_layout_save(request: Request):
    """Manual layout correction. Body: {event, cameras: {name: {crop, masks?}},
    frame_size?, force?} -> saved with status "confirmed". Refused (409) when it
    would move the crop ORIGIN of a camera that has calibration versions (they are
    crop-local pixels) unless ``force``."""
    from web.field import composite_layout as _cl
    body = await request.json()
    event = body.get("event")
    cams_in = body.get("cameras") or {}
    if not event or not cams_in:
        return JSONResponse(status_code=400, content={"error": "event and cameras are required"})
    try:
        new = _cl.layout_to_cameras({"cameras": {
            n: {"crop": v["crop"], "masks": v.get("masks") or []} for n, v in cams_in.items()}})
    except (KeyError, TypeError, ValueError) as e:
        return JSONResponse(status_code=400, content={"error": f"bad layout: {e}"})
    if "main" not in new:
        return JSONResponse(status_code=400, content={"error": "a layout needs a main camera"})
    if not "".join(c for c in str(event) if c.isalnum() or c in "_-"):
        return JSONResponse(status_code=400, content={"error": f"bad event key {event!r}"})
    if _auto_calib_running(event) or _layout_lock(event).locked():
        return JSONResponse(status_code=409, content={
            "error": f"auto-calibration or layout detection is running for {event}"})
    default = load_layout()
    versions = {c: field_store.load_versions(event, c) for c in set(default) | set(new)}
    conflicts = auto_calibrate.layout_conflicts(new, versions, default)
    if conflicts and not body.get("force"):
        return JSONResponse(status_code=409, content={
            "error": "this would move the crop origin under existing calibrations: "
                     + "; ".join(conflicts) + " (resend with force to override)",
            "conflicts": conflicts})
    old = _cl.load_event_layout_record(event) or {}
    frame_size = body.get("frame_size") or old.get("frame_size") or [1920, 1080]
    extra = {"reason": "edited manually" + (" (forced over: " + "; ".join(conflicts) + ")"
                                            if conflicts else "")}
    if old.get("detected"):
        extra["detected"] = old["detected"]
    before = _auto_calib_layout(event)
    async with _layout_lock(event):
        try:
            _cl.save_event_layout(event, dict(auto_calibrate.cameras_to_dict(new, frame_size),
                                              diag=old.get("diag") or {},
                                              confidence=old.get("confidence") or {}),
                                  status="confirmed", source="manual", **extra)
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
    stale = auto_calibrate.invalidate_stale_auto_records(event, before, new)
    if stale:
        print(f"[auto-calib] {event}: layout edit invalidated ready results for {stale}")
    try:
        auto_calibrate.refresh_layout_preview(event)
    except Exception as e:
        print(f"[auto-calib] {event}: layout preview refresh failed: {e}")
    print(f"[auto-calib] {event}: layout confirmed manually ({sorted(new)})")
    return {"status": "ok", **_layout_payload(event)}


@app.post("/api/calibration/layout/redetect")
async def calibration_layout_redetect(request: Request):
    """Re-run broadcast layout detection on the event's reference footage (same
    adopt / keep rules as the auto-calibration layout step; a confirmed layout is
    only replaced with ``replace_confirmed``). Body: {event, replace_confirmed?}.
    409 while a run or another layout write is in progress."""
    body = await request.json()
    event = body.get("event")
    if not event:
        return JSONResponse(status_code=400, content={"error": "event is required"})
    if _auto_calib_running(event) or _layout_lock(event).locked():
        return JSONResponse(status_code=409, content={
            "error": f"auto-calibration or layout detection is running for {event}"})
    matches = (current_event.get("matches") or []
               if current_event and current_event.get("event_key") == event else [])
    try:
        async with _layout_lock(event):
            _mk, video = await asyncio.to_thread(
                auto_calibrate.resolve_reference_video, event, matches,
                downloader=auto_calibrate.download_match_video)
            await asyncio.to_thread(auto_calibrate.ensure_event_layout, event, video,
                                    force=True,
                                    replace_confirmed=bool(body.get("replace_confirmed")))
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"layout detection failed: {e}"})
    return {"status": "ok", **_layout_payload(event)}


@app.get("/api/calibration/epoch")
async def get_calibration_epoch(event: str, camera: str = "main",
                                match: str | None = None):
    """The calibration version whose epoch covers ``match`` (latest version when
    match is omitted), including the stored solve inputs (``source``) so the
    calibrate page can restore correspondences and re-preview the solve."""
    versions = field_store.load_versions(event, camera)
    v = select_epoch(versions, match or None)
    if v is None:
        return {"version": None}
    return {"version": {
        "version_id": v["version_id"], "start_match": v["start_match"],
        "label": v["label"], "created_at": v["created_at"],
        "rms_error": getattr(v["calibration"], "rms_error", None),
        "mode": getattr(v["calibration"], "mode", None),
        "source": v.get("source")}}


@app.post("/api/calibration/frame")
async def calibration_frame(request: Request):
    """Grab a frame cropped to the requested camera's region from the composite
    layout (masks applied). Body: {timestamp?: seconds (default 75), match_key?,
    video_path?, camera?, aggregate?} — match_key reads the loaded event's video for
    that match (see _read_composite_frame for source precedence); aggregate returns
    the median of nearby frames (local footage only; ``aggregated`` in the response
    says whether it was applied).
    Returns {frame: b64 jpeg, width, height} where width/height are the CROPPED size.
    Pixel coords are crop-local (origin at the camera crop's top-left)."""
    body = await request.json()
    info: dict = {}
    frame, err = await asyncio.to_thread(_read_composite_frame, body, info)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    camera = body.get("camera", "main")
    layout = _auto_calib_layout(body.get("event"))
    cl = layout.get(camera)
    if cl is None:
        return JSONResponse(status_code=400, content={"error": f"unknown camera '{camera}'"})
    cx, cy, cw, ch = cl.crop
    main = frame[cy:cy + ch, cx:cx + cw].copy()
    for (mx, my, mw, mh) in cl.masks:
        main[my:my + mh, mx:mx + mw] = 0
    season = _event_layout(body.get("event"))
    detected = {}
    if season:                         # a field without AprilTags: frame only
        fm = FieldModel.load(season)
        det = detect_tags(main)
        detected = {str(tid): det[tid].tolist() for tid in det if tid in fm.tags}
    ok2, buf = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok2:
        return JSONResponse(status_code=500, content={"error": "jpeg encode failed"})
    b64 = base64.b64encode(buf.tobytes()).decode()
    return {"frame": b64, "width": int(main.shape[1]), "height": int(main.shape[0]),
            "detected_tags": detected, "aggregated": bool(info.get("aggregated"))}


@app.post("/api/calibration/refine-tag")
async def calibration_refine_tag(request: Request):
    """Manual-locate -> auto-refine. Body: {camera?, timestamp?, match_key? | video_path?,
    aggregate?, u, v, id} (aggregate reuses the cached median frame /frame returned).
    Reads the same source frame the page grabbed (match video / video_path /
    CALIB_TEST_VIDEO), crops to the camera's composite region, runs tag detection
    in an upscaled ROI around (u,v), and returns {corners: [[u,v]x4]} in
    crop-pixel coords, or {corners: null}."""
    from web.field.apriltag_detect import detect_tags_in_roi
    body = await request.json()
    camera = body.get("camera", "main")
    tid = int(body["id"])
    frame, err = await asyncio.to_thread(_read_composite_frame, body)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    cl = _auto_calib_layout(body.get("event")).get(camera)
    if cl is None:
        return JSONResponse(status_code=400, content={"error": f"unknown camera '{camera}'"})
    cx, cy, cw, ch = cl.crop
    crop = frame[cy:cy + ch, cx:cx + cw]
    corners = detect_tags_in_roi(crop, (float(body["u"]), float(body["v"])), tid)
    return {"corners": corners.tolist() if corners is not None else None}


# The field wireframe lives in web/hud_draw.py (shared with the HUD renderer).
_draw_field_overlay = hud_draw.draw_field_wireframe


@app.post("/api/calibration/solve-homography")
async def calibration_solve_homography(request: Request):
    """Body: {event?, camera?, timestamp?, image_size:[w,h], points:[{u,v,x,y},...]}.
    Fits a ground-plane homography from clicked (pixel<->field-xy) correspondences,
    saves it, and returns RMS + an overlay JPEG (reprojected field perimeter + 2 m
    grid drawn on the same frame) for visual verification."""
    body = await request.json()
    event = body.get("event", "test"); camera = body.get("camera", "main")
    pts = body.get("points", [])
    if len(pts) < 4:
        return JSONResponse(status_code=400, content={"error": "need >= 4 points"})
    img_pts = np.array([[p["u"], p["v"]] for p in pts], float)
    fld_xy = np.array([[p["x"], p["y"]] for p in pts], float)
    image_size = tuple(body.get("image_size", [1920, 1080]))
    season = _event_layout(event) or ""
    try:
        cal = Calibrator.solve_ground_homography(img_pts, fld_xy, image_size, season)
    except CalibrationError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    start_match = body.get("start_match")
    label = body.get("label")
    prev = select_epoch(field_store.load_versions(event, camera), start_match)
    existing = prev["calibration"] if prev else None
    if existing is not None:
        cal.masks = existing.masks
        cal.robot_track_top_crop = existing.robot_track_top_crop
    field_store.save_version(event, camera, cal, start_match=start_match, label=label,
                             source=_version_source(event, camera, {"method": "homography"}))

    # Build overlay on the same frame/timestamp (and same source video).
    fm = FieldModel.load(season) if season else None
    frame, _frame_err = await asyncio.to_thread(_read_composite_frame, body)
    overlay_b64 = None
    cl = _auto_calib_layout(event).get(camera)
    if frame is not None and cl is not None and fm is not None:
        cx, cy, cw, ch = cl.crop
        main = frame[cy:cy + ch, cx:cx + cw].copy()
        for (mx, my, mw_, mh_) in cl.masks:
            main[my:my + mh_, mx:mx + mw_] = 0
        _draw_field_overlay(main, cal, fm)
        # clicked points
        for p in pts:
            cv2.circle(main, (int(p["u"]), int(p["v"])), 5, (0,0,255), -1)
        okj, buf = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if okj:
            overlay_b64 = base64.b64encode(buf.tobytes()).decode()
    return {"status": "ok", "rms_error": cal.rms_error, "n_points": len(pts),
            "overlay": overlay_b64}


def _tag_id_of(key: str) -> int:
    return int(key[1:]) if key[:1] in ("a", "m") else int(key)


def _solve_tags_lender(event: str, camera: str, lens_from: str, start_match,
                       version_id: Optional[str] = None):
    """(LensLender, None) for solve-tags ``lens_from``: the lender camera's version
    covering ``start_match`` (or exactly ``version_id``, a re-preview's pin), or
    (None, error) — main never lends/borrows, a camera can't borrow its own lens."""
    from web.field import lens_borrow
    why = lens_borrow.borrow_rule_error(camera, lens_from)
    if why:
        return None, why
    versions = field_store.load_versions(event, lens_from)
    if version_id:
        ep = next((v for v in versions if v["version_id"] == version_id), None)
        if ep is None:
            return None, f"{lens_from} has no calibration version {version_id}"
    else:
        ep = select_epoch(versions, start_match)
        if ep is None:
            return None, f"{lens_from} has no calibration version to borrow a lens from"
    return lens_borrow.LensLender(lens_from, ep["calibration"], ep["version_id"]), None


def _tag_corr(fm, auto: dict, manual: list) -> dict:
    """solve-tags correspondences: auto tags -> 4 corners ("a<id>"), manual clicks ->
    the tag centre ("m<id>"); tags the field model does not know are skipped."""
    corr = {}
    for sid, corners in (auto or {}).items():
        tid = int(sid)
        if tid in fm.tags:
            corr[f"a{tid}"] = (np.array(corners, float).reshape(-1, 2),
                               fm.tag_corners_3d(tid))
    for m in manual or []:
        tid = int(m["id"])
        if tid in fm.tags:
            center3d = fm.tag_corners_3d(tid).mean(axis=0).reshape(1, 3)
            corr[f"m{tid}"] = (np.array([[float(m["u"]), float(m["v"])]], float),
                               center3d)
    return corr


def _lens_cameras(event: Optional[str]) -> list:
    """Every camera the event's OR the default layout knows (lens sharing candidates)."""
    return list(dict.fromkeys(list(_auto_calib_layout(event)) + list(load_layout())))


def _lens_options(event: str, camera: str, match_key: Optional[str]) -> dict:
    from web.field import lens_borrow
    return lens_borrow.lens_options(camera, _lens_cameras(event),
                                    lambda c: field_store.load_versions(event, c),
                                    match_key)


@app.get("/api/calibration/lens-options")
async def calibration_lens_options(event: str, camera: str = "main",
                                   match: str | None = None):
    """The calibrate page's Lens selector for ``camera``: {options, default, hint}
    (``lens_borrow.lens_options``). Corner cameras default to a joint lens with a
    sibling corner that has stored tags, else to borrowing a sibling's lens; main
    always solves its own."""
    return _lens_options(event, camera, match or None)


def _solve_tags_joint(event: str, camera: str, partner: str, start_match,
                      version_id: Optional[str], fm, season: str, solve_corr: dict,
                      image_size, prev_cal):
    """solve-tags ``joint_with``: one lens fitted to this camera's correspondences and
    the partner's covering version's stored ones (``source``), a pose for each.
    Returns ((JointLensResult, partner version), None) or (None, error)."""
    from web.field import joint_lens, lens_borrow
    why = lens_borrow.borrow_rule_error(camera, partner)
    if why:
        return None, why
    versions = field_store.load_versions(event, partner)
    if version_id:
        ep = next((v for v in versions if v["version_id"] == version_id), None)
        if ep is None:
            return None, f"{partner} has no calibration version {version_id}"
    else:
        ep = select_epoch(versions, start_match)
        if ep is None:
            return None, f"{partner} has no calibration version for a joint lens"
    pcal, src = ep["calibration"], ep.get("source") or {}
    if pcal is None or pcal.mode != "pinhole" or pcal.K is None:
        return None, f"{partner}'s version {ep['version_id']} is not a pinhole lens"
    hold = {int(i) for i in src.get("holdout_ids") or []}
    pcorr = {k: v for k, v in _tag_corr(fm, src.get("auto_tags"),
                                        src.get("manual_tags")).items()
             if _tag_id_of(k) not in hold}
    if len(pcorr) < joint_lens.MIN_TAGS_PER_CAMERA:
        return None, (f"{partner}'s version {ep['version_id']} has no stored tags for a "
                      f"joint lens (has {len(pcorr)}) — borrow its lens instead")
    psize = tuple(int(v) for v in pcal.image_size)
    # start from the partner's lens (rescaled to this camera's crop height) and
    # both stored poses; joint_lens adds its own default starts
    init = {"f": float(pcal.K[1, 1]) * float(image_size[1]) / float(psize[1]),
            "k1": float(np.asarray(pcal.D, float).reshape(-1)[0]),
            "poses": ({partner: (pcal.rvec, pcal.tvec)}
                      if pcal.rvec is not None and pcal.tvec is not None else {})}
    if (prev_cal is not None and prev_cal.mode == "pinhole" and prev_cal.rvec is not None
            and tuple(int(v) for v in prev_cal.image_size) == tuple(image_size)):
        init["poses"][camera] = (prev_cal.rvec, prev_cal.tvec)
    try:
        res = joint_lens.solve_joint_lens(
            {camera: (solve_corr, tuple(image_size)), partner: (pcorr, psize)},
            season, init=init)
    except CalibrationError as e:
        return None, f"joint lens with {partner}: {e}"
    if not res.plausible:
        bad = "; ".join(f"{c}: {w}" for c, w in res.plausibility.items() if w)
        return None, f"joint lens with {partner}: implausible pose ({bad})"
    return (res, ep), None


def _solve_tags_implausible(camera: str, cal, solve_corr: dict, season: str,
                            joint, fm) -> list:
    """["<camera>: <reason>"] for each pose of a gate-off solve that fails the
    physical plausibility check (this camera; with a joint lens, the partner too)."""
    from web.field.calibration import check_solve_plausible
    out = []
    why = check_solve_plausible(cal, solve_corr, season, gate=False)
    if why:
        out.append(f"{camera}: {why}")
    if joint is not None:
        jres, pver = joint
        src = pver.get("source") or {}
        hold = {int(i) for i in src.get("holdout_ids") or []}
        pcorr = {k: v for k, v in _tag_corr(fm, src.get("auto_tags"),
                                            src.get("manual_tags")).items()
                 if _tag_id_of(k) not in hold}
        for c, pcal in jres.calibrations.items():
            if c != camera:
                why = check_solve_plausible(pcal, pcorr, season, gate=False)
                if why:
                    out.append(f"{c}: {why}")
    return out


def _solve_tags_overlay(frame, cl, cal, fm, used, camera) -> Optional[str]:
    """Base64 JPEG of ``cal``'s field wireframe + tag dots on ``camera``'s crop of the
    composite ``frame`` (used tags green, others orange), or None.
    Overlay is a best-effort visualization. A poorly-conditioned calibration can
    make projection blow up; never let drawing failures sink the solve result
    (the caller still needs rms_error + holdout_error_m to judge the calibration)."""
    try:
        if frame is None or cl is None:
            return None
        cx, cy, cw, ch = cl.crop
        main = frame[cy:cy + ch, cx:cx + cw].copy()
        for (mx, my, mw_, mh_) in cl.masks:
            main[my:my + mh_, mx:mx + mw_] = 0
        _draw_field_overlay(main, cal, fm)
        mh, mw = main.shape[:2]
        for tid in fm.tags:
            t3 = fm.tag_translation(tid)
            # only tags the camera can see: in front, inside the lens fold radius
            # (a wide lens folds far off-axis tags onto the image) and in frame
            uv = cal.field_to_image_visible(
                (float(t3[0]), float(t3[1]), float(t3[2])), image_size=(mw, mh))
            if uv is not None:
                u, v = uv
                color = (0, 255, 0) if tid in used else (0, 165, 255)
                cv2.circle(main, (int(u), int(v)), 5, color, -1)
                cv2.putText(main, str(tid), (int(u) + 4, int(v) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        okj, buf = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buf.tobytes()).decode() if okj else None
    except Exception as e:
        print(f"  calibration overlay render failed ({camera}): {e}")
        return None


@app.post("/api/calibration/solve-tags")
async def calibration_solve_tags(request: Request):
    """Body: {event?, camera?, season?, image_size:[w,h], timestamp?, match_key? |
    video_path? (the frame source, see _read_composite_frame; stored in the version
    source), auto_tags:{id:[[u,v]x4]}, manual_tags:[{id,u,v}], lens_from?, lens_version_id?,
    joint_with?, joint_version_id?}.
    Solves a single-view pinhole camera model from AprilTag correspondences
    (auto -> 4 corners, manual -> center), saves it, and returns RMS + overlay.
    ``lens_from`` (a sibling corner camera): fix that camera's covering lens
    (``lens_borrow.transfer_lens``) and solve only the pose ("model": "pose"); the
    version's source records lens_from / lens_version_id.
    ``joint_with`` (a sibling corner camera): fit ONE lens to this camera's tags and
    the sibling's covering version's stored tags, a pose each ("model": "joint",
    ``joint_lens.solve_joint_lens``); a save writes a new version for BOTH cameras
    (the sibling's keeps its start_match and inputs; sources carry lens_kind "joint",
    lens_partner, joint_id). Returns ``joint`` with both cameras' results.
    Every solve returns ``fold_ratio`` (calibration.fold_conditioning) and a
    ``warning`` when it is >= FOLD_RATIO_WARN.
    A pose that only fits physically implausibly (upside down / mirrored / field
    behind the camera) is not an error: the response carries ``implausible``
    (["camera: reason"]) and, unless the body sets ``allow_implausible``,
    ``needs_confirm`` with nothing saved (``saved`` false) — the page previews it and
    re-posts with ``allow_implausible`` once the user confirms. A saved override is
    recorded in the version source as ``implausible_override``."""
    body = await request.json()
    event = body.get("event", "test"); camera = body.get("camera", "main")
    season = body.get("season") or _event_layout(event)
    if not season:
        return JSONResponse(status_code=400, content={"error": _no_layout_error(event)})
    image_size = tuple(body.get("image_size", [1920, 648]))
    fm = FieldModel.load(season)
    auto = body.get("auto_tags", {}) or {}
    manual = body.get("manual_tags", []) or []
    corr = _tag_corr(fm, auto, manual)
    holdout_ids = set(int(i) for i in body.get("holdout_ids", []))
    held = {k: v for k, v in corr.items() if _tag_id_of(k) in holdout_ids}
    solve_corr = {k: v for k, v in corr.items() if _tag_id_of(k) not in holdout_ids}
    start_match = body.get("start_match")
    prev = select_epoch(field_store.load_versions(event, camera), start_match)
    existing = prev["calibration"] if prev else None
    # lens_from: borrow a sibling corner camera's lens and solve only the pose (too
    # few tags to pin down this camera's own lens). Pose only — freeing the focal
    # too lets it trade focal against distance again (2025hop corner_right).
    def _solve():
        """(cal, model, spread, joint, lender); CalibrationError on failure."""
        lender = None
        joint = None          # (JointLensResult, partner's input version)
        if body.get("joint_with"):
            joint, why = _solve_tags_joint(event, camera, str(body["joint_with"]),
                                           start_match, body.get("joint_version_id"), fm,
                                           season, solve_corr, image_size, existing)
            if joint is None:
                raise CalibrationError(why)
        elif body.get("lens_from"):
            lender, why = _solve_tags_lender(event, camera, str(body["lens_from"]),
                                             body.get("start_match"),
                                             body.get("lens_version_id"))
            if lender is None:
                raise CalibrationError(why)
        if joint is not None:
            cal = joint[0].calibrations[camera]
            model = "joint"
            spread = auto_calibrate.tag_spread_m(fm, {_tag_id_of(k) for k in solve_corr})
        elif lender is not None:
            from web.field import lens_borrow
            cal = lens_borrow.solve_pose_with_lens(
                solve_corr, image_size, season,
                lens_borrow.transfer_lens(lender.calibration, image_size))
            model = "pose"
            spread = auto_calibrate.tag_spread_m(fm, {_tag_id_of(k) for k in solve_corr})
        else:
            # Constrained lens first, freed only when the tags span the field: a free
            # lens fitted to one hub's tags (+ a couple of clicks) extrapolates wildly.
            cal, model, spread = auto_calibrate.solve_fresh_lens(
                solve_corr, image_size, season, fm)
        return cal, model, spread, joint, lender

    # Physically implausible poses (upside down / mirrored / field behind the camera)
    # are a confirmable warning, not a hard block: an offseason broadcast camera can
    # sit somewhere unusual. Strict solve first (it still prefers a plausible minimum);
    # only when that fails, re-solve with the gate off and — unless the user already
    # confirmed (allow_implausible) — return a PREVIEW (not saved) asking to confirm.
    implausible = []      # ["camera: reason"] the saved/previewed pose overrides
    try:
        cal, solve_model_used, solve_spread, joint, lender = _solve()
    except CalibrationError as strict_err:
        try:
            from web.field.calibration import plausibility_gate_off
            with plausibility_gate_off():
                cal, solve_model_used, solve_spread, joint, lender = _solve()
        except CalibrationError:
            return JSONResponse(status_code=400, content={"error": str(strict_err)})
        implausible = _solve_tags_implausible(camera, cal, solve_corr, season, joint, fm)
    needs_confirm = bool(implausible) and not body.get("allow_implausible")
    dry_run = bool(body.get("dry_run")) or needs_confirm
    label = body.get("label")
    if existing is not None:
        cal.masks = existing.masks
        cal.robot_track_top_crop = existing.robot_track_top_crop
    # Fold conditioning: a lens bent to absorb click error folds just past its
    # outermost tag (2025hop corner_right own lens: 0.86).
    from web.field import lens_borrow
    from web.field.calibration import fold_conditioning, fold_warning
    fold = fold_conditioning(cal, solve_corr)
    kind = "joint" if joint is not None else ("borrow" if lender is not None else "own")
    warning = None
    if fold is not None and fold.near_fold:
        suggestion = lens_borrow.lens_suggestion(
            _lens_options(event, camera, start_match), kind)
        warning = fold_warning(fold, suggestion, lens_fixed=kind != "own")
    joint_out = None
    if joint is not None:
        jres, pver = joint
        partner = next(c for c in jres.calibrations if c != camera)
        pcal = jres.calibrations[partner]
        joint_out = dict(jres.to_json(), partner=partner,
                         partner_input_version_id=pver["version_id"],
                         partner_start_match=pver["start_match"],
                         partner_version_id=None)
        psrc = pver.get("source") or {}
        pfold = fold_conditioning(pcal, {k: v for k, v in _tag_corr(
            fm, psrc.get("auto_tags"), psrc.get("manual_tags")).items()
            if _tag_id_of(k) not in {int(i) for i in psrc.get("holdout_ids") or []}})
        joint_out["partner_fold_ratio"] = None if pfold is None else pfold.to_json()["ratio"]
    # dry_run solves + renders the overlay without persisting — used by the
    # calibrate page to re-preview a saved epoch's stored correspondences.
    if not dry_run:
        lens_fields = lender.source_fields() if lender is not None else {}
        if implausible:
            lens_fields["implausible_override"] = implausible
        if joint is not None:
            # the partner first (its version id goes into this camera's source); it
            # keeps its own epoch, inputs, masks and top crop
            joint_id = f"joint-{time.strftime('%Y%m%d-%H%M%S')}-{camera}-{partner}"
            pcal.masks = pver["calibration"].masks
            pcal.robot_track_top_crop = pver["calibration"].robot_track_top_crop
            partner_vid = field_store.save_version(
                event, partner, pcal, start_match=pver["start_match"],
                label=f"joint lens with {camera}",
                source=_version_source(event, partner, {
                    **{k: v for k, v in psrc.items()
                       if k not in ("lens_from", "lens_version_id", "lens_kind",
                                    "lens_partner", "lens_partner_version_id",
                                    "joint_id", "joint", "method", "metrics")},
                    "lens_kind": "joint", "lens_partner": camera,
                    "lens_partner_input_version_id": pver["version_id"],
                    "joint_id": joint_id,
                    **({"implausible_override": implausible} if implausible else {}),
                    "joint": {k: joint_out[k] for k in ("f_px", "k1", "rms_px",
                                                        "rms_inlier_px", "outliers")}}))
            _auto_calib_mark_manual(event, partner, partner_vid)
            joint_out["partner_version_id"] = partner_vid
            lens_fields = {**lens_fields,
                           "lens_kind": "joint", "lens_partner": partner,
                           "lens_partner_version_id": partner_vid,
                           "lens_partner_input_version_id": pver["version_id"],
                           "joint_id": joint_id,
                           "joint": {k: joint_out[k] for k in (
                               "f_px", "k1", "rms_px", "rms_inlier_px", "outliers")}}
        new_vid = field_store.save_version(
            event, camera, cal, start_match=start_match, label=label,
            source=_version_source(event, camera, {
                "auto_tags": auto, "manual_tags": manual,
                "holdout_ids": sorted(holdout_ids),
                "timestamp": float(body.get("timestamp", 75)),
                "match_key": body.get("match_key"),
                # a video picked on /calibrate (else None): restoring the epoch
                # re-grabs the same frame from it
                **({"video_path": body["video_path"]} if body.get("video_path") else {}),
                **lens_fields}))
        _auto_calib_mark_manual(event, camera, new_vid)
    holdout_err = holdout_field_error(cal, held) if held else None

    used = {int(s) for s in auto.keys()} | {int(m["id"]) for m in manual}
    n_points = sum(len(c[0]) for c in corr.values())
    frame, _frame_err = await asyncio.to_thread(_read_composite_frame, body)
    overlay_b64 = _solve_tags_overlay(frame, _auto_calib_layout(event).get(camera), cal,
                                      fm, used, camera)
    if joint_out is not None:
        # the partner's overlay on ITS stored frame: both cameras must line up
        pframe, _ = await asyncio.to_thread(_read_composite_frame, {
            "event": event, "match_key": psrc.get("match_key"),
            "video_path": psrc.get("video_path"),
            "timestamp": psrc.get("timestamp", 75)})
        pused = ({int(s) for s in (psrc.get("auto_tags") or {})}
                 | {int(m["id"]) for m in psrc.get("manual_tags") or []})
        joint_out["partner_overlay"] = _solve_tags_overlay(
            pframe, _auto_calib_layout(event).get(partner), pcal, fm, pused, partner)
    return {"status": "ok", "rms_error": cal.rms_error, "n_tags": len(corr),
            "n_points": n_points, "overlay": overlay_b64,
            "holdout_error_m": holdout_err, "model": solve_model_used,
            "lens_from": (None if lender is None else
                          {"camera": lender.camera, "version_id": lender.version_id}),
            "joint": joint_out,
            "fold_ratio": None if fold is None else fold.to_json()["ratio"],
            "fold": None if fold is None else fold.to_json(),
            "warning": warning,
            "implausible": implausible or None,
            "needs_confirm": needs_confirm,
            "saved": not dry_run,
            "tag_spread_m": round(solve_spread, 2),
            "predicted_tags": _predicted_tags(cal, fm, image_size)}


@app.get("/api/calibration/landmarks")
async def calibration_landmarks():
    import json
    p = Path(__file__).resolve().parents[1] / "data/field/2026_landmarks.json"
    return json.loads(p.read_text())


# Calibrate-page map: tag ids drawn as a cluster that is spread apart for clicking.
_TAG_MARKER_GROUPS = {
    2026: [['2', '3', '4', '5', '8', '9', '10', '11'],          # red hub
           ['18', '19', '20', '21', '24', '25', '26', '27'],    # blue hub
           ['1', '12'], ['6', '7'], ['17', '28'], ['22', '23'],  # trenches
           ['13', '14'], ['15', '16'], ['29', '30'], ['31', '32']],  # wall structures
    2025: [['17', '18', '19', '20', '21', '22'],                # blue reef
           ['6', '7', '8', '9', '10', '11'],                    # red reef
           ['14', '15'], ['4', '5'],                            # barge
           ['12', '13'], ['1', '2']],                           # coral stations
}


@app.get("/api/calibration/tag-map")
async def calibration_tag_map(season: Optional[str] = None, event: Optional[str] = None):
    """Top-down field tag layout for the calibration UI: tag (x,y,z) + field dims.
    ``season`` (a tag-layout stem) wins; else the ``event``'s season (its key's year
    / override); neither -> the 2026 default. ``season_info`` describes the field;
    ``wireframe_legend`` the overlay's colours on it (hud_draw.wireframe_legend)."""
    info = _event_season(event)
    if season:
        info = field_season_mod.season_for_layout(season) or info
    else:
        season = info.tag_layout
    if not season:
        return JSONResponse(status_code=400, content={
            "error": field_season_mod.no_layout_reason(info),
            "season_info": info.public()})
    try:
        fm = FieldModel.load(season)
    except FileNotFoundError:
        return JSONResponse(status_code=404, content={"error": f"unknown season '{season}'"})
    tags = {str(tid): {"x": float(t["t"][0]), "y": float(t["t"][1]),
                       "z": float(t["t"][2])}
            for tid, t in fm.tags.items()}
    try:
        legend = hud_draw.wireframe_legend(fm)
    except Exception:
        legend = []
    f2d = field2d_mod.field2d_for_layout(season)
    if f2d:
        f2d["url"] = f"/api/field2d/{f2d['name']}.jpg"
        f2d.pop("image_path", None)
    return {"tags": tags, "field": {"length": fm.length_m, "width": fm.width_m},
            "season": season, "season_info": info.public(),
            "marker_groups": _TAG_MARKER_GROUPS.get(info.year, []),
            "wireframe_legend": legend, "field2d": f2d}


@app.get("/api/field2d/{name}.jpg")
async def field2d_image(name: str):
    """An AdvantageScope top-down field drawing (data/field/advantagescope)."""
    if name not in field2d_mod.field2d_names():
        return JSONResponse(status_code=404, content={"error": f"no field drawing '{name}'"})
    return FileResponse(str(field2d_mod.FIELD2D_DIR / f"{name}.jpg"),
                        media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})


@app.get("/api/event/field-season")
async def get_event_field_season(event: str):
    """The field season ``event`` is played on (web.field.season) + its override."""
    return {"event": event, "season": _event_season(event).public(),
            "override": field_season_mod.load_override(event)}


@app.post("/api/event/field-season")
async def set_event_field_season(request: Request):
    """Override an event's field. Body: {event, year?, variant?: welded|andymark}
    or {event, clear: true}. Affects calibrations solved from now on; existing
    calibrations keep the field_season they were solved against."""
    body = await request.json()
    event = body.get("event")
    if not event:
        return JSONResponse(status_code=400, content={"error": "event is required"})
    if body.get("clear"):
        field_season_mod.clear_override(event)
    else:
        try:
            field_season_mod.save_override(event, body.get("year"),
                                           body.get("variant") or "welded")
        except (field_season_mod.SeasonError, TypeError, ValueError) as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
    return {"event": event, "season": _event_season(event).public(),
            "override": field_season_mod.load_override(event)}


def _vision_read_bumpers(robot_crops_b64: list, match_teams: list,
                          blue_teams: list, red_teams: list,
                          expected_alliances: Optional[list] = None,
                          provider: str = "local",
                          full_roster: Optional[dict] = None,
                          clef_session=None,
                          clef_item_meta: Optional[list] = None) -> list:
    """Read bumper numbers using best available method.
    provider="local" uses Qwen VL on the local GPU. provider="deepseek" uses
    local OCR digits plus DeepSeek V4 text/chat roster normalization.
    provider="clef" asks a Cloudflare Workers AI decision model to choose among
    the full match roster (``full_roster`` = {"red": [...], "blue": [...]})
    plus none/other escapes; ``full_roster``, ``clef_session`` and
    ``clef_item_meta`` are only consumed by that branch. For clef, an item of
    ``robot_crops_b64`` may be a LIST of crops of one identity (newest first,
    clef_multiframe): one multi-image request, described by
    ``clef_item_meta[i]`` (see ClefSession.read_bumpers)."""
    print(f"  Team reader [{provider}]: sending {len(robot_crops_b64)} bumper crops")
    if provider in _CLOUD_READERS:
        # Cloud reader (clef / jev): returns here on every path. It must never
        # fall through to the in-process Qwen reader below, which would load
        # ~8GB onto the GPU mid-job (e.g. after the cloud quota runs out).
        try:
            _mf = {} if clef_item_meta is None else {"item_meta": clef_item_meta}
            if provider == "jev" and clef_session is None:
                clef_session = _jev_default_session()
            return _clef_read_bumpers(
                robot_crops_b64, match_teams, blue_teams, red_teams,
                expected_alliances=expected_alliances,
                full_roster=full_roster, session=clef_session, **_mf,
            )
        except Exception as e:
            print(f"  {provider} reader failed ({e!r}); reads skipped (no local fallback)")
            return [clef_reader.error_entry(f"{provider}: {e}") for _ in robot_crops_b64]
    if provider == "deepseek":
        return _deepseek_read_bumpers(
            robot_crops_b64, match_teams, blue_teams, red_teams,
            expected_alliances=expected_alliances,
        )
    if provider == "vllm":
        try:
            return _vllm_read_bumpers(
                robot_crops_b64, match_teams, blue_teams, red_teams,
                expected_alliances=expected_alliances,
            )
        except Exception as e:
            print(f"  vLLM provider failed ({e!r}); falling back to in-process Qwen")
    try:
        return _qwen_vl_read_bumpers(
            robot_crops_b64, match_teams, blue_teams, red_teams,
            expected_alliances=expected_alliances,
        )
    except Exception as e:
        print(f"  Qwen VL failed: {e}")
        return [{
            "team_number": None,
            "alliance": "unknown",
            "confidence": 0,
            "raw_read": None,
            "error": str(e),
        }] * len(robot_crops_b64)

    # Claude Vision fallback (disabled for now)
    # return _claude_vision_read_bumpers(robot_crops_b64, match_teams, blue_teams, red_teams)


def _clef_read_bumpers(robot_crops_b64: list, match_teams: list,
                       blue_teams: list, red_teams: list,
                       expected_alliances: Optional[list] = None,
                       full_roster: Optional[dict] = None,
                       session=None,
                       item_meta: Optional[list] = None) -> list:
    """team_reader="clef": one Workers AI decision-model request per crop
    (or per multi-frame crop list; ``item_meta`` describes those items).

    Offers the FULL match roster (``full_roster`` when given, else the passed
    alliance lists), each team labelled with its alliance, plus the none/other
    escapes; the expected bumper colour goes in the state text only. Returns
    the same per-crop dicts as _vllm_read_bumpers (team_number, alliance,
    confidence, raw_read, digit_prob, surface, error) plus ``clef_probs``.
    ``session`` is the job's ClefSession (quota latch + cost counters); None
    uses a process-wide default session.
    """
    red = [str(t) for t in ((full_roster or {}).get("red") or [])]
    blue = [str(t) for t in ((full_roster or {}).get("blue") or [])]
    if not red and not blue:
        red = [str(t) for t in red_teams or []]
        blue = [str(t) for t in blue_teams or []]
    extra = [str(t) for t in match_teams or [] if str(t) not in red and str(t) not in blue]
    session = session or clef_reader.default_session()
    _mf = {} if item_meta is None else {"item_meta": item_meta}
    return session.read_bumpers(robot_crops_b64, red, blue,
                                expected_alliances=expected_alliances,
                                extra_teams=extra, **_mf)


_jev_default: Optional["jev_reader.JevSession"] = None


def _jev_default_session():
    """Process-wide JevSession for a jev read outside a job (no per-job
    session passed in) — the jev counterpart of clef_reader.default_session."""
    global _jev_default
    if _jev_default is None:
        _jev_default = jev_reader.JevSession(
            os.environ.get("JEV_MODEL") or jev_reader.DEFAULT_MODEL)
    return _jev_default


def _clef_classify_crops(crops_b64: list, session=None) -> list:
    """Clef counterpart of _vllm_classify_crops (equipment adjudication):
    {"object": robot|equipment|person|unclear, "error": ...} per crop.
    Best-effort; never raises into the loop."""
    try:
        session = session or clef_reader.default_session()
        return session.classify_crops(crops_b64)
    except Exception as e:
        return [{"object": "unclear", "error": f"clef: {e}"} for _ in crops_b64]


def _claude_vision_read_bumpers(robot_crops_b64: list, match_teams: list,
                                 blue_teams: list, red_teams: list) -> list:
    """Use Claude Vision to read bumper numbers from robot crop images.

    Sends all crops in a single API call for efficiency.
    Returns list of {"team_number": str|None, "alliance": str, "confidence": float}
    in the same order as input crops.

    Falls back gracefully if API key is missing or call fails.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your-api-key-here":
        return [{"team_number": None, "alliance": "unknown", "confidence": 0}] * len(robot_crops_b64)

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        # Build the message with all robot crop images
        content = []
        for i, crop_b64 in enumerate(robot_crops_b64):
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": crop_b64,
                },
            })
            content.append({
                "type": "text",
                "text": f"Robot #{i + 1}",
            })

        teams_str = ", ".join(match_teams)
        blue_str = ", ".join(blue_teams)
        red_str = ", ".join(red_teams)

        content.append({
            "type": "text",
            "text": (
                f"These are cropped images of FRC (FIRST Robotics Competition) robots from an overhead camera. "
                f"Each robot has a bumper with a team number printed on it in white text. "
                f"The bumpers are at the bottom/perimeter of the robot and are either blue or red.\n\n"
                f"The ONLY possible teams are: {teams_str}\n"
                f"Blue alliance: {blue_str}\n"
                f"Red alliance: {red_str}\n\n"
                f"IMPORTANT RULES:\n"
                f"- Each team number can only appear ONCE across all robots (no duplicates)\n"
                f"- The bumper color tells you the alliance: blue bumpers = blue alliance team, red bumpers = red alliance team\n"
                f"- Even partial number reads help — match against the team list\n"
                f"- If the robot body is painted blue/red, ignore that — only the bumper color matters\n\n"
                f"For each robot image, identify:\n"
                f"1. The team number on the bumper (must be one of the teams listed above)\n"
                f"2. The bumper color (blue or red)\n\n"
                f"Respond with ONLY a JSON array, one entry per robot in order. Example:\n"
                f'[{{"team": "3128", "color": "blue"}}, {{"team": "4414", "color": "red"}}, ...]\n'
                f"If you cannot read a number, use null for team. No other text."
            ),
        })

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": content}],
        )

        # Parse response
        response_text = response.content[0].text.strip()
        # Extract JSON array from response (handle markdown code blocks)
        if "```" in response_text:
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()

        results_raw = json.loads(response_text)

        results = []
        for i, entry in enumerate(results_raw):
            team = entry.get("team")
            color = entry.get("color", "unknown")
            if team is not None:
                team = str(team)
            # Validate team is in match
            confidence = 0.0
            if team and team in match_teams:
                confidence = 0.95
            elif team:
                # Claude returned a number not in our list — try to match
                team = None
                confidence = 0.0
            results.append({
                "team_number": team,
                "alliance": color if color in ("blue", "red") else "unknown",
                "confidence": confidence,
            })

        # Pad if Claude returned fewer results than crops
        while len(results) < len(robot_crops_b64):
            results.append({"team_number": None, "alliance": "unknown", "confidence": 0})

        print(f"  Claude Vision: identified {sum(1 for r in results if r['team_number'])}/"
              f"{len(robot_crops_b64)} robots: {results}")
        return results

    except Exception as e:
        print(f"  Claude Vision error: {e}")
        return [{"team_number": None, "alliance": "unknown", "confidence": 0}] * len(robot_crops_b64)


# Bumper-number reading VLM (VLM_MODEL_NAME, default Qwen3-VL-8B) — lazy-loaded, cached
_qwen_vl_model = None
_qwen_vl_processor = None


def _unload_qwen_vl() -> bool:
    """Drop the cached in-process bumper reader and return its VRAM to the pool.

    The local reader holds ~8GB for the life of the server, which pushes
    SAM3's offload heuristic below its 16GB-free threshold. Phase
    exclusivity calls this before tracking; the next read pass re-loads
    lazily via _get_qwen_vl(). Returns True when a model was unloaded.
    """
    global _qwen_vl_model, _qwen_vl_processor
    if _qwen_vl_model is None and _qwen_vl_processor is None:
        return False
    _qwen_vl_model = None
    _qwen_vl_processor = None
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def _get_qwen_vl():
    """Lazy-load the bumper-reading VLM (VLM_MODEL_NAME) on first use; cached after.

    Uses AutoModelForImageTextToText so the model is swappable via VLM_MODEL_NAME
    (Qwen3-VL today; InternVL3 / Nemotron later) with no code change here.

    This in-process fallback reader always uses the VLM_MODEL_NAME default
    regardless of the per-job vlm_model knob: that knob selects which model the
    vLLM SERVER serves, and this transformers path is the fallback for when the
    server is unreachable.
    """
    global _qwen_vl_model, _qwen_vl_processor
    if _qwen_vl_model is None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"Loading VLM for bumper reading: {VLM_MODEL_NAME} ...")
        _qwen_vl_model = AutoModelForImageTextToText.from_pretrained(
            VLM_MODEL_NAME,
            dtype=torch.float16,
            device_map="auto",
        )
        # min/max_pixels are Qwen-family processor kwargs; fall back if unsupported.
        try:
            _qwen_vl_processor = AutoProcessor.from_pretrained(
                VLM_MODEL_NAME,
                min_pixels=256 * 28 * 28,
                max_pixels=1280 * 28 * 28,
            )
        except TypeError:
            _qwen_vl_processor = AutoProcessor.from_pretrained(VLM_MODEL_NAME)
        # Batched generation on a decoder-only model requires LEFT padding —
        # right-padded rows would generate from pad tokens.
        try:
            _qwen_vl_processor.tokenizer.padding_side = "left"
        except AttributeError:
            pass
        print(f"VLM loaded: {VLM_MODEL_NAME} ({torch.cuda.memory_allocated() / 1e9:.1f} GB VRAM)")
    return _qwen_vl_model, _qwen_vl_processor


def _levenshtein(a: str, b: str) -> int:
    """Edit distance between two short strings (for fuzzy team-number matching)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _closest_team(read: str, teams: list):
    """Closest candidate team to the read digits. Returns (team, distance)."""
    best, best_d = None, 99
    for t in teams:
        d = _levenshtein(read, t)
        if d < best_d:
            best, best_d = t, d
    return best, best_d


def _match_bumper_read_to_roster(
    read: str,
    model_color: str,
    expected_alliance: str,
    match_teams: list,
    blue_teams: list,
    red_teams: list,
):
    """Validate a VLM bumper read against the current match roster.

    Exact roster reads are definitive and imply alliance from TBA for this
    match. Partial/fuzzy reads are constrained by the observed bumper alliance
    when available, otherwise by the model-reported bumper color.
    """
    digits = "".join(ch for ch in str(read or "") if ch.isdigit())
    if not digits:
        return None, "unknown", 0.0

    roster_alliance = {}
    roster_alliance.update({str(t): "blue" for t in blue_teams})
    roster_alliance.update({str(t): "red" for t in red_teams})
    all_teams = [str(t) for t in match_teams]

    # A clear full team read wins over color. Teams change alliance match to
    # match, so the current TBA roster is the source of truth for alliance.
    if digits in all_teams:
        return digits, roster_alliance.get(digits, "unknown"), 0.95

    alliance_hint = expected_alliance if expected_alliance in ("blue", "red") else model_color
    if alliance_hint == "red":
        candidates = [str(t) for t in red_teams]
    elif alliance_hint == "blue":
        candidates = [str(t) for t in blue_teams]
    else:
        candidates = all_teams

    substring_matches = [t for t in candidates if digits in t]
    if len(substring_matches) == 1:
        team = substring_matches[0]
        return team, roster_alliance.get(team, alliance_hint), 0.6

    cand, dist = _closest_team(digits, candidates)
    if cand and dist <= 1 and len(digits) >= 2:
        return cand, roster_alliance.get(cand, alliance_hint), 0.6
    return None, alliance_hint if alliance_hint in ("blue", "red") else "unknown", 0.0


def _thumbnail_bytes(crop_b64, max_h=128):
    """Decode a raw-base64 JPEG bumper crop and return a small JPEG thumbnail (bytes),
    bounded to max_h pixels tall. Returns None on bad/empty input."""
    if not crop_b64:
        return None
    try:
        raw = base64.b64decode(crop_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.height > max_h:
            w = max(1, int(img.width * max_h / img.height))
            img = img.resize((w, max_h))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=80)
        return out.getvalue()
    except Exception:
        return None


def _ocr_digits_from_crop_b64(crop_b64: str) -> str:
    try:
        raw = base64.b64decode(crop_b64)
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return ""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = max(2, int(np.ceil(96 / max(1, gray.shape[0]))))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        config = "--psm 7 -c tessedit_char_whitelist=0123456789"
        text = pytesseract.image_to_string(thresh, config=config)
        return "".join(ch for ch in text if ch.isdigit())
    except Exception as e:
        print(f"  DeepSeek OCR pre-read failed: {e}")
        return ""


def _deepseek_chat_json(prompt: str) -> dict:
    api_key = os.environ.get("DEEPSEEK_API", "")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API is not set")
    payload = {
        "model": os.environ.get("DEEPSEEK_TEAM_READER_MODEL", "deepseek-v4-flash"),
        "messages": [
            {
                "role": "system",
                "content": "Return only compact JSON. Do not include markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 80,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    start, end = content.find("{"), content.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(content[start:end])
    return json.loads(content)


def _deepseek_read_bumpers(robot_crops_b64: list, match_teams: list,
                           blue_teams: list, red_teams: list,
                           expected_alliances: Optional[list] = None) -> list:
    """Cloud team-number reader using DeepSeek V4 text API.

    DeepSeek V4 official API docs do not document image input, so this provider
    does local OCR on the bumper crop and asks DeepSeek to normalize the digits
    against the current match roster and bumper-alliance hint.
    """
    expected_alliances = expected_alliances or ["unknown"] * len(robot_crops_b64)
    results = []
    for i, crop_b64 in enumerate(robot_crops_b64):
        read = _ocr_digits_from_crop_b64(crop_b64)
        expected = (
            expected_alliances[i]
            if i < len(expected_alliances) and expected_alliances[i] in ("blue", "red")
            else "unknown"
        )
        prompt = (
            "An OCR pass read digits from one FRC robot bumper crop.\n"
            f"OCR digits: {read or 'none'}\n"
            f"Observed bumper alliance: {expected}\n"
            f"All match teams: {', '.join(match_teams)}\n"
            f"Blue alliance teams: {', '.join(blue_teams)}\n"
            f"Red alliance teams: {', '.join(red_teams)}\n\n"
            "If the OCR digits exactly or partially identify one current-match team, return it. "
            "Use observed bumper alliance to disambiguate partial reads, but an exact current-match "
            "team number is authoritative. If no team is supported, return null.\n"
            'JSON schema: {"team": string|null, "confidence": number, "reason": string}'
        )
        try:
            parsed = _deepseek_chat_json(prompt)
            raw_team = parsed.get("team")
            raw_team = str(raw_team) if raw_team is not None else ""
            matched, alliance, base_conf = _match_bumper_read_to_roster(
                raw_team or read,
                model_color="unknown",
                expected_alliance=expected,
                match_teams=match_teams,
                blue_teams=blue_teams,
                red_teams=red_teams,
            )
            model_conf = float(parsed.get("confidence", base_conf) or 0.0)
            confidence = max(base_conf, min(0.95, model_conf))
            results.append({
                "team_number": matched,
                "alliance": alliance,
                "confidence": confidence if matched else 0.0,
                "raw_read": read,
            })
        except Exception as e:
            print(f"  DeepSeek team reader failed: {e}")
            results.append({
                "team_number": None,
                "alliance": expected,
                "confidence": 0.0,
                "raw_read": read,
            })
    identified = sum(1 for r in results if r["team_number"])
    print(f"  DeepSeek team reader: identified {identified}/{len(robot_crops_b64)} robots")
    return results


def _qwen_vl_read_bumpers(robot_crops_b64: list, match_teams: list,
                           blue_teams: list, red_teams: list,
                           expected_alliances: Optional[list] = None) -> list:
    """Use the local VLM (VLM_MODEL_NAME, default Qwen3-VL) to read bumper numbers from robot crops.

    All due crops go through ONE padded generate call (VLM_BATCH_READS) —
    prompts differ only in the alliance hint, so they batch cleanly; a batch
    failure falls back to per-crop calls. With VLM_LOGPROB_CONFIDENCE, the
    model's per-digit token probability is folded into the roster-match
    confidence (blend_read_confidence) so a wavering read loses vote weight.

    Returns list of {"team_number": str|None, "alliance": str,
    "confidence": float, "raw_read": str|None, "digit_prob": float|None}.
    """
    import torch
    try:
        model, processor = _get_qwen_vl()
        from qwen_vl_utils import process_vision_info
    except Exception as e:
        print(f"  Qwen VL load error: {e}")
        return [{"team_number": None, "alliance": "unknown", "confidence": 0}] * len(robot_crops_b64)

    teams_str = ", ".join(match_teams)
    expected_alliances = expected_alliances or ["unknown"] * len(robot_crops_b64)

    def _error_entry(e):
        return {"team_number": None, "alliance": "unknown", "confidence": 0,
                "raw_read": None, "error": str(e), "surface": "unknown"}

    # ---- Phase 1: one (messages, context) item per decodable crop ----
    results: list = [None] * len(robot_crops_b64)
    items = []  # (idx, messages, expected_alliance, candidate_str, img_size)
    for idx, crop_b64 in enumerate(robot_crops_b64):
        try:
            img_bytes = base64.b64decode(crop_b64)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # Aggressively upscale small crops so Qwen can read the numbers
            min_dim = 512
            if img.width < min_dim or img.height < min_dim:
                scale = max(min_dim / img.width, min_dim / img.height)
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

            expected_alliance = (
                expected_alliances[idx]
                if idx < len(expected_alliances) and expected_alliances[idx] in ("blue", "red")
                else "unknown"
            )
            candidate_teams = (
                red_teams if expected_alliance == "red"
                else blue_teams if expected_alliance == "blue"
                else match_teams
            )
            candidate_str = ", ".join(candidate_teams)
            hint = (
                f"Computer vision sees {expected_alliance.upper()} bumper pixels, so partial or uncertain reads "
                f"should be matched only against these {expected_alliance} alliance teams: {candidate_str}.\n"
                if expected_alliance in ("blue", "red")
                else f"Possible current-match teams are: {teams_str}.\n"
            )
            prompt = (
                "This image shows ONE FRC robot from a side or elevated camera angle. "
                "Around the base of the robot is a bumper: a solid RED or BLUE band with a "
                "WHITE team number printed on it. FRC team numbers are 1 to 5 digits "
                "(for example 294, 2485, 4322).\n\n"
                f"{hint}"
                "Carefully read the WHITE digits on the bumper, left to right. Report the "
                "exact number you SEE. Do not use robot paint or mechanisms for alliance color; "
                "only the bumper band matters. If the digits are clear, report them even if the "
                "color looks surprising.\n\n"
                'Reply with ONLY compact JSON and nothing else: '
                '{"team": "<the digits, or null if you cannot read them>", '
                '"color": "red" or "blue", '
                '"surface": "bumper" if the digits are on a robot\'s bumper band, '
                'or "printed" if they are printed on a crate, bin, sign, or other '
                'field structure}.'
            )
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ]}
            ]
            items.append((idx, messages, expected_alliance, candidate_str, img.size))
        except Exception as e:
            print(f"  Qwen VL error on crop: {e}")
            results[idx] = _error_entry(e)

    # ---- Phase 2: one batched generate (per-crop fallback on failure) ----
    def _generate(batch):
        """batch: list of phase-1 items -> list of (output_text, digit_prob)."""
        msgs = [m for (_i, m, _a, _c, _s) in batch]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]
        image_inputs, video_inputs = process_vision_info(msgs)
        inputs = processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=64,
                return_dict_in_generate=True,
                output_scores=VLM_LOGPROB_CONFIDENCE,
            )
        # Left padding makes the prompt length uniform across rows.
        in_len = inputs.input_ids.shape[1]
        trimmed = gen.sequences[:, in_len:]
        outs = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        digit_probs = [None] * len(batch)
        if VLM_LOGPROB_CONFIDENCE and gen.scores:
            tok = processor.tokenizer
            stop_ids = {tid for tid in (tok.eos_token_id, tok.pad_token_id)
                        if tid is not None}
            for b in range(len(batch)):
                probs, tok_texts = [], []
                for t, step_logits in enumerate(gen.scores):
                    if t >= trimmed.shape[1]:
                        break
                    tid = int(trimmed[b, t])
                    if tid in stop_ids:
                        break
                    probs.append(
                        torch.softmax(step_logits[b].float(), dim=-1)[tid].item())
                    tok_texts.append(tok.decode([tid]))
                digit_probs[b] = digit_token_conf(probs, tok_texts)
        return [(o.strip(), dp) for o, dp in zip(outs, digit_probs)]

    decoded: list = [None] * len(items)
    if items:
        batched = VLM_BATCH_READS and len(items) > 1
        if batched:
            try:
                decoded = _generate(items)
            except Exception as e:
                print(f"  Qwen VL batched generate failed ({e!r}); falling back to per-crop")
        if any(d is None for d in decoded):
            for k, item in enumerate(items):
                if decoded[k] is not None:
                    continue
                try:
                    decoded[k] = _generate([item])[0]
                except Exception as e:
                    print(f"  Qwen VL error on crop: {e}")
                    results[item[0]] = _error_entry(e)

    # ---- Phase 3: parse + roster-match each output ----
    for item, out in zip(items, decoded):
        idx, _messages, expected_alliance, candidate_str, img_size = item
        if out is None:
            if results[idx] is None:
                results[idx] = _error_entry("no VLM output")
            continue
        output_text, digit_prob = out
        print(f"    Qwen input image: {img_size}, raw output: {output_text}")

        team = None
        color = "unknown"
        surface = "unknown"
        try:
            clean = output_text
            if "```" in clean:
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
                clean = clean.strip()
            start = clean.find("{")
            end = clean.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(clean[start:end])
                team = parsed.get("team")
                color = parsed.get("color", "unknown")
                surface = normalize_surface(parsed.get("surface"))
                if team is not None:
                    team = str(team)
        except (json.JSONDecodeError, Exception):
            pass

        print(f"    Qwen parsed: team={team}, color={color}, "
              f"expected={expected_alliance}, candidates={candidate_str}, "
              f"digit_prob={None if digit_prob is None else round(digit_prob, 3)}")

        read = "".join(ch for ch in team if ch.isdigit()) if team else ""
        model_color = color if color in ("blue", "red") else "unknown"
        matched, alliance, confidence = _match_bumper_read_to_roster(
            read, model_color, expected_alliance,
            match_teams, blue_teams, red_teams,
        )
        confidence = blend_read_confidence(confidence, digit_prob)
        if read and not matched:
            print(f"    Qwen read '{read}' — no roster match for alliance hint {expected_alliance}/{model_color}")

        results[idx] = {
            "team_number": matched,
            "alliance": alliance,
            "confidence": confidence,
            "raw_read": read,
            "digit_prob": digit_prob,
            "surface": surface,
        }

    results = [r if r is not None else _error_entry("skipped") for r in results]
    identified = sum(1 for r in results if r["team_number"])
    print(f"  Qwen VL: identified {identified}/{len(robot_crops_b64)} robots: "
          f"{[r['team_number'] for r in results]}")
    return results


_BUMPER_READ_SCHEMA = {
    "type": "object",
    "properties": {
        "team": {"type": ["string", "null"]},
        "color": {"type": "string", "enum": ["red", "blue"]},
        "surface": {"type": "string", "enum": ["bumper", "printed", "unclear"]},
    },
    "required": ["team", "color"],
}

# Escape variant (vlm_models read_prompt="escape", e.g. Qwen3.5-4B): the crop
# may not be a robot at all, and the model says so BEFORE any digits. Property
# order matters: under guided decoding "subject" is emitted first, so the model
# decides "is there a readable bumper" before it can copy a roster number.
# Benched 2026-11-05 (scripts/bench_bumper_readers.py --prompt escape): Qwen3.5-4B
# 87% -> 2% false positives on junk crops. Qwen3-VL models go over-conservative
# on it, hence per-model selection.
_BUMPER_READ_ESCAPE_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string",
                    "enum": ["bumper", "no_digits", "printed", "not_robot"]},
        "team": {"type": ["string", "null"]},
        "color": {"type": "string", "enum": ["red", "blue", "none"]},
    },
    "required": ["subject", "team", "color"],
}


def _escape_read_hint_line(expected_alliance: str, red_teams: list,
                           blue_teams: list, match_teams: list) -> str:
    """Roster line for the escape prompt: no "computer vision sees ... pixels"
    and no "should be matched only against" (both invite guessing)."""
    if expected_alliance in ("blue", "red"):
        cand = ", ".join(red_teams if expected_alliance == "red" else blue_teams)
        return f"Teams on the {expected_alliance} alliance in this match: {cand}."
    return f"Teams in this match: {', '.join(match_teams)}."


def _escape_read_prompt(hint_line: str) -> str:
    """Escape bumper-read prompt (reply shape: _BUMPER_READ_ESCAPE_SCHEMA)."""
    return (
        "This image is an automatic crop from a robot detector running on FRC match video. "
        "It usually shows one FRC robot, but the detector makes mistakes: the crop may instead "
        "show game pieces (balls), a pile of balls, field structures, signs, people, or only "
        "part of a robot.\n\n"
        "An FRC robot bumper is a solid RED or BLUE fabric band around the base of a robot "
        "with a WHITE team number (1 to 5 digits, e.g. 294, 2485, 4322) printed on it.\n\n"
        'First decide what the image shows ("subject"):\n'
        '- "bumper": a robot bumper with white digits you can actually see\n'
        '- "no_digits": a robot, but its bumper digits are not visible or not readable '
        "(blurred, cut off, turned away, too small)\n"
        '- "printed": digits printed on a crate, bin, sign or field structure, not on a robot '
        "bumper\n"
        '- "not_robot": no robot at all (balls, field elements, people, empty floor)\n\n'
        'Only if subject is "bumper", read the WHITE digits left to right and report exactly '
        "what you see. Use only the bumper band for color, not robot paint.\n"
        f"{hint_line}\n"
        "The team list is only for matching partially visible digits. Never answer with a team "
        "from the list unless you can see its digits on a bumper in this image. If subject is "
        'not "bumper", team must be null and color "none" is allowed.\n\n'
        'Reply with ONLY compact JSON: {"subject": "...", "team": "<digits>" or null, '
        '"color": "red" | "blue" | "none"}'
    )


def _parse_escape_read(output_text: str) -> tuple:
    """(team, color, surface, subject) from an escape-schema reply.

    Unless subject is "bumper" the team is forced to None (no roster matching
    on junk, so no vote). surface: "bumper" / "printed" from the subject, else
    "unknown" (via normalize_surface). subject is None if unparseable."""
    team = None
    color = "unknown"
    subject = None
    try:
        clean = (output_text or "").strip()
        if "```" in clean:
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
            clean = clean.strip()
        start = clean.find("{")
        end = clean.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(clean[start:end])
            team = parsed.get("team")
            color = parsed.get("color", "unknown")
            if team is not None:
                team = str(team)
            s = parsed.get("subject")
            subject = str(s).strip().lower() if s is not None else None
    except (json.JSONDecodeError, Exception):
        pass
    if subject != "bumper":
        team = None
    surface = normalize_surface(subject)
    return team, color, surface, subject


_OBJECT_CLASS_SCHEMA = {
    "type": "object",
    "properties": {
        "object": {"type": "string",
                   "enum": ["robot", "equipment", "person", "unclear"]},
    },
    "required": ["object"],
}


def _vlm_chat_payload(data_uri: str, prompt: str, *, max_tokens: int,
                      logprobs: bool = False, schema_name: str | None = None,
                      schema: dict | None = None, guided: bool | None = None) -> dict:
    """One vLLM chat/completions payload: image + text, optional logprobs and
    structured output. `guided=None` defers to the VLM_GUIDED_JSON kill-switch."""
    if guided is None:
        guided = VLM_GUIDED_JSON
    payload = {
        # The active served model (set per-job by _apply_vlm_model from the
        # vlm_model knob); defaults to VLM_MODEL_NAME for byte-identical behavior.
        "model": _active_vlm_payload_model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if logprobs:
        payload["logprobs"] = True
    if guided and schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name or "reply", "schema": schema},
        }
    # Per-model extra payload keys (set by _apply_vlm_model), e.g. GLM's
    # chat_template_kwargs to disable thinking so 64-token reads aren't empty.
    # Empty for the default model, so the payload is byte-identical to today.
    if _active_vlm_extra_body:
        payload.update(_active_vlm_extra_body)
    return payload


def _post_vlm_chat(payload: dict) -> dict:
    """POST one chat payload to the vLLM server, returning the parsed body.

    If the server 400s a structured-output payload (older build without
    json_schema support), retry ONCE without response_format — a degraded
    read beats a dead one."""
    def _post(p: dict) -> dict:
        req = urllib.request.Request(
            f"{VLM_SERVER_URL}/chat/completions",
            data=json.dumps(p).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    try:
        return _post(payload)
    except urllib.error.HTTPError as e:
        if e.code == 400 and "response_format" in payload:
            retry = {k: v for k, v in payload.items() if k != "response_format"}
            print("  vLLM rejected response_format (400); retrying unguided")
            return _post(retry)
        raise


def _vllm_read_bumpers(robot_crops_b64: list, match_teams: list,
                       blue_teams: list, red_teams: list,
                       expected_alliances: Optional[list] = None) -> list:
    """Read bumper numbers via a vLLM OpenAI-compatible server (VLM_SERVER_URL).

    Same model and prompt as _qwen_vl_read_bumpers, but crops go out as
    concurrent HTTP requests and the server's continuous batching replaces the
    hand-rolled padded-generate batch. Per-token logprobs come back in the
    response, so digit_token_conf/blend_read_confidence apply unchanged.
    """
    teams_str = ", ".join(match_teams)
    expected_alliances = expected_alliances or ["unknown"] * len(robot_crops_b64)

    # Pre-flight reachability probe. The per-crop reads below catch their own
    # exceptions and return error entries, so a dead server would otherwise
    # yield a full batch of "connection refused" reads and the caller's
    # fallback (try/except around this function) would never fire. Raising here
    # on an unreachable server lets _vision_read_bumpers degrade to the
    # in-process Qwen reader — slower, but a live match instead of a dead one.
    try:
        probe = urllib.request.Request(f"{VLM_SERVER_URL}/models", method="GET")
        with urllib.request.urlopen(probe, timeout=3):
            pass
    except Exception as e:
        raise RuntimeError(
            f"vLLM server unreachable at {VLM_SERVER_URL}: {e}"
        ) from e

    def _error_entry(e):
        return {"team_number": None, "alliance": "unknown", "confidence": 0,
                "raw_read": None, "error": str(e), "surface": "unknown"}

    def _read_one(idx: int, crop_b64: str) -> dict:
        img_bytes = base64.b64decode(crop_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        # Same upscale as the in-process path so the model sees identical pixels.
        min_dim = 512
        if img.width < min_dim or img.height < min_dim:
            scale = max(min_dim / img.width, min_dim / img.height)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        expected_alliance = (
            expected_alliances[idx]
            if idx < len(expected_alliances) and expected_alliances[idx] in ("blue", "red")
            else "unknown"
        )
        candidate_teams = (
            red_teams if expected_alliance == "red"
            else blue_teams if expected_alliance == "blue"
            else match_teams
        )
        escape = _active_vlm_read_prompt == "escape"
        candidate_str = ", ".join(candidate_teams)
        hint = (
            f"Computer vision sees {expected_alliance.upper()} bumper pixels, so partial or uncertain reads "
            f"should be matched only against these {expected_alliance} alliance teams: {candidate_str}.\n"
            if expected_alliance in ("blue", "red")
            else f"Possible current-match teams are: {teams_str}.\n"
        )
        prompt = (
            "This image shows ONE FRC robot from a side or elevated camera angle. "
            "Around the base of the robot is a bumper: a solid RED or BLUE band with a "
            "WHITE team number printed on it. FRC team numbers are 1 to 5 digits "
            "(for example 294, 2485, 4322).\n\n"
            f"{hint}"
            "Carefully read the WHITE digits on the bumper, left to right. Report the "
            "exact number you SEE. Do not use robot paint or mechanisms for alliance color; "
            "only the bumper band matters. If the digits are clear, report them even if the "
            "color looks surprising.\n\n"
            'Reply with ONLY compact JSON and nothing else: '
            '{"team": "<the digits, or null if you cannot read them>", '
            '"color": "red" or "blue", '
            '"surface": "bumper" if the digits are on a robot\'s bumper band, '
            'or "printed" if they are printed on a crate, bin, sign, or other '
            'field structure}.'
        )
        schema_name, schema = "bumper_read", _BUMPER_READ_SCHEMA
        if escape:
            # Escape variant (per-model, vlm_models read_prompt="escape"):
            # explicit not-a-bumper subject decided before the digits.
            prompt = _escape_read_prompt(_escape_read_hint_line(
                expected_alliance, red_teams, blue_teams, match_teams))
            schema_name, schema = "bumper_read_escape", _BUMPER_READ_ESCAPE_SCHEMA
        payload = _vlm_chat_payload(
            data_uri, prompt, max_tokens=64,
            logprobs=VLM_LOGPROB_CONFIDENCE,
            schema_name=schema_name, schema=schema,
        )
        body = _post_vlm_chat(payload)
        choice = body["choices"][0]
        output_text = (choice["message"]["content"] or "").strip()

        digit_prob = None
        lp_content = ((choice.get("logprobs") or {}).get("content")) or []
        if VLM_LOGPROB_CONFIDENCE and lp_content:
            probs = [math.exp(t["logprob"]) for t in lp_content]
            tok_texts = [t.get("token", "") for t in lp_content]
            digit_prob = digit_token_conf(probs, tok_texts)

        team = None
        color = "unknown"
        surface = "unknown"
        subject = None
        if escape:
            team, color, surface, subject = _parse_escape_read(output_text)
        else:
            try:
                clean = output_text
                if "```" in clean:
                    clean = clean.split("```")[1]
                    if clean.startswith("json"):
                        clean = clean[4:]
                    clean = clean.strip()
                start = clean.find("{")
                end = clean.rfind("}") + 1
                if start >= 0 and end > start:
                    parsed = json.loads(clean[start:end])
                    team = parsed.get("team")
                    color = parsed.get("color", "unknown")
                    surface = normalize_surface(parsed.get("surface"))
                    if team is not None:
                        team = str(team)
            except (json.JSONDecodeError, Exception):
                pass

        read = "".join(ch for ch in team if ch.isdigit()) if team else ""
        model_color = color if color in ("blue", "red") else "unknown"
        matched, alliance, confidence = _match_bumper_read_to_roster(
            read, model_color, expected_alliance,
            match_teams, blue_teams, red_teams,
        )
        confidence = blend_read_confidence(confidence, digit_prob)
        print(f"    vLLM read: raw={output_text!r} -> team={matched}, "
              f"digit_prob={None if digit_prob is None else round(digit_prob, 3)}")
        result = {
            "team_number": matched,
            "alliance": alliance,
            "confidence": confidence,
            "raw_read": read,
            "digit_prob": digit_prob,
            "surface": surface,
        }
        if escape:
            # What the model said the crop shows (bumper / no_digits / printed /
            # not_robot, None if unparseable) — recorded on the vlm_read row.
            result["subject"] = subject
        return result

    results: list = [None] * len(robot_crops_b64)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(len(robot_crops_b64), VLM_TOP_K)) as pool:
        futures = {pool.submit(_read_one, i, c): i
                   for i, c in enumerate(robot_crops_b64)}
        for fut, i in futures.items():
            try:
                results[i] = fut.result()
            except Exception as e:
                print(f"  vLLM read error on crop {i}: {e}")
                results[i] = _error_entry(e)

    identified = sum(1 for r in results if r["team_number"])
    print(f"  vLLM: identified {identified}/{len(robot_crops_b64)} robots: "
          f"{[r['team_number'] for r in results]}")
    return results


_CLASSIFY_PROMPT = (
    "This image shows ONE object cut out of video of an FRC (FIRST Robotics "
    "Competition) match. Decide what the object is:\n"
    '- "robot": a competition robot — a driving machine with wheels/mechanisms '
    "and a solid RED or BLUE bumper band around its base\n"
    '- "equipment": static field equipment — a crate, bin, tote, feeder rig, '
    "machine, or other structure that does not drive\n"
    '- "person": a human (referees wear striped or orange vests)\n'
    '- "unclear": you cannot tell\n\n'
    'Reply with ONLY compact JSON and nothing else: '
    '{"object": "robot" or "equipment" or "person" or "unclear"}.'
)


def _vllm_classify_crops(crops_b64: list) -> list:
    """Ask the vLLM server whether each crop is a robot/equipment/person.

    Same transport as _vllm_read_bumpers (probe, then one request per crop).
    Best-effort: any failure yields {"object": "unclear", "error": ...} —
    adjudication is an observe-only signal and must never raise into the loop.
    """
    try:
        probe = urllib.request.Request(f"{VLM_SERVER_URL}/models", method="GET")
        with urllib.request.urlopen(probe, timeout=3):
            pass
    except Exception as e:
        return [{"object": "unclear", "error": f"vLLM unreachable: {e}"} for _ in crops_b64]

    def _classify_one(crop_b64: str) -> dict:
        try:
            img_bytes = base64.b64decode(crop_b64)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            min_dim = 512
            if img.width < min_dim or img.height < min_dim:
                scale = max(min_dim / img.width, min_dim / img.height)
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            payload = _vlm_chat_payload(
                data_uri, _CLASSIFY_PROMPT, max_tokens=32,
                schema_name="object_class", schema=_OBJECT_CLASS_SCHEMA,
            )
            body = _post_vlm_chat(payload)
            output_text = (body["choices"][0]["message"]["content"] or "").strip()
            return {"object": parse_object_class(output_text), "error": None}
        except Exception as e:
            return {"object": "unclear", "error": str(e)}

    return [_classify_one(c) for c in crops_b64]


_easyocr_reader = None

def _get_ocr_reader():
    """Lazy-init EasyOCR reader (uses GPU if available, cached after first call)."""
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        import torch
        gpu = torch.cuda.is_available()
        _easyocr_reader = easyocr.Reader(['en'], gpu=gpu, verbose=False)
    return _easyocr_reader


def _ocr_bumper_number(frame: np.ndarray, box, match_teams: list) -> dict:
    """OCR the bumper number from a robot bounding box using EasyOCR.
    Tries multiple crop regions and preprocessing strategies.
    Returns {ocr_raw, matched_team, confidence}."""
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {"ocr_raw": "", "matched_team": None, "confidence": 0}

    bh = y2 - y1
    bw = x2 - x1
    reader = _get_ocr_reader()

    # Try multiple crop regions — bumper numbers can be at different heights
    # depending on camera angle (overhead vs side)
    crop_regions = [
        (0.50, 1.0),   # bottom half (typical overhead)
        (0.35, 0.85),  # middle-to-lower (angled view)
        (0.0, 1.0),    # full robot bbox (fallback)
    ]

    all_readings = []
    for top_frac, bot_frac in crop_regions:
        cy1 = y1 + int(bh * top_frac)
        cy2 = y1 + int(bh * bot_frac)
        crop = frame[cy1:cy2, x1:x2]
        if crop.size == 0:
            continue

        # Upscale small crops — EasyOCR works best at ~64px+ height
        crop_h = crop.shape[0]
        if crop_h < 64:
            scale = max(2, 64 // crop_h)
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Run EasyOCR — allow digits only
        try:
            results = reader.readtext(
                crop,
                allowlist='0123456789',
                paragraph=False,
                min_size=5,
                text_threshold=0.3,
                low_text=0.3,
            )
            for (bbox, text, conf) in results:
                text = text.strip()
                if text:
                    all_readings.append((text, float(conf)))
        except Exception:
            pass

    # Deduplicate and pick the best reading
    raw = ""
    best_conf = 0
    for text, conf in all_readings:
        if conf > best_conf:
            raw = text
            best_conf = conf

    # Try to match against known teams
    best_match = None
    best_match_confidence = 0
    if raw:
        for team in match_teams:
            if raw == team:
                best_match = team
                best_match_confidence = 1.0
                break
            # Partial match — team number contained in OCR output or vice versa
            elif len(raw) >= 2 and (team in raw or raw in team):
                score = len(min(team, raw, key=len)) / len(max(team, raw, key=len))
                if score > best_match_confidence:
                    best_match = team
                    best_match_confidence = score
            # Edit distance for close matches (e.g. "2l02" vs "2102")
            elif len(raw) >= 3 and len(team) >= 3:
                matches = sum(a == b for a, b in zip(raw, team))
                score = matches / max(len(raw), len(team))
                if score >= 0.6 and score > best_match_confidence:
                    best_match = team
                    best_match_confidence = score * 0.8  # Penalize fuzzy matches

    return {"ocr_raw": raw, "matched_team": best_match, "confidence": best_match_confidence}


def _detect_robots_in_frame(
    frame: np.ndarray,
    model,
    match_teams: list,
    blue_teams: list,
    red_teams: list,
    bumper_model=None,
    det_imgsz: Optional[int] = None,
) -> list:
    """Detect robots in a single frame. Returns list of robot dicts."""
    if bumper_model is not None:
        results = _predict_det(
            bumper_model, frame, conf=DET_CONF_THRESHOLD, imgsz=det_imgsz
        )
        schema = DetectionSchema.from_names(bumper_model.names)
        if schema.is_unified:
            bumpers, wholes, _balls, _hubs = schema.split_unified(
                sv.Detections.from_ultralytics(results)
            )
            robot_dets = bumpers if bumpers else [
                (b, None, c) for b, c in wholes
            ]
        else:
            robot_dets, _balls, _hubs = schema.split(
                sv.Detections.from_ultralytics(results)
            )
    else:
        results = _predict_det(
            model, frame, conf=DET_CONF_THRESHOLD, imgsz=det_imgsz
        )
        detections = sv.Detections.from_ultralytics(results)
        robot_dets = [
            (
                tuple(detections.xyxy[i]),
                None,
                (
                    float(detections.confidence[i])
                    if detections.confidence is not None
                    else 1.0
                ),
            )
            for i in range(len(detections))
            if detections.class_id[i] == 1
        ]

    robots = []
    for box, class_color, conf in robot_dets:
        x1, y1, x2, y2 = map(int, box)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        alliance = class_color or "unknown"

        if alliance == "blue":
            candidate_teams = blue_teams
        elif alliance == "red":
            candidate_teams = red_teams
        else:
            candidate_teams = match_teams

        ocr_result = _ocr_bumper_number(frame, box, candidate_teams)

        robot_crop = frame[max(0, y1):min(frame.shape[0], y2),
                          max(0, x1):min(frame.shape[1], x2)]
        _, crop_buf = cv2.imencode('.jpg', robot_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        crop_b64 = base64.b64encode(crop_buf).decode('utf-8')

        robots.append({
            "box": [x1, y1, x2, y2],
            "center": [cx, cy],
            "confidence": conf,
            "alliance": alliance,
            "ocr_raw": ocr_result["ocr_raw"],
            "matched_team": ocr_result["matched_team"],
            "ocr_confidence": ocr_result["confidence"],
            "crop": crop_b64,
            "frame_source": frame,  # Will be stripped before JSON response
        })
    return robots


def _deduplicate_robots(all_robots: list, merge_distance: float = 120.0) -> list:
    """Deduplicate robots detected across multiple frames.
    Keeps the detection with highest confidence for each unique position.
    If two detections from different frames are within merge_distance, they're the same robot."""
    if not all_robots:
        return []

    # Sort by confidence descending — best detections win
    all_robots.sort(key=lambda r: r["confidence"], reverse=True)

    unique = []
    for robot in all_robots:
        cx, cy = robot["center"]
        is_duplicate = False
        for existing in unique:
            ex, ey = existing["center"]
            dist = np.sqrt((cx - ex)**2 + (cy - ey)**2)
            if dist < merge_distance:
                is_duplicate = True
                # Keep existing (higher confidence), but update OCR if new one is better
                if robot["ocr_confidence"] > existing["ocr_confidence"]:
                    existing["ocr_raw"] = robot["ocr_raw"]
                    existing["matched_team"] = robot["matched_team"]
                    existing["ocr_confidence"] = robot["ocr_confidence"]
                # Keep the better crop (higher confidence detection)
                break
        if not is_duplicate:
            unique.append(robot)

    # Cap at 6 robots max (3 per alliance if possible)
    blue = [r for r in unique if r["alliance"] == "blue"][:MAX_ROBOTS_PER_ALLIANCE]
    red = [r for r in unique if r["alliance"] == "red"][:MAX_ROBOTS_PER_ALLIANCE]
    unknown = [r for r in unique if r["alliance"] == "unknown"]
    # Fill remaining slots with unknowns
    remaining_slots = MAX_ROBOTS_TOTAL - len(blue) - len(red)
    result = blue + red + unknown[:max(0, remaining_slots)]

    # Assign final indices
    for i, r in enumerate(result):
        r["index"] = i
        r["confidence"] = round(r["confidence"], 3)
        r["ocr_confidence"] = round(r["ocr_confidence"], 3)

    return result


@app.post("/api/detect-robots")
async def detect_robots(request: Request):
    """Detect robots across multiple calibration frames.
    Returns ALL detections (not deduplicated) so the user can tag each one.
    The frontend groups by team assignment on confirm."""
    body = await request.json()
    match_teams = body.get("match_teams", [])
    blue_teams = body.get("blue_teams", [])
    red_teams = body.get("red_teams", [])

    # Accept either a list of frames or single frame
    frames_b64 = body.get("frames", [])
    if not frames_b64 and body.get("frame"):
        frames_b64 = [body["frame"]]

    if not frames_b64:
        return JSONResponse(status_code=400, content={"error": "No frames provided"})

    model = YOLO(str(MODEL_PATH))
    det_imgsz = _infer_det_imgsz(MODEL_PATH, "FRC_MAIN_DET_IMGSZ")
    if BUMPER_MODEL_PATH.exists():
        bumper_model = (
            model
            if BUMPER_MODEL_PATH.resolve() == MODEL_PATH.resolve()
            else YOLO(str(BUMPER_MODEL_PATH))
        )
    else:
        bumper_model = None
    all_robots = []
    frame_dims = None

    for frame_idx, frame_b64 in enumerate(frames_b64):
        frame_bytes = base64.b64decode(frame_b64)
        frame_arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if frame_dims is None:
            frame_dims = (frame.shape[1], frame.shape[0])

        robots = _detect_robots_in_frame(
            frame,
            model,
            match_teams,
            blue_teams,
            red_teams,
            bumper_model=bumper_model,
            det_imgsz=det_imgsz,
        )
        for r in robots:
            r["frame_index"] = frame_idx
            r.pop("frame_source", None)
        all_robots.extend(robots)

    # Use Claude Vision for bumper number reading (much better than EasyOCR)
    if all_robots and match_teams:
        crops_b64 = [r["crop"] for r in all_robots]
        expected = [r["alliance"] if r.get("alliance") in ("blue", "red") else "unknown"
                    for r in all_robots]
        claude_results = _vision_read_bumpers(
            crops_b64, match_teams, blue_teams, red_teams,
            expected_alliances=expected,
        )
        for i, (robot, claude_result) in enumerate(zip(all_robots, claude_results)):
            if claude_result["team_number"]:
                robot["matched_team"] = claude_result["team_number"]
                robot["ocr_confidence"] = claude_result["confidence"]
                robot["ocr_raw"] = claude_result["team_number"]
                # Also update alliance if Claude is confident
                if claude_result["alliance"] in ("blue", "red"):
                    robot["alliance"] = claude_result["alliance"]

    # Assign indices and round floats
    for i, r in enumerate(all_robots):
        r["index"] = i
        r["confidence"] = round(r["confidence"], 3)
        r["ocr_confidence"] = round(r["ocr_confidence"], 3)

    w, h = frame_dims if frame_dims else (0, 0)
    return {
        "robots": all_robots,
        "frame_width": w,
        "frame_height": h,
        "frames_analyzed": len(frames_b64),
        "total_detections": len(all_robots),
    }


# --- TBA Event Session Endpoints ---

@app.post("/api/event/load")
async def load_event(request: Request):
    """Load an event from TBA by URL or event key."""
    global current_event
    from tba import load_event_data

    body = await request.json()
    url_or_key = body.get("url") or body.get("event_key", "")
    if not url_or_key:
        return JSONResponse(status_code=400, content={"error": "Provide a TBA event URL or event key"})

    try:
        event_data = await load_event_data(url_or_key)
        current_event = event_data

        # Persist event to DB and restore saved OCR regions
        from database import upsert_event, upsert_match, upsert_match_robot, get_ocr_regions as db_get_ocr_regions
        from tba import extract_hub_scores

        event_id = await upsert_event(
            event_key=event_data['event_key'],
            event_name=event_data['event_name'],
            year=event_data['year'],
            location=event_data.get('location'),
            start_date=event_data.get('start_date'),
            end_date=event_data.get('end_date'),
        )

        # Persist all matches and team assignments
        for m in event_data['matches']:
            blue_hub = m.get('blue_hub', {})
            red_hub = m.get('red_hub', {})

            match_id = await upsert_match(
                event_id=event_id,
                tba_match_key=m['key'],
                comp_level=m['comp_level'],
                match_number=m['match_number'],
                set_number=m.get('set_number', 1),
                tba_blue_score=m.get('blue_score'),
                tba_red_score=m.get('red_score'),
                tba_blue_hub_total=blue_hub.get('total'),
                tba_red_hub_total=red_hub.get('total'),
                tba_blue_hub_auto=blue_hub.get('auto'),
                tba_red_hub_auto=red_hub.get('auto'),
                tba_blue_hub_teleop=blue_hub.get('teleop'),
                tba_red_hub_teleop=red_hub.get('teleop'),
                tba_video_key=m.get('video_key'),
            )

            # Persist team assignments
            for i, team_num in enumerate(m['blue_teams']):
                await upsert_match_robot(match_id, 'blue', i + 1, team_num)
            for i, team_num in enumerate(m['red_teams']):
                await upsert_match_robot(match_id, 'red', i + 1, team_num)

        # Restore saved OCR regions and hub positions for this event
        saved_regions = await db_get_ocr_regions(event_data['event_key'])
        global custom_ocr_regions, event_hub_positions
        if saved_regions:
            custom_ocr_regions = saved_regions

        from database import get_hub_positions as db_get_hub_positions
        saved_hubs = await db_get_hub_positions(event_data['event_key'])
        if saved_hubs:
            event_hub_positions = saved_hubs

        # Kick off automatic camera calibration in the background. Never blocks or
        # fails the load: scheduling is a create_task, and errors are only logged.
        if AUTO_CALIB_ON_LOAD:
            try:
                _schedule_auto_calibrate(event_data['event_key'],
                                         event_data.get('matches') or [])
            except Exception as e:
                print(f"[auto-calib] could not schedule for "
                      f"{event_data.get('event_key')}: {e}")

        return {
            "event_key": event_data['event_key'],
            "event_name": event_data['event_name'],
            "year": event_data['year'],
            "location": event_data.get('location'),
            "team_count": len(event_data['teams']),
            "match_count": len(event_data['matches']),
            "matches": event_data['matches'],
            "teams": event_data['teams'],
            "timezone": event_data.get('timezone'),
            "has_ocr_regions": saved_regions is not None,
            "has_hub_positions": saved_hubs is not None,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/event/current")
async def get_current_event():
    """Get the currently loaded event data."""
    if not current_event:
        return JSONResponse(status_code=404, content={"error": "No event loaded"})
    return {
        "event_key": current_event['event_key'],
        "event_name": current_event['event_name'],
        "matches": current_event['matches'],
        "teams": current_event['teams'],
        "timezone": current_event.get('timezone'),
        "has_ocr_regions": custom_ocr_regions is not None,
        "has_hub_positions": event_hub_positions is not None,
        "field_season": field_season_mod.season_for_event(
            current_event['event_key']).public(),
    }


@app.get("/api/event/match/{match_key}")
async def get_match_details(match_key: str):
    """Get match details from DB (with robots and TBA ground truth)."""
    from database import get_match_by_key
    match = await get_match_by_key(match_key)
    if not match:
        return JSONResponse(status_code=404, content={"error": "Match not found"})
    return match


# --- Save / Update Results ---

@app.post("/api/match/save")
async def save_match_results(request: Request):
    """Save or update match results after inference and user corrections."""
    from database import (get_match_by_key, update_match_predictions,
                         update_robot_scores, save_scoring_events, update_match_notes)

    data = await request.json()
    match_key = data.get("match_key")
    if not match_key:
        return JSONResponse(status_code=400, content={"error": "match_key is required"})

    match = await get_match_by_key(match_key)
    if not match:
        return JSONResponse(status_code=404, content={"error": f"Match {match_key} not found in DB"})

    match_id = match['id']

    # Update predictions and video source
    if 'blue_predicted_score' in data or 'red_predicted_score' in data:
        await update_match_predictions(
            match_id,
            data.get('blue_predicted_score', match.get('blue_predicted_score', 0)),
            data.get('red_predicted_score', match.get('red_predicted_score', 0)),
            data.get('video_source'),
        )

    # Update notes
    if 'notes' in data:
        await update_match_notes(match_id, data['notes'])

    # Update robots (team numbers and corrected counts)
    robots = data.get('robots', [])
    for robot_data in robots:
        robot_id = robot_data.get('id')
        if not robot_id:
            continue
        await update_robot_scores(
            match_robot_id=robot_id,
            predicted_fuel_count=robot_data.get('predicted_fuel_count'),
            corrected_fuel_count=robot_data.get('corrected_fuel_count'),
            team_number=robot_data.get('team_number'),
        )

    # Save scoring events if provided
    if 'scoring_events' in data:
        await save_scoring_events(match_id, data['scoring_events'])

    # Return updated match
    updated = await get_match_by_key(match_key)
    return updated


# --- History Endpoints ---

@app.get("/api/history")
async def get_history():
    """Get all events with their scored matches."""
    from database import get_all_events, get_scored_matches

    events = await get_all_events()
    result = []
    for event in events:
        matches = await get_scored_matches(event['id'])
        if matches:
            event['matches'] = matches
            result.append(event)

    return result


@app.get("/api/history/all")
async def get_all_match_history():
    """Get all matches across all events (for history page)."""
    from database import get_all_events, get_event_matches

    events = await get_all_events()
    result = []
    for event in events:
        matches = await get_event_matches(event['id'])
        result.append({
            **event,
            'matches': matches,
        })

    return result


@app.get("/api/diagnostic/{key}")
async def get_diagnostic(key: str):
    """Stream the diagnostic JSONL for a live job or a saved match.
    Resolution order: diagnostic_<key>.jsonl (live) then diagnostic_match_<key>.jsonl (saved).
    """
    # Path-traversal guard: only allow safe key characters.
    if not key.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="invalid key")

    candidates = [
        UPLOAD_DIR / f"diagnostic_{key}.jsonl",
        UPLOAD_DIR / f"diagnostic_match_{key}.jsonl",
    ]
    target = next((p for p in candidates if p.exists()), None)
    if target is None:
        raise HTTPException(status_code=404, detail="no diagnostic data")

    def iter_file():
        with target.open("rb") as f:
            while chunk := f.read(8192):
                yield chunk

    return StreamingResponse(iter_file(), media_type="application/x-ndjson")


@app.get("/api/tracker_models")
@app.get("/api/sam2_models")  # legacy path (pre-rename UI builds)
async def tracker_models():
    """List the tracking backends (SAM3 default, SAM2 fallback), the selectable
    SAM2 encoder sizes and whether each checkpoint is downloaded.

    The UI uses `available` to disable sizes whose .pt file is missing, since picking
    one would silently degrade to Kalman tracking.
    """
    def _vllm_server_up() -> bool:
        try:
            req = urllib.request.Request(f"{VLM_SERVER_URL}/models", method="GET")
            with urllib.request.urlopen(req, timeout=1.5):
                return True
        except Exception:
            return False

    # Phase-exclusive lifecycle starts the server on demand during a job's
    # analysis phase, so "selectable" means installed, not currently serving.
    vllm_up = await asyncio.to_thread(_vllm_server_up)
    vllm_installed = (Path(__file__).parent.parent / ".venv-vllm" / "bin" / "vllm").exists()
    vllm_state = "online" if vllm_up else ("on-demand" if vllm_installed else "unavailable")

    return {
        "default": SAM2_MODEL_SIZE,
        "default_backend": TRACKING_BACKEND,
        "vllm_available": vllm_up or vllm_installed,
        "vllm_state": vllm_state,
        "backends": [
            {
                "id": "sam3",
                "label": "SAM 3",
                "detail": "instance tracking — best identity, default",
            },
            {
                "id": "sam2",
                "label": "SAM 2.1",
                "detail": "Hiera VOS — legacy fallback",
            },
        ],
        "models": [
            {
                "size": size,
                "label": label,
                "detail": detail,
                "available": _sam2_checkpoint_present(size),
            }
            for size, label, detail in _SAM2_SIZE_INFO
        ],
    }


@app.get("/api/vlm_models")
async def vlm_models_endpoint():
    """List selectable bumper-reader models and whether each is cached locally.

    All models are served by the same vLLM server in HF format; `status` is
    `ready` (in the HF cache) or `needs_download` (vLLM fetches it on first
    serve). The UI annotates `needs_download` but keeps it selectable.

    `default_reader` is the team_reader a job gets when the page sends none
    (env TEAM_READER / runtime override / knob default), so the reader picker
    can name it instead of hard-coding a label that goes stale.
    """
    from web import vlm_models
    # scan_cache_dir touches disk; keep the event loop free.
    rows = await asyncio.to_thread(vlm_models.describe)
    return {"default": vlm_models.DEFAULT_KEY, "models": rows,
            "default_reader": JobConfig().team_reader}


async def _load_db_roster(match_key: Optional[str]) -> Optional[tuple[list, list, list]]:
    """Server-authoritative roster from the DB: ``(match_teams, blue, red)``.

    The browser pushes the roster over the websocket within a 0.5 s window
    (see ``websocket_infer``); on a timeout — or when the page had no roster
    loaded for the selected match — the job historically ran with NO roster,
    which disables the alliance gate in ``_match_bumper_read_to_roster`` and
    lets a misread of one alliance's team number land on the other alliance's
    robot. The same roster is already in ``match_robots``, so load it here and
    use it as the default; a non-empty client roster still overrides.
    """
    if not match_key:
        return None
    try:
        match = await database.get_match_by_key(match_key)
    except Exception as e:
        print(f"  [roster] DB lookup failed for {match_key}: {e}")
        return None
    if not match:
        return None
    blue, red = [], []
    for r in match.get("robots", []):
        team = r.get("team_number")
        if team is None:
            continue
        (blue if r.get("alliance") == "blue" else red).append(str(team))
    if not blue and not red:
        return None
    return [*blue, *red], blue, red


@app.post("/api/infer")
async def infer(
    video_file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    team_reader: str = Form("local"),
    sam3_max_gpu_frames: Optional[int] = Form(None),
    tracking_backend: Optional[str] = Form(None),
    model_size: Optional[str] = Form(None),
    match_key: Optional[str] = Form(None),
    sam3_export_scale: Optional[float] = Form(None),
    # Pre-rename form field names, still accepted (new name wins).
    sam2_max_gpu_frames: Optional[int] = Form(None),
    sam2_export_scale: Optional[float] = Form(None),
    cull_hijack_enabled: Optional[bool] = Form(None),
    reanchor_enabled: Optional[bool] = Form(None),
    config_json: Optional[str] = Form(None),
):
    """Start inference job.

    Per-job knobs arrive either as the legacy named form fields above or as
    `config_json`, a JSON object of {knob_name: value} validated against the
    JobConfig registry — a bad knob fails the submit with 400 instead of
    failing minutes into inference. config_json wins over named fields.
    """
    # The match key names per-match files (replay meta, sidecars under data/):
    # refuse anything that is not a plain key before a job exists.
    if match_key and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", match_key):
        return JSONResponse(status_code=400, content={
            "error": "match_key may only hold letters, digits, '_' and '-'"})
    job_id = str(uuid.uuid4())

    # Resolve and validate the job config BEFORE touching the video source.
    overrides: dict = {}
    if sam3_max_gpu_frames is None:
        sam3_max_gpu_frames = sam2_max_gpu_frames
    if sam3_export_scale is None:
        sam3_export_scale = sam2_export_scale
    if team_reader and team_reader != "local":
        overrides["team_reader"] = team_reader
    if sam3_max_gpu_frames is not None:
        overrides["sam3_max_gpu_frames"] = sam3_max_gpu_frames
    if tracking_backend:
        overrides["tracking_backend"] = tracking_backend.lower()
    if model_size:
        overrides["sam2_model_size"] = model_size.lower()
    if sam3_export_scale is not None:
        overrides["sam3_export_scale"] = sam3_export_scale
    if cull_hijack_enabled is not None:
        overrides["cull_hijack_enabled"] = cull_hijack_enabled
    if reanchor_enabled is not None:
        overrides["reanchor_enabled"] = reanchor_enabled
    if config_json:
        try:
            extra = json.loads(config_json)
        except ValueError:
            return JSONResponse(status_code=400,
                                content={"error": "config_json is not valid JSON"})
        if not isinstance(extra, dict):
            return JSONResponse(status_code=400,
                                content={"error": "config_json must be a JSON object"})
        # Legacy keys (sam2_track_fps, ...) -> canonical before merging, so
        # config_json still wins over a named field for the same knob.
        overrides.update(job_config_registry.normalize_overrides(extra))
    try:
        job_config = JobConfig(overrides)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    # Submit-time VLM model check: reject an unresolvable model up front rather
    # than failing minutes into inference. All models are vLLM-served in HF
    # format, so a `needs_download` model is allowed (vLLM fetches it on first
    # serve) — only an unknown key is rejected here (JobConfig's choices already
    # guard this; this is the defensive second gate the brief called for).
    try:
        from web import vlm_models
        vlm_models.get(job_config.vlm_model)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    if not _sam2_checkpoint_present(job_config.sam2_model_size):
        print(f"  [sam2] WARNING: '{job_config.sam2_model_size}' checkpoint not found at "
              f"{_SAM2_MODELS[job_config.sam2_model_size][1]}; "
              f"SAM2 will fall back to Kalman tracking.")

    try:
        # Handle video source
        if video_file:
            # Content-addressed storage: A/B reruns of the same match re-upload
            # the identical file under a new job_id every time. Hash while
            # streaming to a temp file, then dedupe on (digest, size) so repeat
            # uploads reuse the existing file instead of duplicating ~100MB+
            # videos on disk. Jobs are keyed by job_id, not filename, so
            # sharing one file across jobs is safe.
            suffix = Path(video_file.filename or "").suffix or ".mp4"
            temp_path = UPLOAD_DIR / f"{job_id}.part"
            md5 = hashlib.md5()
            try:
                with open(temp_path, "wb") as f:
                    while True:
                        chunk = video_file.file.read(1024 * 1024)
                        if not chunk:
                            break
                        md5.update(chunk)
                        f.write(chunk)
                final_path = UPLOAD_DIR / f"video_{md5.hexdigest()}{suffix}"
                if final_path.exists() and final_path.stat().st_size == temp_path.stat().st_size:
                    temp_path.unlink()
                    print(f"  [upload] dedupe hit: reusing {final_path.name}")
                else:
                    os.replace(temp_path, final_path)
            except Exception:
                temp_path.unlink(missing_ok=True)
                raise
            video_path = final_path

        elif youtube_url:
            # Download YouTube video
            video_path = UPLOAD_DIR / f"{job_id}.mp4"
            ydl_opts = {
                # Select by RESOLUTION, not container. Forcing ext=mp4 on the video
                # stream caps quality at ~480p because YouTube serves 720p/1080p mostly
                # as VP9/AV1 (webm), not H.264 (mp4). Take the best video up to 1080p of
                # any codec, prefer H.264 at that resolution for clean OpenCV decode, and
                # remux to .mp4 so the output path stays {job_id}.mp4.
                'format': (
                    'bestvideo[height<=1080]+bestaudio[ext=m4a]/'
                    'bestvideo[height<=1080]+bestaudio/'
                    'best[height<=1080]/best'
                ),
                'format_sort': ['res:1080', 'vcodec:h264'],
                'merge_output_format': 'mp4',
                'outtmpl': str(video_path),
                'quiet': True
            }
            with yt_dlp.YoutubeDL(with_ytdlp_cookies(ydl_opts)) as ydl:
                ydl.download([youtube_url])
        
        else:
            return JSONResponse(status_code=400, content={"error": "No video file or YouTube URL provided"})
        
        # Create job; every per-job knob flows through the validated config.
        job = InferenceJob(
            job_id, video_path, match_key=match_key, config=job_config)
        # Seed the roster server-side from the DB so the alliance gate works
        # even if the browser never pushes one over the websocket. A non-empty
        # client roster still overrides this in websocket_infer.
        db_roster = await _load_db_roster(match_key)
        if db_roster is not None:
            job.match_teams, job.match_blue_teams, job.match_red_teams = db_roster
            print(f"  [roster] seeded from DB for {match_key}: "
                  f"blue={job.match_blue_teams} red={job.match_red_teams}")
        _prune_finished_jobs()  # finished jobs stop pinning models in memory
        jobs[job_id] = job
        
        return {"job_id": job_id}
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})



@app.post("/api/job/{job_id}/pause")
async def pause_job(job_id: str):
    """Pause an active inference job."""
    job = jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    if job.status in {"completed", "error"}:
        return JSONResponse(status_code=400, content={"error": f"Job already {job.status}"})
    job._paused = True
    job._pause_frame = job._current_frame
    return {"status": "paused", "job_id": job_id, "frame_num": job._pause_frame}


@app.post("/api/job/{job_id}/resume")
async def resume_job(job_id: str):
    """Resume a paused inference job."""
    job = jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    if job.status in {"completed", "error"}:
        return JSONResponse(status_code=400, content={"error": f"Job already {job.status}"})
    job._paused = False
    return {"status": "running", "job_id": job_id}


@app.post("/api/job/{job_id}/stop")
async def stop_job(job_id: str):
    """Stop an active inference job and finalize with current results."""
    job = jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    if job.status in {"completed", "error"}:
        return JSONResponse(status_code=400, content={"error": f"Job already {job.status}"})
    job._stopped = True
    job._paused = False
    return {"status": "stopping", "job_id": job_id, "frame_num": job._current_frame}


@app.post("/api/job/{job_id}/retry")
async def retry_job(job_id: str):
    """Continue an aborted analysis WITHOUT re-uploading the video.

    A calibration-drift abort stops the job before any tracking. After the operator
    fixes the calibration (approves the staged auto-fix or recalibrates manually),
    this re-runs the SAME video, match, and per-job config under a fresh job id. The
    new run re-scans calibration against the now-current epoch and, if it passes,
    processes normally. The client opens a websocket to the returned job_id to start
    it (a fresh job is not yet run-claimed, so the socket drives process_video).
    """
    old = jobs.get(job_id)
    if old is None:
        return JSONResponse(status_code=404, content={
            "error": "Job not found (it may have been pruned) — re-submit the match."})
    video_path = Path(str(old.video_path))
    if not video_path.exists():
        return JSONResponse(status_code=400, content={
            "error": "The original video is no longer on the server — re-submit the match."})
    new_id = str(uuid.uuid4())
    job = InferenceJob(new_id, video_path,
                       match_key=getattr(old, "match_key", None),
                       config=getattr(old, "config", None))
    # Re-seed the roster from the DB exactly as /api/infer does; the client still
    # overrides with any roster it pushes over the new websocket.
    db_roster = await _load_db_roster(getattr(old, "match_key", None))
    if db_roster is not None:
        job.match_teams, job.match_blue_teams, job.match_red_teams = db_roster
    _prune_finished_jobs()
    jobs[new_id] = job
    print(f"  [retry] continuing {job_id} as {new_id} "
          f"(video + config reused; calibration will be re-scanned)")
    return {"job_id": new_id, "previous_job_id": job_id}


@app.get("/api/replays")
async def list_replays_endpoint():
    rows = await database.list_replays()
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "label": r["label"], "created_at": r["created_at"],
            "blue_score": r["blue_score"], "red_score": r["red_score"],
            # Official TBA rosters (empty when the match wasn't imported);
            # the card view shows these, not the detected-team lists.
            "blue_teams": r["tba_blue_teams"],
            "red_teams": r["tba_red_teams"],
            "event_name": r["event_name"],
            "comp_level": r["tba_comp_level"],
            "match_number": r["match_number"],
            "set_number": r["set_number"],
            "match_key": r["match_key"],
            "duration_sec": r["duration_sec"], "status": r["status"],
            "processing_sec": r["processing_sec"],
            "thumb_url": f"/api/replays/{r['id']}/thumb",
            "video_url": f"/api/replays/{r['id']}/video",
            "render_status": r.get("render_status"),
            "render_error": r.get("render_error"),
        })
    return out


@app.get("/api/replays/{replay_id}/thumb")
async def get_replay_thumb(replay_id: str):
    row = await database.get_replay(replay_id)
    if not row or not Path(row["thumb_path"]).exists():
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(row["thumb_path"], media_type="image/jpeg")


@app.get("/api/replays/{replay_id}/video")
async def get_replay_video(replay_id: str, request: Request):
    row = await database.get_replay(replay_id)
    if not row or not Path(row["video_path"]).exists():
        return JSONResponse(status_code=404, content={"error": "not found"})
    path = Path(row["video_path"])
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header is None:
        return FileResponse(str(path), media_type="video/mp4")

    # Parse "bytes=START-END"
    units, _, rng = range_header.partition("=")
    start_s, _, end_s = rng.partition("-")
    try:
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
    except ValueError:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    start = max(0, start)
    end = min(end, file_size - 1)
    if start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    length = end - start + 1

    def iter_slice(chunk=64 * 1024):
        remaining = length
        with path.open("rb") as f:
            f.seek(start)
            while remaining > 0:
                data = f.read(min(chunk, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
    }
    return StreamingResponse(iter_slice(), status_code=206,
                             media_type="video/mp4", headers=headers)


def _safe_filename(label: str, ext: str) -> str:
    """Filesystem-safe download filename derived from a replay label."""
    base = "".join(c if (c.isalnum() or c in "._-") else "_"
                   for c in (label or "replay")).strip("_") or "replay"
    return f"{base}.{ext}"


@app.get("/api/replays/{replay_id}/download/video")
async def download_replay_video(replay_id: str):
    """Serve the recorded mp4 as an attachment (forces a download with a clean name)."""
    row = await database.get_replay(replay_id)
    if not row or not Path(row["video_path"]).exists():
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(row["video_path"], media_type="video/mp4",
                        filename=_safe_filename(row["label"], "mp4"))


@app.get("/api/replays/{replay_id}/download/data")
async def download_replay_data(replay_id: str):
    """Serve the match data (meta.json: summary + per-frame tracking + events) as a download."""
    row = await database.get_replay(replay_id)
    if not row or not Path(row["meta_path"]).exists():
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(row["meta_path"], media_type="application/json",
                        filename=_safe_filename(row["label"], "json"))


@app.get("/api/replays/{replay_id}")
async def get_replay_endpoint(replay_id: str):
    row = await database.get_replay(replay_id)
    if not row:
        return JSONResponse(status_code=404, content={"error": "not found"})
    meta_path = Path(row["meta_path"])
    if not meta_path.exists():
        return JSONResponse(status_code=404, content={"error": "metadata missing"})
    meta = json.loads(meta_path.read_text())
    # TBA match identity for the player header (the job GUID stays available
    # as `id` for troubleshooting).
    info = {"id": row["id"], "label": row["label"], "match_key": row["match_key"],
            "render_status": row.get("render_status"), "render_error": row.get("render_error"),
            "render_stats": hud_render.read_stats(meta_path.parent)}
    if row["match_key"]:
        match = await database.get_match_by_key(row["match_key"])
        if match:
            info.update({
                "event_name": match["event_name"],
                "comp_level": match["comp_level"],
                "match_number": match["match_number"],
                "set_number": match["set_number"],
            })
    meta["replay_info"] = info
    return JSONResponse(content=meta)


@app.get("/api/replays/{job_id}/identities")
async def get_replay_identities(job_id: str):
    """Robot-slot identities for a job, each with its captured bumper crops as
    data-URLs. Raw embeddings are NEVER exposed to the client."""
    ids = await database.get_match_identities(job_id)
    canonical = []
    for alliance, slots in (("blue", range(3)), ("red", range(3, 6))):
        candidates = [r for r in ids if r.get("alliance") == alliance]
        by_slot = {}
        used_identity_ids = set()
        for row in candidates:
            slot = row.get("slot")
            if slot in slots and slot not in by_slot:
                by_slot[slot] = row
                used_identity_ids.add(row.get("identity_id"))
        remaining = [
            row for row in candidates
            if row.get("identity_id") not in used_identity_ids
        ]
        remaining.sort(
            key=lambda row: (
                not bool(row.get("confirmed")),
                -(float(row.get("confidence") or 0.0)),
                int(row.get("identity_id") or 0),
            )
        )
        for slot, row in zip((s for s in slots if s not in by_slot), remaining):
            row = dict(row)
            row["slot"] = slot
            row["slot_label"] = InferenceJob._slot_label(slot)
            by_slot[slot] = row
        canonical.extend(by_slot[slot] for slot in slots if slot in by_slot)
    ids = canonical
    out = []
    for r in ids:
        identity_id = r.get("identity_id")
        if identity_id is None:
            identity_id = r["slot"]
        crops = await database.get_match_crops(job_id, identity_id)
        out.append({
            "slot": r["slot"] if r["slot"] is not None else -1,
            "slot_label": r["slot_label"] if r["slot_label"] is not None else "occluded",
            "alliance": r["alliance"],
            "team_number": r["team_number"], "confirmed": bool(r["confirmed"]),
            "source": r["source"], "confidence": r["confidence"],
            # Whole-match label confidence (None on older rows / no global
            # resolve): the label's share of the slot's team score + runner-up.
            "label_share": r.get("label_share"),
            "runner_up_team": r.get("runner_up_team"),
            "runner_up_share": r.get("runner_up_share"),
            "identity_id": identity_id,
            "crops": [
                "data:image/jpeg;base64," + base64.b64encode(c["image"]).decode()
                for c in crops if c["image"] is not None
            ],
        })
    resp = {"job_id": job_id, "robots": out}
    try:
        segments = await database.get_match_identity_segments(job_id)
    except Exception:
        segments = []
    if segments:
        # identity_swap_resolve / identity_segment_resolve runs only: per-slot
        # team segments over time (each robot row above keeps its whole-match
        # label).
        resp["segments"] = segments
    return resp


@app.post("/api/replays/{job_id}/correct")
async def correct_replay_identity(job_id: str, request: Request):
    """Correct one robot slot's team. Updates the stored identity, fixes the
    replay's displayed team list, and mints VERIFIED gallery exemplars from the
    slot's crops (only when the replay has an event_key)."""
    body = await request.json()
    identity_id = body.get("identity_id")
    slot = body.get("slot")
    if slot is not None:
        slot = int(slot)
    team = str(body["team_number"]).strip()
    
    ids = await database.get_match_identities(job_id)
    rec = None
    if identity_id is not None:
        rec = next((r for r in ids if r.get("identity_id") == int(identity_id)), None)
    elif slot is not None:
        rec = next((r for r in ids if r.get("slot") == slot), None)
        
    if rec is None:
        return JSONResponse(status_code=404, content={"error": "identity not found"})
        
    resolved_identity_id = rec.get("identity_id")
    if resolved_identity_id is None:
        resolved_identity_id = rec["slot"]
    resolved_slot = rec.get("slot")
    # The HUD renderer relabels the video from recorded corrections; read the
    # slot's label BEFORE the identity row below is updated.
    # Recording must never block the correction itself (e.g. a locked DB).
    try:
        render_correction = await _record_slot_correction(job_id, rec, team)
    except Exception as e:
        print(f"[correct] slot-correction record failed for {job_id}: {e}")
        render_correction = {"recorded": False, "reason": f"record failed: {e}"}
        
    alliance = rec["alliance"]
    # 1. update identity (preserve slot_label/alliance/confirmed/source/confidence).
    # The stored label share describes the OLD label: picking the runner-up
    # swaps label and runner-up (shares included); any other new team has an
    # unknown share, so the share is cleared and the old label becomes the
    # alternative (its share kept). Re-saving the same team changes nothing.
    conf = {}
    old_team = rec.get("team_number")
    if str(old_team) != team:
        if rec.get("runner_up_team") is not None and str(rec["runner_up_team"]) == team:
            conf = {"label_share": rec.get("runner_up_share"),
                    "runner_up_team": old_team, "runner_up_share": rec.get("label_share")}
        else:
            conf = {"label_share": None,
                    "runner_up_team": old_team,
                    "runner_up_share": rec.get("label_share") if old_team is not None else None}
    await database.upsert_match_robot_identity(
        {**rec, **conf, "job_id": job_id, "identity_id": resolved_identity_id,
         "team_number": team})
    # 2. update the replay's team lists for display + mint exemplars
    replay = await database.get_replay(job_id)
    minted = 0
    if replay is not None:
        key = "blue_teams" if alliance == "blue" else "red_teams"
        try:
            teams = json.loads(replay.get(key) or "[]")
        except Exception:
            teams = []
        # replace this slot's old team with the corrected one (best-effort positional)
        old = rec["team_number"]
        teams = [team if str(t) == str(old) else t for t in teams]
        if team not in [str(t) for t in teams]:
            teams.append(team)
        await database.update_replay_teams(job_id, key, json.dumps(teams))
        # 3. mint verified exemplars from this identity's crops (needs event_key + color)
        event_key = replay.get("event_key")
        color = alliance if alliance in ("red", "blue") else None
        if event_key and color:
            for c in await database.get_match_crops(job_id, resolved_identity_id):
                if c["embedding"] is None:
                    continue
                await database.insert_gallery_exemplar({
                    "event_key": event_key,
                    "source_match_key": replay.get("match_key"),
                    "team": team, "alliance_color": color,
                    "embedding": c["embedding"], "legibility": c["legibility"],
                    "image": c["image"], "verified": 1, "job_id": job_id,
                    # Carry the crop's own embed_model forward — it may have
                    # been captured by an older model than the current job.
                    "embed_model": c["embed_model"]})
                minted += 1
    return {"status": "ok", "slot": resolved_slot if resolved_slot is not None else -1,
            "identity_id": resolved_identity_id, "team_number": team,
            "verified_exemplars": minted, "render_correction": render_correction}


async def _record_slot_correction(job_id: str, rec: dict, team: str) -> dict:
    """Append {slot, old, new} to replay_slot_corrections (HUD post-render
    spec section 2). ``old`` is the slot's label just before this correction:
    the latest recorded correction's new team, else the finalize label
    (meta.summary.slot_labels, AMBIGUOUS -> None), else the identity row's
    team. An identity row without a slot is not recorded."""
    from web import hud_labels
    slot = rec.get("slot")
    if slot is None:
        return {"recorded": False,
                "reason": "this identity has no slot, so the video cannot be relabelled"}
    slot = int(slot)
    prior = [c for c in await database.get_slot_corrections(job_id) if c["slot"] == slot]
    if prior:
        old = hud_labels.norm_team(prior[-1]["new_team"])
    else:
        summary = None
        replay = await database.get_replay(job_id)
        meta_path = Path(replay["meta_path"]) if replay and replay.get("meta_path") else None
        if meta_path is not None and meta_path.exists():
            try:
                meta = await asyncio.to_thread(lambda: json.loads(meta_path.read_text()))
                summary = meta.get("summary")
            except Exception as e:
                print(f"[correct] meta.json unreadable, old label from the identity row: {e}")
        old = hud_labels.label_before_correction(summary, slot, rec.get("team_number"))
    await database.insert_slot_correction(job_id, slot, old, team)
    return {"recorded": True, "slot": slot, "old": old, "new": team}


@app.get("/api/gallery")
async def list_gallery(event_key: str):
    """List appearance-gallery exemplars for an event. Returns thumbnails as
    data-URLs; never serializes the raw embedding bytes. Rows of the DEFAULT
    robot_embedder's model are listed (S4 since Nov 11; jobs deposit rows
    tagged with their own embedder, so the page follows the default)."""
    try:
        model = embedder_model_name(resolve_embedder_backend(JobConfig().robot_embedder)[0])
    except Exception:
        model = EMBED_ACTIVE_MODEL
    rows = await database.get_gallery_exemplars(event_key, embed_model=model)
    # Build a job_id -> roster ([blue+red team numbers]) map once, so each
    # exemplar can offer the 6 robots from the match it was pulled from.
    roster_by_job: dict[str, list] = {}
    for job_id in {r.get("job_id") for r in rows if r.get("job_id")}:
        replay = await database.get_replay(job_id)
        if not replay:
            continue
        teams = []
        for key in ("blue_teams", "red_teams"):
            try:
                teams.extend(str(t) for t in json.loads(replay.get(key) or "[]"))
            except (ValueError, TypeError):
                pass
        roster_by_job[job_id] = teams
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "team": r["team"], "alliance_color": r["alliance_color"],
            "verified": bool(r["verified"]), "legibility": r["legibility"],
            "job_id": r.get("job_id"),
            "match_teams": roster_by_job.get(r.get("job_id"), []),
            "image": ("data:image/jpeg;base64," + base64.b64encode(r["image"]).decode())
                      if r.get("image") else None,
        })
    return {"event_key": event_key, "exemplars": out}


@app.post("/api/gallery/{gid}")
async def update_gallery(gid: int, request: Request):
    """Relabel team/alliance_color or toggle verified on one gallery exemplar."""
    body = await request.json()
    color = body.get("alliance_color")
    if color is not None and color not in ("red", "blue"):
        return JSONResponse(status_code=400,
                            content={"error": "alliance_color must be 'red' or 'blue'"})
    team = body.get("team")
    if team is not None:
        team = str(team).strip()
    verified = body.get("verified")
    if verified is not None:
        verified = bool(verified)
    await database.update_gallery_exemplar(
        gid, team=team, alliance_color=color, verified=verified)
    return {"status": "ok", "id": gid}


@app.delete("/api/gallery/{gid}")
async def remove_gallery(gid: int):
    """Delete one gallery exemplar."""
    await database.delete_gallery_exemplar(gid)
    return {"status": "deleted", "id": gid}


@app.delete("/api/gallery")
async def clear_gallery(event_key: str):
    """Delete ALL gallery exemplars for an event (troubleshooting reset). The
    gallery regenerates from match processing, so this is a cache clear, not
    permanent data loss."""
    removed = await database.clear_gallery_exemplars(event_key)
    return {"status": "cleared", "event_key": event_key, "removed": removed}


@app.post("/api/replays/{replay_id}/render")
async def render_replay_endpoint(replay_id: str):
    """Queue a HUD video render (final labels + recorded corrections). 409
    while one is queued or running for this replay."""
    row = await database.get_replay(replay_id)
    if not row:
        return JSONResponse(status_code=404, content={"error": "not found"})
    busy = replay_id in _render_inflight
    if not busy and row.get("meta_path"):
        busy = hud_render.lock_holder(Path(row["meta_path"]).parent) is not None
    if busy or not await enqueue_render(replay_id):
        # A correction made now is recorded, but the running render read the
        # corrections when it started: the user re-renders once it finishes.
        return JSONResponse(status_code=409, content={"error": RENDER_BUSY_MESSAGE})
    return {"status": "queued", "id": replay_id}


@app.delete("/api/replays/{replay_id}")
async def delete_replay_endpoint(replay_id: str):
    row = await database.get_replay(replay_id)
    if not row:
        return JSONResponse(status_code=404, content={"error": "not found"})
    replay_dir = Path(row["video_path"]).parent
    if replay_dir.exists():
        shutil.rmtree(replay_dir, ignore_errors=True)
    await database.delete_replay(replay_id)
    return {"status": "deleted", "id": replay_id}


@app.websocket("/ws/infer/{job_id}")
async def websocket_infer(websocket: WebSocket, job_id: str):
    """WebSocket endpoint for streaming inference results"""
    await websocket.accept()
    
    if job_id not in jobs:
        await websocket.send_json({"type": "error", "error": "Job not found"})
        await websocket.close()
        return
    
    job = jobs[job_id]
    reattach = job._run_claimed
    job.websocket = websocket
    job.diagnostic.set_ws_send(job._diagnostic_ws_send)

    # Wait briefly for match team data from frontend
    try:
        msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
        data = json.loads(msg)
        if data.get("type") == "robot_identifications":
            # Store match teams for continuous bumper OCR during inference.
            # Only override the DB-seeded roster (set at job creation) when the
            # client actually supplies one — an empty client message must not
            # wipe a good server-side roster.
            client_blue = data.get("blue_teams") or []
            client_red = data.get("red_teams") or []
            if client_blue or client_red:
                job.match_teams = data.get("match_teams", []) or [*client_blue, *client_red]
                job.match_blue_teams = client_blue
                job.match_red_teams = client_red
                print(
                    "Received match roster for VLM: "
                    f"blue={job.match_blue_teams} red={job.match_red_teams}"
                )
    except (asyncio.TimeoutError, Exception):
        pass

    try:
        if reattach:
            # The job's run is owned by the connection that claimed it; this
            # one only attaches for streaming (job._send_ws already targets
            # the newest socket). Running _run_job_serialized again here used
            # to queue a SECOND process_video over the same job.
            if job.status in ("completed", "error"):
                await job._send_ws({
                    "type": "status", "status": job.status,
                    "error": job.error,
                    "message": "Job already finished — results are in Replays.",
                })
            else:
                await job._send_ws({
                    "type": "status", "status": job.status or "processing",
                    "message": "Re-attached to running job; streaming resumed.",
                })
                done_task = asyncio.create_task(job._done_event.wait())
                recv_task = asyncio.create_task(_drain_client(websocket))
                try:
                    finished, _pending = await asyncio.wait(
                        {done_task, recv_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in finished:
                        t.exception()  # retrieve WebSocketDisconnect etc.
                finally:
                    done_task.cancel()
                    recv_task.cancel()
        else:
            job._run_claimed = True
            try:
                await _run_job_serialized(job)
            finally:
                job._done_event.set()
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for job {job_id}")
    except Exception as e:
        print(f"Error in websocket_infer: {e}")
        await job._send_ws({"type": "error", "error": str(e)})
    finally:
        # Only tear down job-side streaming if this socket is still the
        # job's current one — a stale handler exiting after a reattach must
        # not sever the new connection.
        if job.websocket is websocket:
            try:
                job.diagnostic.set_ws_send(None)
            except Exception:
                pass
            job.websocket = None
        try:
            await websocket.close()
        except:
            pass


async def _drain_client(websocket: WebSocket) -> None:
    """Consume messages from a reattached (read-only) viewer until it
    disconnects; raises WebSocketDisconnect to end the attachment."""
    while True:
        await websocket.receive_text()


# Mount static files
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

class NoCacheMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if "/static/" in str(request.url):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheMiddleware)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("FRC_PORT", "8004")))
