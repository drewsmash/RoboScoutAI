"""Automatic per-camera calibration when an event loads (review-first).

Spec: docs/superpowers/specs/2026-11-10-auto-calibration-review-design.md

Given one reference match's footage, each camera gets ONE of:
  * full_solve  — the event has no calibration for the camera: aggregate AprilTag
                  corners across the match and solve a full pinhole camera.
  * verify      — the event has a covering epoch: check it against the footage. If it
                  still aligns the record is ``verified`` (nothing to confirm).
  * pose_resolve— the covering epoch no longer aligns: re-solve only the pose
                  against its lens (``pose_autofix``) and stage it for review.

``resolve_moved_camera`` serves the JOB side (knob calib_auto_on_move): a camera that
failed the start-of-match drift check is solved from that match's footage alone
(pose re-solve, fresh full solve, both again without low-support tag decodes).

Nothing here persists anything or writes a calibration version — the result is a
record dict + candidate calibration + overlay image, which the app stores as a
review artifact. The operator confirms (promotes to a version) or corrects manually.

All heavy functions take explicit inputs so they are testable without the app; the
yt-dlp download is a separate injectable function so tests never touch the network.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from web.field.calibration import (CameraCalibration, Calibrator, CalibrationError,
                                   check_solve_plausible, tag_alignment_error)
from web.field.match_order import match_sort_key, select_epoch
from web.field.pose_autofix import (PoseFixConfig, aggregate_tag_corners, evaluate_fix,
                                    resolve_pose)
from web.field.season import DEFAULT_LAYOUT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOOTAGE_DIRS = (PROJECT_ROOT / "data" / "test_footage", PROJECT_ROOT / "data" / "videos")
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "test_footage"

STATUSES = ("running", "ready", "verified", "confirmed", "failed")
# A failed record is retried on event load only once it is this old (a reload
# should not re-resolve / re-download footage every time); force always re-runs.
FAILED_RETRY_AFTER_S = 6 * 3600
# A run skips cameras already in one of these states unless forced.
SETTLED_STATUSES = frozenset({"ready", "verified", "confirmed"})

# Fewest known tags a frame may show and still verify an existing epoch (see
# AutoCalibConfig.verify_min_tags): 4 corners of ONE coplanar tag fit many poses.
VERIFY_MIN_TAGS_FLOOR = 2
# method of a record the operator accepted as-is ("Confirm good" on /calibrate).
OPERATOR_CONFIRM_METHOD = "operator_confirm"

_MATCH_KEY_RE = re.compile(r"^[A-Za-z0-9]+_(qm|ef|qf|sf|f)\d+(m\d+)?$")

# BGR colours for the overlay
GREEN = (0, 255, 0)
CYAN = (255, 255, 0)
ORANGE = (0, 165, 255)


class AutoCalibError(Exception):
    """A per-camera / per-event failure whose message is the record's reason."""


@dataclass
class AutoCalibConfig:
    window: tuple = (18.0, 1e9)       # skip the pre-auto framing
    stride_sec: float = 1.0
    mad_px: float = 5.0
    min_tags: int = 3                 # solve / verify / pose-resolve conditioning
    check_min_tags: int = 2           # per-frame validation floor (mirrors CALIB_CHECK_MIN_TAGS)
    # VERIFYING an existing epoch (no new pose / lens is solved) also accepts frames
    # with this many known tags when no frame shows ``min_tags`` — the job's own
    # per-match corner check accepts 2 (CALIB_CHECK_MIN_TAGS), and a corner that
    # only ever decodes the hub-front pair could otherwise never verify. Clamped to
    # >= VERIFY_MIN_TAGS_FLOOR: one coplanar tag (4 corners) is too weak to verify.
    verify_min_tags: int = 2
    validate_samples: int = 12
    drift_max_m: float = 0.5          # mirrors CALIB_DRIFT_MAX_M
    max_center_shift_m: float = 1.0   # pose_resolve sanity bound (PoseFixConfig)
    # Tag layout the solve is against. Callers pass the event's season
    # (web.field.season.season_for_event); the default is only for no-event use.
    field_season: str = DEFAULT_LAYOUT
    # Temporal median of the camera crop over the match window: the camera is static
    # in play, so robots/balls/people blocking a tag vanish. Tags decoded only there
    # join the aggregated set, and it is the overlay / locator image. 0 disables.
    median_frames: int = 31
    # Full-solve branch: grow the solve outward by locating undecoded tags
    # (web.field.tag_locator), quad candidates gated by a Jev judgement.
    locate_undecoded: bool = True
    jev_verify: bool = True
    jev_min_p: float = 0.6
    locate_init_model: str = "pp_k1"
    # A fresh full solve frees the lens; tags clustered on one structure (a hub
    # corner spans ~0.6-0.9 m) fit perfectly yet extrapolate wildly (2026casnd
    # corner_left). Below this field-space spread a full solve is never "ready".
    min_full_solve_spread_m: float = 2.0
    # Neural field-keypoint fallback (web.field.keypoint_calib): when < min_tags
    # AprilTags decode or tags cluster below min_full_solve_spread_m on a 2026 field,
    # predict 55 canonical 3D landmarks on the temporal median and solve via RANSAC-PnP.
    keypoint_fallback: bool = True
    keypoint_model_path: Optional[str] = None
    keypoint_min_inliers: int = 10


@dataclass
class AutoCalibResult:
    record: dict
    calibration: Optional[CameraCalibration]
    overlay: Optional[np.ndarray]
    median: Optional[np.ndarray] = None       # raw temporal-median crop (no overlay)
    candidates: list = field(default_factory=list)   # locator candidates (eval/debug)


# ------------------------------------------------------------------ endgame cutoff
# Seasons whose broadcast re-tiles the camera row at the endgame
# (Season.endgame_layout_switch; 2025 Champs: the reef cameras narrow at 0:20 and a
# barge view appears) calibrate on the pre-endgame framing only: one calibration
# cannot fit both, and the switch otherwise looks like a camera move.
ENDGAME_CLOCK_MARGIN_S = 3.0    # stop this long before the clock reads endgame_s
                                # (2025hop: the cut lands ~1 s after it reads 0:20)
ENDGAME_MOVE_MARGIN_S = 5.0     # before a detected move (3 s motion stride + slack)
ENDGAME_MIN_WINDOW_S = 30.0     # a cutoff leaving less than this is not believed


def endgame_start_from_clock(samples, fps: float, periods, season) -> Optional[dict]:
    """Video time (s) at which the endgame starts, from the match-clock scan.

    ``samples``: [(frame, clock_seconds_or_None)] (``web.app.scan_clock_samples``);
    ``periods``: the labelled periods ``compute_active_windows`` found. With a teleop
    period: the median over its reads within a minute of the endgame of
    ``t + (clock - endgame_s)`` (isolated misreads drop out) -> method
    "match_clock". With only the auto countdown: its start + auto_s + teleop_s -
    endgame_s, ignoring the auto/teleop pause -> a LOWER bound, method
    "match_clock_auto". None when neither was found."""
    if not samples or not fps or fps <= 0:
        return None
    by = {p.get("label"): p for p in (periods or [])}
    tele = by.get("teleop")
    if tele is not None:
        lo, hi = int(tele["start_frame"]), int(tele["end_frame"])
        top = min(float(tele.get("start_seconds") or season.teleop_s), season.endgame_s + 60)
        est = [f / fps + (v - season.endgame_s) for f, v in samples
               if v is not None and lo <= f <= hi and season.endgame_s <= v <= top]
        if len(est) >= 5:
            med = float(np.median(est))
            est = [e for e in est if abs(e - med) <= 3.0]
            return {"endgame_t_s": round(float(np.median(est)), 2), "method": "match_clock",
                    "reads": len(est)}
    auto = by.get("auto")
    if auto is not None:
        start = (int(auto["start_frame"]) / fps
                 - max(0.0, season.auto_s - float(auto.get("start_seconds") or season.auto_s)))
        return {"endgame_t_s": round(start + season.auto_s + season.teleop_s
                                     - season.endgame_s, 2),
                "method": "match_clock_auto"}
    return None


def endgame_cutoff(season, window, *, clock: Optional[dict] = None,
                   move_t: Optional[float] = None) -> dict:
    """{"cutoff_s", "method", "endgame_t_s"?}: where the calibration window ends for a
    season whose broadcast switches layout at the endgame. In order:
      * the match clock (``clock`` from endgame_start_from_clock) - margin;
      * else the conservative estimate auto_s + teleop_s - endgame_s - margin from the
        START of the video (footage never starts after the match does, so the real
        endgame is later), lowered to a detected camera move (``move_t``) - margin
        when that comes earlier (a broadcast trimmed into the match). A move after
        the estimate never raises it: with few tags the split time can land well
        after the real switch (2025hop qm2 corner_right: 161 s vs 145.5 s).
    The cutoff never extends ``window`` and a clock cutoff leaving less than
    ENDGAME_MIN_WINDOW_S of window is ignored."""
    lo, hi = float(window[0]), float(window[1])
    if clock and clock.get("endgame_t_s") is not None:
        cut = float(clock["endgame_t_s"]) - ENDGAME_CLOCK_MARGIN_S
        if cut - lo >= ENDGAME_MIN_WINDOW_S:
            return {"cutoff_s": round(min(hi, cut), 2), "method": clock.get("method",
                                                                               "match_clock"),
                    "endgame_t_s": float(clock["endgame_t_s"])}
    est = season.auto_s + season.teleop_s - season.endgame_s - ENDGAME_CLOCK_MARGIN_S
    out = {"cutoff_s": est, "method": "estimate"}
    if move_t is not None:
        mv = float(move_t) - ENDGAME_MOVE_MARGIN_S
        if mv < est and mv - lo >= ENDGAME_MIN_WINDOW_S:
            out = {"cutoff_s": mv, "method": "camera_move", "move_t_s": float(move_t)}
    out["cutoff_s"] = round(min(hi, out["cutoff_s"]), 2)
    return out


# --------------------------------------------------------------------------- footage

def valid_match_key(match_key) -> bool:
    return bool(match_key) and bool(_MATCH_KEY_RE.match(str(match_key)))


def local_video_for(match_key: str, dirs=None) -> Optional[Path]:
    """``<dir>/<match_key>.mp4`` from the first footage dir that has it, else None.
    The key is validated first so it can never escape the footage dirs."""
    if not valid_match_key(match_key):
        return None
    for d in (dirs or FOOTAGE_DIRS):
        p = Path(d) / f"{match_key}.mp4"
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _local_keys_for_event(event_key: str, dirs) -> set:
    keys = set()
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in d.glob(f"{event_key}_*.mp4"):
            if valid_match_key(p.stem) and p.stem.startswith(f"{event_key}_"):
                keys.add(p.stem)
    return keys


def pick_reference_match(event_key: str, matches, dirs=None):
    """Choose the reference match for an event.

    Returns ``(match_key, local_path, download_match)``:
      * the earliest match (``match_sort_key`` order: quals first) with local footage
        -> (key, path, None). Local files named ``<event>_<level><n>.mp4`` count even
        if the match list is empty (event not loaded in this process);
      * else the earliest QUAL match with a TBA ``video_key`` -> (key, None, match);
      * else (None, None, None).
    """
    dirs = dirs or FOOTAGE_DIRS
    by_key = {m.get("key"): m for m in (matches or []) if m.get("key")}
    keys = set(by_key) | _local_keys_for_event(event_key, dirs)
    for mk in sorted(keys, key=match_sort_key):
        p = local_video_for(mk, dirs)
        if p is not None:
            return mk, p, None
    for mk in sorted(by_key, key=match_sort_key):
        m = by_key[mk]
        if match_sort_key(mk)[0] == 0 and m.get("video_key"):
            return mk, None, m
    return None, None, None


def download_match_video(video_key: str, out_path: Path) -> Path:
    """Download one YouTube match video as OpenCV-decodable H.264 mp4 (the
    scripts/download_match.py recipe: deno on PATH before importing yt_dlp, <=1080p,
    prefer h264, merge to mp4). Raises AutoCalibError carrying the yt-dlp error."""
    deno = os.path.expanduser("~/.deno/bin")
    if os.path.isdir(deno) and deno not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = deno + os.pathsep + os.environ.get("PATH", "")
    import yt_dlp  # after PATH so the JS runtime unlocks >360p formats

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": ("bestvideo[height<=1080]+bestaudio[ext=m4a]/"
                   "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"),
        "format_sort": ["res:1080", "vcodec:h264"],
        "merge_output_format": "mp4",
        "outtmpl": str(out_path),
        "quiet": True,
        "noprogress": True,
    }
    from web.ytdlp_cookies import with_cookies  # YTDLP_COOKIES_FILE (datacenter IPs)
    try:
        with yt_dlp.YoutubeDL(with_cookies(opts)) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_key}"])
    except Exception as e:  # yt_dlp.utils.DownloadError and friends
        raise AutoCalibError(f"download of {video_key} failed: {str(e)[:300]}")
    if not out_path.is_file():
        raise AutoCalibError(f"download of {video_key} produced no file at {out_path}")
    return out_path


FREE_LENS_MIN_TAGS = 8   # a freer lens needs this many tags (not just spread) to be supported


def free_lens_ladder(cal, corr, image_size, season, fm=None):
    """Free the lens step by step (k1, then full) from a constrained fit ``cal`` — a
    freer model is kept only if it fits clearly better (< 0.8 x RMS) and its distortion
    does not fold back — over the field area in view when ``fm`` is given (else over the
    points). Needs >= FREE_LENS_MIN_TAGS tags: 4 hub tags + 2 clicked wall tags span
    4.7 m yet free "k1" fit them at 0.34 px and folded everywhere else (2026casnd
    corner_right). Callers must also check the tags' field spread (``tag_spread_m``).
    Returns (cal, the freest model adopted or None)."""
    from web.field import tag_locator as tl
    pts = np.vstack([np.asarray(i, float).reshape(-1, 2) for i, _ in corr.values()])
    n_tags = len({k for k in corr})
    freed = None
    if n_tags < FREE_LENS_MIN_TAGS:
        return cal, None
    for model in ("k1", "full"):
        if n_tags < tl.MODEL_MIN_TAGS[model]:
            break
        try:
            c = tl.solve_model(corr, image_size, season, model, prev=cal)
        except CalibrationError:
            continue
        mono = (tl.monotonic_ok(c, corr, fm, image_size) if fm is not None
                else tl.distortion_monotonic(c, image_size, pts))
        if c.rms_error < 0.8 * cal.rms_error and mono:
            cal, freed = c, model
    return cal, freed


def solve_fresh_lens(corr, image_size, season, fm, min_spread_m: float = 2.0,
                     init_model: str = "pp_k1"):
    """A camera solve with NO prior lens that cannot run away: the constrained model
    first (centred principal point, square pixels, one radial term), freed only when
    the tags span >= ``min_spread_m`` of the field. Tags on one structure fit a free
    lens perfectly yet extrapolate wildly (2026casnd corner_left). ``corr`` keys may be
    ints or "a6"/"m6"/"r6". Returns (cal, model, spread_m)."""
    from web.field import tag_locator as tl
    from web.field.calibration import _tag_id_of_key
    cal, err, model = None, None, None
    for m in (init_model, "pp_k0"):
        try:
            cal, model = tl.solve_model(corr, image_size, season, m), m
            break
        except CalibrationError as e:
            err = e
    if cal is None:
        raise err or CalibrationError("no constrained model could be solved")
    ids = {_tag_id_of_key(k) for k in corr} - {None}
    spread = tag_spread_m(fm, ids)
    if spread >= min_spread_m:
        cal, freed = free_lens_ladder(cal, corr, image_size, season, fm)
        model = freed or model
    return cal, model, spread


def tag_spread_m(fm, tag_ids) -> float:
    """Largest field-plane (x, y) distance between any two of ``tag_ids`` (metres);
    0 for fewer than two known tags. How much of the field the tags constrain."""
    pts = [np.asarray(fm.tag_translation(t), float)[:2] for t in tag_ids if t in fm.tags]
    if len(pts) < 2:
        return 0.0
    P = np.stack(pts)
    return float(np.max(np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)))


def later_reference_videos(event_key: str, matches, after_key: str, dirs=None,
                           download_dir=None, downloader: Callable = None, limit: int = 3):
    """Yield (match_key, video_path) for matches AFTER ``after_key`` (match order) to
    calibrate a camera on when it moved during the reference match: local footage
    first, then (``downloader`` given) qual matches with a TBA video, downloading
    each only when reached. At most ``limit`` candidates; download failures are
    skipped."""
    dirs = dirs or FOOTAGE_DIRS
    after = match_sort_key(after_key)
    by_key = {m.get("key"): m for m in (matches or []) if m.get("key")}
    keys = sorted((set(by_key) | _local_keys_for_event(event_key, dirs)), key=match_sort_key)
    later = [k for k in keys if match_sort_key(k) > after]
    n = 0
    for mk in later:
        p = local_video_for(mk, dirs)
        if p is not None:
            n += 1
            yield mk, p
            if n >= limit:
                return
    if downloader is None:
        return
    for mk in later:
        m = by_key.get(mk)
        if (local_video_for(mk, dirs) is not None or m is None or not m.get("video_key")
                or match_sort_key(mk)[0] != 0):
            continue
        try:
            path = Path(downloader(m["video_key"], Path(download_dir or DOWNLOAD_DIR) / f"{mk}.mp4"))
        except Exception:
            continue
        n += 1
        yield mk, path
        if n >= limit:
            return


def resolve_reference_video(event_key: str, matches, dirs=None, download_dir=None,
                            downloader: Callable = download_match_video):
    """(match_key, video_path) for the event's reference match, downloading it if no
    local footage exists. Raises AutoCalibError (reason) on any failure."""
    mk, path, dl = pick_reference_match(event_key, matches, dirs)
    if mk is None:
        raise AutoCalibError("no local footage and no qual match with a TBA video "
                             "to download")
    if path is not None:
        return mk, path
    out = Path(download_dir or DOWNLOAD_DIR) / f"{mk}.mp4"
    path = Path(downloader(dl["video_key"], out))
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        raise AutoCalibError(f"downloaded {mk} but OpenCV cannot decode {path.name}")
    return mk, path


# ------------------------------------------------------------------------- detection

def make_detect_fn():
    """AprilTag detection with a detector PRIVATE to the calling thread. The shared
    ``apriltag_detect`` singleton holds non-thread-safe C state, and this runs in a
    background thread that may overlap an inference job's drift check or the
    calibrate UI. Detectors are cached per thread and never freed
    (``tag_locator.thread_detector``: pupil_apriltags' destructor can segfault)."""
    from web.field.tag_locator import thread_detector

    def detect(frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # quad_decimate=1: the default (2) halves the image before finding tag
        # outlines, which erases the ~25 px tags of distant corner cameras
        # (2026casnd corner_right: 0 tags at 2, tags 5/8/9/10 at 1). ~5 ms per
        # corner crop, ~30 ms per main crop.
        return {int(d.tag_id): np.asarray(d.corners, float)
                for d in thread_detector(quad_decimate=1.0).detect(gray)}
    return detect


def aggregate_with_best_frame(video, crop, fm, cfg: AutoCalibConfig, detect_fn):
    """``aggregate_tag_corners`` plus the sampled frame with the most detected KNOWN
    tags (the overlay / manual-correction frame). Returns a dict with corners, diag,
    fps, n_frames, best_frame (crop BGR or None), best_t, best_n."""
    best = {"frame": None, "t": None, "n": -1}

    def on_frame(t, sub, dets):
        n = sum(1 for tid in dets if tid in fm.tags)
        if n > best["n"]:
            best.update(frame=sub.copy(), t=float(t), n=n)

    corners, diag, fps, n_frames = aggregate_tag_corners(
        str(video), tuple(crop), cfg.window[0], cfg.window[1], cfg.stride_sec,
        cfg.mad_px, detect_fn=detect_fn, on_frame=on_frame)
    return {"corners": corners, "diag": diag, "fps": fps, "n_frames": n_frames,
            "best_frame": best["frame"], "best_t": best["t"], "best_n": max(0, best["n"])}


def _window_frame_range(n_frames, fps, t_lo, t_hi):
    lo = max(0, int(t_lo * fps))
    hi = min(n_frames - 1, int(t_hi * fps)) if np.isfinite(t_hi) else n_frames - 1
    if hi <= lo:                       # footage shorter than the window: use it all
        lo, hi = 0, max(0, n_frames - 1)
    return lo, hi


def median_of_frames(frames: list):
    """Per-pixel temporal median of same-sized uint8 frames (stays uint8; for an
    even count it takes the upper middle element)."""
    if not frames:
        return None
    st = np.stack(frames)
    k = len(frames) // 2
    return np.partition(st, k, axis=0)[k]


def median_frame(video, crop, t_lo: float, t_hi: float, n: int = 31,
                 return_stack: bool = False):
    """Temporal median of the camera crop over ``n`` frames evenly spaced in
    [t_lo, t_hi] seconds (clamped to the video). None if nothing could be read.
    ``return_stack``: return (median, frames) — the frames let the tag locator test
    that a candidate is STATIC (bolted to the field) rather than a spectator."""
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if n_frames <= 0 or n <= 0:
        cap.release()
        return (None, []) if return_stack else None
    x, y, w, h = (int(c) for c in crop)
    lo, hi = _window_frame_range(n_frames, fps, t_lo, t_hi)
    idxs = sorted({int(round(lo + (hi - lo) * i / max(1, n - 1))) for i in range(n)})
    frames = []
    try:
        for fidx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if ok and frame is not None:
                sub = frame[y:y + h, x:x + w]
                if not frames or sub.shape == frames[0].shape:
                    frames.append(sub.copy())
    finally:
        cap.release()
    med = median_of_frames(frames)
    return (med, frames) if return_stack else med


def verify_min_tags(cfg: AutoCalibConfig) -> int:
    """cfg.verify_min_tags clamped to [VERIFY_MIN_TAGS_FLOOR, cfg.min_tags]."""
    return max(VERIFY_MIN_TAGS_FLOOR, min(int(cfg.verify_min_tags), int(cfg.min_tags)))


def validate_across_window(cal, video, crop, fm, cfg: AutoCalibConfig, detect_fn):
    """``tag_alignment_error`` on ``cfg.validate_samples`` frames evenly spaced over
    the aggregation window (the match proper, like the job's drift check — not the
    pre-match framing). Returns {best_m, median_m, worst_m, frames, gate_best_m,
    gate_tags, verify_gate_best_m, verify_gate_tags} where the stats use frames with
    >= check_min_tags tags, the gate (verify / pose-resolve decision) uses frames
    with >= min_tags tags, and the verify gate (existing-epoch verification only,
    when no frame reaches min_tags) frames with >= ``verify_min_tags(cfg)`` tags."""
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    x, y, w, h = crop
    lo, hi = _window_frame_range(n_frames, fps, cfg.window[0], cfg.window[1])
    k = max(1, cfg.validate_samples)
    idxs = [int(lo + (hi - lo) * i / (k - 1)) for i in range(k)] if k > 1 else [lo]
    errs, gate_best, gate_n = [], float("inf"), 0
    vmin, vgate_best, vgate_n = verify_min_tags(cfg), float("inf"), 0
    try:
        for fidx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            e, n = tag_alignment_error(cal, detect_fn(frame[y:y + h, x:x + w]), fm)
            if n >= cfg.check_min_tags and np.isfinite(e):
                errs.append(e)
            if n >= cfg.min_tags and e < gate_best:
                gate_best, gate_n = e, n
            if n >= vmin and e < vgate_best:
                vgate_best, vgate_n = e, n
    finally:
        cap.release()
    if not errs:
        return {"best_m": None, "median_m": None, "worst_m": None, "frames": 0,
                "gate_best_m": None, "gate_tags": 0,
                "verify_gate_best_m": None, "verify_gate_tags": 0}
    return {"best_m": round(float(min(errs)), 3),
            "median_m": round(float(np.median(errs)), 3),
            "worst_m": round(float(max(errs)), 3), "frames": len(errs),
            "gate_best_m": None if not np.isfinite(gate_best) else round(float(gate_best), 3),
            "gate_tags": int(gate_n),
            "verify_gate_best_m": (None if not np.isfinite(vgate_best)
                                   else round(float(vgate_best), 3)),
            "verify_gate_tags": int(vgate_n)}


# ---------------------------------------------------------------------- geometry/draw

def _project(cal, p):
    """field point -> (u, v) or None if the camera cannot see it: behind / at the
    camera, past the lens's fold radius (a wide lens maps far off-axis points back
    INTO the image), or not finite (CameraCalibration.project_checked with the frame
    test off — callers test the frame themselves)."""
    try:
        return cal.field_to_image_visible(tuple(np.asarray(p, float)), margin_px=None)
    except Exception:
        return None


def _faces_camera(cal, fm, tid) -> bool:
    """True if tag ``tid``'s face (local +x normal) points toward the camera, i.e. a
    camera could actually decode it. Pose-free (homography) calibrations: True."""
    c = cal.camera_center
    if c is None:
        return True
    from web.field.field_model import _quat_to_matrix
    normal = _quat_to_matrix(fm.tag_quaternion(tid)) @ np.array([1.0, 0.0, 0.0])
    return float(normal @ (np.asarray(c, float) - fm.tag_translation(tid))) > 0


def visible_model_tags(cal, fm, image_size) -> list:
    """Model tags the camera can see under ``cal``: centre visible inside the image
    (CameraCalibration.in_view: in front of the camera, inside the lens fold
    radius, in frame) and face toward the camera. Sorted ids."""
    ids = [t for t in fm.tags if _faces_camera(cal, fm, t)]
    if not ids:
        return []
    try:
        ok = cal.in_view([fm.tag_translation(t) for t in ids],
                         image_size=tuple(image_size))
    except Exception:
        return []
    return sorted(int(t) for t, good in zip(ids, ok) if good)


YELLOW = (0, 255, 255)


def render_overlay(frame, cal, fm, auto_corners: dict, used_ids, masks=(),
                   located: Optional[dict] = None):
    """The review overlay on a copy of the camera crop: masks blacked out, field
    wireframe, aggregated detected corners (green), each used tag's model corners
    reprojected under ``cal`` (cyan), and every visible model tag centre labelled
    with its id — green if used, orange if not (an undecoded tag the lens is
    unverified at). ``located``: {tag_id: (u, v)} for tags found by the locator,
    drawn in yellow and labelled "id*". ``cal`` may be None (detections only)."""
    from web import hud_draw
    img = frame.copy()
    for (mx, my, mw, mh) in (masks or ()):
        img[int(my):int(my) + int(mh), int(mx):int(mx) + int(mw)] = 0
    used = {int(t) for t in used_ids}
    H, W = img.shape[:2]
    if cal is not None:
        try:
            hud_draw.draw_field_wireframe(img, cal, fm)
        except Exception as e:
            print(f"  [auto-calib] wireframe draw failed: {e}")
    for tid, corners in (auto_corners or {}).items():
        pts = np.asarray(corners, float).reshape(-1, 2)
        if np.all(np.isfinite(pts)):
            cv2.polylines(img, [pts.astype(np.int32)], True, GREEN, 2)
    if cal is None:
        return img
    for tid in sorted(used):
        if tid not in fm.tags:
            continue
        proj = [_project(cal, p) for p in fm.tag_corners_3d(tid)]
        if all(pp is not None for pp in proj):
            arr = np.array(proj, float)
            if np.all(np.abs(arr) < 4 * max(W, H)):
                cv2.polylines(img, [arr.astype(np.int32)], True, CYAN, 1)
    located = {int(t): uv for t, uv in (located or {}).items()}

    def label(u, v, text, color):
        cv2.putText(img, text, (int(u) + 6, int(v) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (int(u) + 6, int(v) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    for tid in visible_model_tags(cal, fm, (W, H)):
        if tid in located:
            continue
        u, v = _project(cal, fm.tag_translation(tid))
        color = GREEN if tid in used else ORANGE
        cv2.circle(img, (int(u), int(v)), 5, color, -1)
        label(u, v, str(tid), color)
    for tid, (lu, lv) in located.items():
        cv2.drawMarker(img, (int(lu), int(lv)), YELLOW, cv2.MARKER_TILTED_CROSS, 10, 2)
        pr = _project(cal, fm.tag_translation(tid)) if tid in fm.tags else None
        if pr is not None:
            cv2.circle(img, (int(pr[0]), int(pr[1])), 4, YELLOW, 1)
        label(lu, lv, f"{tid}*", YELLOW)
    return img


def encode_jpeg(img, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise AutoCalibError("jpeg encode failed")
    return buf.tobytes()


# --------------------------------------------------------------------------- records

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def new_record(status: str, reason: str = "", match_key=None, **extra) -> dict:
    """A record in the spec shape with defaults filled in."""
    rec = {"status": status, "method": None, "reason": reason,
           "match_key": match_key, "timestamp": None, "calibration": None,
           "epoch": None, "metrics": {}, "per_tag": {}, "auto_tags": {},
           "preview": None, "created_at": _now(), "resolved_at": None,
           "resolved_version": None}
    rec.update(extra)
    return rec


def _finite(x, nd):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _metrics(n_tags, cal, val, unused, center_shift=None, rot_deg=None) -> dict:
    return {"n_tags": int(n_tags),
            "rms_px": None if cal is None else round(float(cal.rms_error), 2),
            "val_best_m": val.get("best_m") if val else None,
            "val_median_m": val.get("median_m") if val else None,
            "val_worst_m": val.get("worst_m") if val else None,
            "val_frames": val.get("frames", 0) if val else 0,
            "val_gate_best_m": val.get("gate_best_m") if val else None,
            "val_gate_tags": val.get("gate_tags", 0) if val else 0,
            "val_verify_gate_best_m": val.get("verify_gate_best_m") if val else None,
            "val_verify_gate_tags": val.get("verify_gate_tags", 0) if val else 0,
            "center_shift_m": _finite(center_shift, 3),
            "rotation_delta_deg": _finite(rot_deg, 2),
            "unused_visible_tags": list(unused or [])}


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def fold_note(cal, corr: dict, fm=None, located_ids=(), lens_fixed: bool = False):
    """(fold_ratio | None, note | None) for an auto record: calibration.fold_conditioning
    over the solve's points (``corr`` + the centres of ``located_ids``, needs ``fm``)
    and, at >= FOLD_RATIO_WARN, calibration.fold_warning's text. Informational only:
    the validation gate decides the status."""
    from web.field.calibration import fold_conditioning, fold_warning
    pts = dict(corr or {})
    if fm is not None:
        for tid in located_ids or ():
            tid = int(tid)
            if tid in fm.tags and tid not in pts and f"m{tid}" not in pts:
                pts[f"m{tid}"] = (None, fm.tag_corners_3d(tid).mean(axis=0).reshape(1, 3))
    cond = fold_conditioning(cal, {str(k) if not isinstance(k, str) else k: v
                                   for k, v in pts.items()})
    if cond is None:
        return None, None
    return cond.to_json()["ratio"], fold_warning(cond, lens_fixed=lens_fixed)


def median_decodes(median, detect_fn, roi_detect_fn=None, scales=(2, 3)) -> dict:
    """Decode tags on the temporal-median frame: the normal detector, then the
    no-decimation ROI detector on 2x / 3x upscaled copies — small or oblique tags
    (e.g. a steep overhead view: 1 tag at 1x, 4 at 2x on 2026utwv qm1) only decode
    there. First hit per tag wins; corners in median-frame px."""
    out = {int(t): np.asarray(c, float) for t, c in detect_fn(median).items()}
    if roi_detect_fn is None:
        return out
    for k in scales:
        up = cv2.resize(median, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        for t, c in roi_detect_fn(up).items():
            out.setdefault(int(t), np.asarray(c, float) / k)
    return out


def _grow_with_locator(cal, how, img, fm, corners, image_size, cfg, roi_detect_fn, judge,
                       base, extra, lens=None, stack=None, max_model=None):
    """Run the undecoded-tag locator; adopt its calibration when it located anything.
    Fills base["auto_tags"] (ROI decodes, 4 corners) / base["manual_tags"] (centre
    points) and extra["located"/"candidates"/"notes"]. Returns (cal, description).
    ``max_model``: cap the locator's model ladder ("pose" keeps ``lens`` fixed)."""
    from web.field import tag_locator as tl
    lcfg = tl.LocatorConfig(init_model="pose" if lens is not None else cfg.locate_init_model,
                            max_model=max_model,
                            jev_verify=cfg.jev_verify, jev_min_p=cfg.jev_min_p)
    try:
        res = tl.locate_undecoded(img, fm, corners, image_size, cfg.field_season, lcfg,
                                  detect_fn=roi_detect_fn, judge=judge, lens=lens,
                                  stack=stack)
    except Exception as e:
        extra["notes"].append(f"tag locator failed: {type(e).__name__}: {e}")
        return cal, how
    extra["notes"].extend(res.notes)
    extra["candidates"] = res.candidates
    if res.calibration is None or not res.located:
        if res.calibration is not None:
            extra["notes"].append("locator found no undecoded tags")
        return cal, how
    extra["located"] = res.located
    for key, (img_pts, _obj) in res.corr.items():
        tid = int(key[1:])
        if key.startswith("r"):
            base["auto_tags"][str(tid)] = np.asarray(img_pts, float).round(2).tolist()
        elif key.startswith("m"):
            u, v = np.asarray(img_pts, float).reshape(-1, 2)[0]
            base["manual_tags"].append({"id": tid, "u": round(float(u), 2),
                                        "v": round(float(v), 2)})
    n_roi = sum(1 for d in res.located if d["method"] == "roi_decode")
    if lens is not None:                 # keep the epoch's field season / crop semantics
        res.calibration.image_size = lens.image_size
    return res.calibration, (f"{how} + {len(res.located)} located "
                             f"({n_roi} ROI-decoded, {len(res.located) - n_roi} quad), "
                             f"model {res.model}")


def _borrowed_lens_solve(own: AutoCalibResult, camera, lenders, corr, corners, image_size,
                        fm, cfg, background, loc_stack, roi_detect_fn, judge, base, extra,
                        validate, finish) -> AutoCalibResult:
    """``run_camera``'s fallback after ``camera``'s own full solve failed (``own``):
    for each sibling lender (``lens_borrow.LensLender``) fix its lens, rescaled to
    this crop, and solve only the pose — grown by the locator with the ladder capped
    at "pose" (the lens is another camera's, located points must not refit it). The
    normal validation gate decides: the first lender that validates is "ready";
    otherwise the first borrowed candidate comes back "failed" for review. When no
    borrowed pose can be solved at all, ``own`` comes back with the reasons added."""
    from web.field import lens_borrow as lb
    tried = [l.camera for l in lenders if lb.borrow_rule_error(camera, l.camera) is None]
    own_reason = own.record.get("reason", "")
    if not tried:
        return own
    own.record["lens_lenders_tried"] = tried
    if len(corr) < lb.MIN_BORROW_TAGS:
        own.record["reason"] = (f"{own_reason}; a borrowed lens ({', '.join(tried)}) needs "
                                f">= {lb.MIN_BORROW_TAGS} tags for the pose")
        return own
    first, failures = None, []
    for lender in lenders:
        if lender.camera not in tried:
            continue
        # every attempt starts from the decoded tags only (the own attempt's locator
        # may have added located tags to the record)
        base["auto_tags"] = {str(int(t)): np.asarray(c, float).round(2).tolist()
                             for t, c in corners.items()}
        base["manual_tags"] = []
        extra.clear()
        extra.update(located=[], candidates=[], notes=[])
        try:
            lens = lb.transfer_lens(lender.calibration, image_size)
            cal = lb.solve_pose_with_lens(corr, image_size, cfg.field_season, lens)
        except CalibrationError as e:
            failures.append(f"{lender.describe()}: {e}")
            continue
        how = f"pose from {len(corr)} tags"
        if cfg.locate_undecoded and background is not None:
            cal, how = _grow_with_locator(cal, how, background, fm, corners, image_size, cfg,
                                          roi_detect_fn, judge, base, extra, lens=lens,
                                          stack=loc_stack, max_model="pose")
        val = validate(cal)
        gate = val["gate_best_m"]
        lead = (f"lens borrowed from {lender.describe()} (fx {lens.K[0, 0]:.0f} px, k1 "
                f"{float(np.asarray(lens.D).reshape(-1)[0]):.3f}): {how} "
                f"(rms {cal.rms_error:.2f} px)")
        if gate is not None and gate < cfg.drift_max_m:
            status = "ready"
            reason = (f"{lead}; validation best {_fmt(val['best_m'])} / median "
                      f"{_fmt(val['median_m'])} / worst {_fmt(val['worst_m'])} m over "
                      f"{val['frames']} frames — check the overlay, then confirm")
        else:
            status = "failed"
            reason = (f"{lead} does not validate: best {_fmt(gate)} m on >= "
                      f"{cfg.min_tags}-tag frames vs the {cfg.drift_max_m:.2f} m gate — "
                      f"review the borrowed-lens candidate or correct manually")
        res = finish(status, "full_solve", f"{reason} [own lens: {own_reason}]", cal, val, cal,
                     lens_fixed=True)
        res.record.update(lender.source_fields(), lens_lenders_tried=tried,
                          own_lens_reason=own_reason)
        if res.record["status"] == "ready":
            return res
        first = first or res
    if first is not None:
        if failures:
            first.record["reason"] += " [" + "; ".join(failures) + "]"
        return first
    own.record["reason"] = (f"{own_reason}; a borrowed lens failed too: "
                            + "; ".join(failures))
    return own


@dataclass
class Prep:
    """The expensive, attempt-independent input stage of ``run_camera`` for one
    (video, crop, window): the multi-frame tag aggregate (``aggregate_with_best_frame``)
    and the temporal median with its decodes. Several solve attempts on the same
    footage (``resolve_moved_camera``, the per-match corner step) share one."""
    agg: dict
    median: Optional[np.ndarray]
    stack: Optional[list]
    med_dec: dict                     # median-frame decodes of KNOWN tags
    crop: tuple
    window: tuple


def prepare_inputs(video, crop, fm, cfg: Optional[AutoCalibConfig] = None, detect_fn=None,
                   roi_detect_fn=None) -> Prep:
    """``run_camera``'s input stage (see ``Prep``). Raises AutoCalibError when the
    video yields no frames."""
    cfg = cfg or AutoCalibConfig()
    detect_fn = detect_fn or make_detect_fn()
    if roi_detect_fn is None:
        from web.field.tag_locator import make_roi_detect_fn
        roi_detect_fn = make_roi_detect_fn()
    crop = tuple(int(c) for c in crop)
    agg = aggregate_with_best_frame(video, crop, fm, cfg, detect_fn)
    if agg["n_frames"] <= 0:
        raise AutoCalibError(f"cannot read frames from {Path(str(video)).name}")
    median = None
    stack = None
    med_dec = {}
    if cfg.median_frames > 0:
        mf = median_frame(video, crop, cfg.window[0], cfg.window[1],
                          cfg.median_frames, return_stack=True)
        median, stack = mf if isinstance(mf, tuple) else (mf, None)
    if median is not None:
        med_dec = {t: c for t, c in median_decodes(median, detect_fn, roi_detect_fn).items()
                   if t in fm.tags}
    return Prep(agg=agg, median=median, stack=stack, med_dec=med_dec, crop=crop,
                window=tuple(cfg.window))


def low_support_tags(diag: dict, min_seen: int = 5, frac: float = 0.05) -> list:
    """Aggregated tags seen in too few sampled frames to trust next to the rest:
    n_seen < max(min_seen, frac * the best-seen tag's n_seen). ``diag`` is the
    aggregate's {tag_id: (n_inliers, n_seen, std_px)}. A bogus decode (a tag id read
    off texture / a partially hidden tag) shows up in a handful of frames while the
    real tags of a static camera show in most of them (2026hop qm45 main: tags 1, 2,
    11 in 3 of ~166 frames wrecked the full solve). Median-only tags are not in
    ``diag`` and are never flagged."""
    seen = {int(t): int(d[1]) for t, d in (diag or {}).items()}
    if not seen:
        return []
    thr = max(float(min_seen), float(frac) * max(seen.values()))
    return sorted(t for t, n in seen.items() if n < thr)


_KEYPOINT_DETECTOR_CACHE: dict = {}


def _get_keypoint_detector(model_path: Optional[str] = None, field_season: str = DEFAULT_LAYOUT):
    """Lazily load and cache FieldKeypointDetector for ``field_season`` when checkpoint exists.

    Automatically resolves ``data/teacher/models/field_keypoints_<year>.pt`` (e.g.
    ``field_keypoints_2026.pt``, ``field_keypoints_2027.pt``) unless ``model_path`` overrides it.
    """
    if model_path:
        p = Path(model_path)
    else:
        year = str(field_season)[:4]
        if not year.isdigit():
            return None
        p = PROJECT_ROOT / "data" / "teacher" / "models" / f"field_keypoints_{year}.pt"
    if not p.is_file():
        return None
    key = str(p.resolve())
    if key not in _KEYPOINT_DETECTOR_CACHE:
        from web.students.field_keypoints import FieldKeypointDetector
        _KEYPOINT_DETECTOR_CACHE[key] = FieldKeypointDetector(p)
    return _KEYPOINT_DETECTOR_CACHE[key]


def _keypoint_full_solve(background, corners, image_size, cfg, extra, validate, finish):
    """Fallback full-solve using FieldKeypointDetector when AprilTags are too few or clustered."""
    if not cfg.keypoint_fallback or background is None:
        return None
    det = _get_keypoint_detector(cfg.keypoint_model_path, cfg.field_season)
    if det is None:
        return None
    from web.field.keypoint_calib import solve_calibration_from_keypoints
    from web.field.keypoints_2026 import keypoints_for_season
    try:
        pred = det.predict(background)
        kres = solve_calibration_from_keypoints(
            pred.uv, pred.vis_prob, image_size,
            decoded_tags=corners or None,
            field_season=cfg.field_season,
        )
    except Exception as e:
        extra["notes"].append(f"keypoint fallback error: {type(e).__name__}: {e}")
        return None
    if kres.calibration is None or kres.n_inliers < cfg.keypoint_min_inliers:
        extra["notes"].append(
            f"keypoint fallback insufficient ({kres.n_inliers} inliers < {cfg.keypoint_min_inliers})"
        )
        return None
    # Require genuine visual neural landmarks (not just decoded tag corners) AND full-field 3D spread
    neural_names = [n for n in kres.inlier_names if not n.startswith("dec_tag_")]
    if len(neural_names) < 6:
        extra["notes"].append(
            f"keypoint fallback had too few visual landmarks ({len(neural_names)} < 6)"
        )
        return None
    kp_by_name = {kp.name: np.array(kp.xyz, dtype=float) for kp in keypoints_for_season(cfg.field_season)}
    inlier_3d = [kp_by_name[n] for n in neural_names if n in kp_by_name]
    if len(inlier_3d) >= 2:
        pts_arr = np.stack(inlier_3d, axis=0)
        diffs = pts_arr[:, None, :] - pts_arr[None, :, :]
        kp_spread = float(np.sqrt(np.sum(diffs * diffs, axis=-1)).max())
        if kp_spread < cfg.min_full_solve_spread_m:
            extra["notes"].append(
                f"keypoint fallback spread too narrow ({kp_spread:.1f} m < {cfg.min_full_solve_spread_m:.1f} m)"
            )
            return None
    cal = kres.calibration
    how = (f"field-keypoint solve ({len(neural_names)} visual landmarks"
           + (f" + {len(corners)} decoded tags" if corners else ", 0 decoded tags")
           + f", model {kres.model}, rms {kres.rms_px:.2f} px)")
    val = validate(cal)
    gate = val.get("gate_best_m")
    vgate = val.get("verify_gate_best_m")
    # If decoded tags exist and disagree badly with the keypoint solve, flag as failed for manual review
    check_m = gate if gate is not None else vgate
    if check_m is not None and check_m >= cfg.drift_max_m:
        return finish("failed", "keypoint_solve",
                      f"{how} disagrees with decoded tags ({check_m:.2f} m vs {cfg.drift_max_m:.2f} m gate) — "
                      f"review overlay or calibrate manually",
                      cal, val, cal)
    return finish("ready", "keypoint_solve",
                  f"{how} — check the overlay, then confirm",
                  cal, val, cal)


def run_camera(video, match_key: str, camera: str, crop, fm, versions,
               cfg: Optional[AutoCalibConfig] = None, detect_fn=None,
               masks=(), judge=None, roi_detect_fn=None,
               force_resolve: bool = False, lenders=(), prep: Optional[Prep] = None,
               exclude_tags=(), lens_max_model: Optional[str] = None) -> AutoCalibResult:
    """Auto-calibrate ONE camera from ONE reference match. Pure w.r.t. persistence:
    returns the record (status ready / verified / failed), the candidate calibration
    (or None) and the overlay image (camera crop, or None if no frame was read).

    ``versions``: this camera's existing versions (``store.load_versions``). Empty ->
    full solve; else verify the epoch covering ``match_key`` and, if it drifted,
    re-solve the pose against its lens. ``masks`` are crop-local rects blacked out
    in the overlay only. ``judge``: Jev tag-kind judge for the locator
    (``tag_locator.make_jev_judge``); None with ``cfg.jev_verify`` -> only ROI
    decodes are located. ``force_resolve``: with versions, skip the "verified"
    shortcut and always re-solve the pose from this footage (the caller already
    decided the epoch does not hold, e.g. the per-match corner step).

    ``lenders`` (``lens_borrow.LensLender``, sibling corner cameras): when a corner
    camera's own full solve FAILS (too few tags for its own lens, tags on one
    structure, or the validation / plausibility gates), retry with each lender's
    lens fixed and only the pose solved (``_borrowed_lens_solve``). A camera that
    solves on its own never looks at them; "main" never borrows.

    ``prep``: a ``prepare_inputs`` result for this video / crop / window (computed
    here when None). ``exclude_tags``: tag ids dropped from the aggregate and never
    re-added from the median decodes (nor used by the median-frame validation
    fallback) — e.g. ``low_support_tags``."""
    cfg = cfg or AutoCalibConfig()
    detect_fn = detect_fn or make_detect_fn()
    if roi_detect_fn is None:
        from web.field.tag_locator import make_roi_detect_fn
        roi_detect_fn = make_roi_detect_fn()
    crop = tuple(int(c) for c in crop)
    image_size = (crop[2], crop[3])

    if prep is None:
        prep = prepare_inputs(video, crop, fm, cfg, detect_fn, roi_detect_fn)
    elif tuple(prep.crop) != crop:
        raise ValueError(f"prep was computed for crop {prep.crop}, not {crop}")
    excl = {int(t) for t in (exclude_tags or ())}
    agg = prep.agg
    corners = {tid: c for tid, c in agg["corners"].items()
               if tid in fm.tags and tid not in excl}
    per_tag = {str(int(t)): {"inliers": int(d[0]), "seen": int(d[1]),
                             "std_px": round(float(d[2]), 2)}
               for t, d in agg["diag"].items() if t in fm.tags}
    for t in excl:
        if str(t) in per_tag:
            per_tag[str(t)]["excluded"] = True
    # Temporal median of the crop: robots/balls blocking a tag vanish. A tag decoded
    # ONLY there joins the set (the multi-frame aggregate wins when both have it).
    median, stack = prep.median, prep.stack
    med_dec = {t: c for t, c in prep.med_dec.items() if t not in excl}
    if median is not None:
        for tid, c in med_dec.items():
            if tid in fm.tags and tid not in corners:
                corners[tid] = np.asarray(c, float)
                per_tag[str(int(tid))] = {"inliers": 0, "seen": 0, "std_px": None,
                                          "source": "median"}
    background = median if median is not None else agg["best_frame"]
    loc_stack = stack if median is not None else None
    corr = {tid: (c, fm.tag_corners_3d(tid)) for tid, c in corners.items()}
    base = dict(
        match_key=match_key,
        timestamp=None if agg["best_t"] is None else round(agg["best_t"], 1),
        per_tag=per_tag, manual_tags=[],
        auto_tags={str(int(t)): np.asarray(c, float).round(2).tolist()
                   for t, c in corners.items()})
    if excl:
        base["excluded_tags"] = sorted(excl)
    extra = {"located": [], "candidates": [], "notes": []}

    def validate(c):
        """Per-frame validation; when no single frame shows >= min_tags tags (steep
        or distant views decode few tags per frame) fall back to the median frame's
        decodes, flagged with val["source"] = "median"."""
        v = validate_across_window(c, video, crop, fm, cfg, detect_fn)
        if v["gate_best_m"] is None and len(med_dec) >= cfg.min_tags:
            e, n = tag_alignment_error(c, med_dec, fm)
            if n >= cfg.min_tags and np.isfinite(e):
                v.update(gate_best_m=round(float(e), 3), gate_tags=int(n), source="median",
                         best_m=v["best_m"] if v["best_m"] is not None else round(float(e), 3))
        vmin = verify_min_tags(cfg)
        if (v["gate_best_m"] is None and v.get("verify_gate_best_m") is None
                and len(med_dec) >= vmin):
            e, n = tag_alignment_error(c, med_dec, fm)
            if n >= vmin and np.isfinite(e):
                v.update(verify_gate_best_m=round(float(e), 3), verify_gate_tags=int(n),
                         verify_source="median",
                         best_m=v["best_m"] if v["best_m"] is not None else round(float(e), 3))
        return v

    def finish(status, method, reason, cal, val, overlay_cal, epoch=None,
               center_shift=None, rot_deg=None, lens_fixed=None):
        # Hard gate before anything can be confirmed / adopted / trusted: a mirrored,
        # upside-down or behind-the-camera pose never comes out ready or verified.
        gate_cal = cal if cal is not None else overlay_cal
        if status in ("ready", "verified") and gate_cal is not None and corr:
            why = check_solve_plausible(gate_cal, corr, cfg.field_season)
            if why is not None:
                status = "failed"
                reason = (f"{reason}; REJECTED: physically implausible pose ({why}) — "
                          f"calibrate manually")
        located = {d["id"]: (d["u"], d["v"]) for d in extra["located"]}
        have = set(corr) | set(located)
        unused = []
        if overlay_cal is not None:
            unused = [t for t in visible_model_tags(overlay_cal, fm, image_size)
                      if t not in have]
        metrics = _metrics(len(corr), cal if cal is not None else overlay_cal,
                           val, unused, center_shift, rot_deg)
        metrics["located_tags"] = [{k: d[k] for k in ("id", "method", "jev_p", "residual_px")}
                                   for d in extra["located"]]
        # Fold conditioning of the solve (a note only; validation decides the status).
        # The lens is fixed in a pose re-solve / verify and when borrowed.
        fixed = (method != "full_solve") if lens_fixed is None else lens_fixed
        ratio, fnote = fold_note(gate_cal, corr, fm, [d["id"] for d in extra["located"]],
                                 lens_fixed=fixed)
        metrics["fold_ratio"] = ratio
        if fnote:
            reason = f"{reason} [{fnote}]"
        if val and val.get("source") == "median":
            metrics["val_source"] = "median"
            reason = reason + " [validated on the median frame: no single frame shows "\
                              f"{cfg.min_tags}+ tags]"
        if extra["notes"]:
            reason = reason + " [" + "; ".join(extra["notes"]) + "]"
        rec = new_record(status, reason, method=method, epoch=epoch,
                         calibration=None if cal is None else cal.to_json(),
                         metrics=metrics, **base)
        # What the overlay draws: the existing epoch (verify, or a pose re-solve that
        # never produced a candidate) or this run's candidate. "Confirm good" keeps
        # the EPOCH, so the page says when the overlay is not showing it.
        rec["overlay_of"] = (None if overlay_cal is None
                             else "candidate" if cal is not None
                             else "epoch" if epoch is not None else None)
        overlay = None
        if background is not None:
            overlay = render_overlay(background, overlay_cal, fm, corners,
                                     sorted(have), masks, located=located)
        return AutoCalibResult(record=rec, calibration=cal, overlay=overlay,
                               median=median, candidates=extra["candidates"])

    # ---- no calibration for this camera yet: full solve -------------------------
    def own_full_solve():
        if len(corr) < cfg.min_tags:
            kp_res = _keypoint_full_solve(background, corners, image_size, cfg, extra, validate, finish)
            if kp_res is not None:
                return kp_res
            return finish("failed", "full_solve",
                          f"only {len(corr)} known tags found across {match_key} "
                          f"(need >= {cfg.min_tags}) — calibrate manually",
                          None, None, None)
        # Start from the CONSTRAINED lens model (the locator's best extrapolator), not
        # a fully free one: if the locator then finds nothing, the free model would
        # be kept — perfect on a tight cluster of tags, wild everywhere else.
        from web.field import tag_locator as tl
        cal, err = None, None
        for model in (cfg.locate_init_model, "pp_k0"):
            try:
                cal = tl.solve_model(corr, image_size, cfg.field_season, model)
                break
            except CalibrationError as e:
                err = e
        if cal is None:
            return finish("failed", "full_solve", f"full solve failed: {err}",
                          None, None, None)
        how = f"full solve from {len(corr)} tags"
        if cfg.locate_undecoded and background is not None:
            cal, how = _grow_with_locator(cal, how, background, fm, corners, image_size,
                                          cfg, roi_detect_fn, judge, base, extra,
                                          stack=loc_stack)
        used = set(int(t) for t in corr) | {int(d["id"]) for d in extra.get("located") or []}
        spread = tag_spread_m(fm, used)
        if not extra.get("located") and spread >= cfg.min_full_solve_spread_m:
            # The locator adds nothing but the decoded tags themselves are numerous and
            # spread: free the lens as the locator would (k1, then full), keeping a
            # freer model only if it fits clearly better without distortion fold-back.
            cal, freed = free_lens_ladder(cal, corr, image_size, cfg.field_season, fm)
            if freed:
                how = f"{how}, model {freed}"
        extra["notes"].append(f"tags span {spread:.1f} m of the field")
        if spread < cfg.min_full_solve_spread_m:
            kp_res = _keypoint_full_solve(background, corners, image_size, cfg, extra, validate, finish)
            if kp_res is not None and kp_res.record["status"] == "ready":
                return kp_res
            val = validate(cal)
            return finish("failed", "full_solve",
                          f"{how}: the tags only span {spread:.1f} m of the field (one "
                          f"structure) — that can't determine the lens (needs >= "
                          f"{cfg.min_full_solve_spread_m:.1f} m); correct manually by "
                          f"clicking a few far tags",
                          cal, val, cal)
        val = validate(cal)
        gate = val["gate_best_m"]
        if gate is None or gate >= cfg.drift_max_m:
            # Confirming this would only fail the job's drift check — leave it for
            # manual correction, but keep the candidate + overlay for inspection.
            return finish("failed", "full_solve",
                          f"{how} (rms {cal.rms_error:.2f} px) does not validate: best "
                          f"{_fmt(gate)} m on >= {cfg.min_tags}-tag frames vs the "
                          f"{cfg.drift_max_m:.2f} m gate — correct manually",
                          cal, val, cal)
        return finish("ready", "full_solve",
                      f"{how} (rms {cal.rms_error:.2f} px); "
                      f"validation best {_fmt(val['best_m'])} / median "
                      f"{_fmt(val['median_m'])} / worst {_fmt(val['worst_m'])} m over "
                      f"{val['frames']} frames — check the overlay, then confirm",
                      cal, val, cal)

    if not versions:
        res = own_full_solve()
        if res.record["status"] == "failed" and lenders and camera != "main":
            res = _borrowed_lens_solve(res, camera, lenders, corr, corners, image_size, fm,
                                       cfg, background, loc_stack, roi_detect_fn, judge,
                                       base, extra, validate, finish)
        return res

    # ---- existing epoch: verify, then pose re-solve if it drifted ---------------
    epoch = select_epoch(versions, match_key)
    ecal = epoch["calibration"]
    vid = epoch["version_id"]
    val = validate(ecal)
    gate = val["gate_best_m"]
    if (not force_resolve and gate is not None and gate < cfg.drift_max_m
            and val["gate_tags"] >= cfg.min_tags):
        return finish("verified", "verify",
                      f"epoch {vid} still aligns on {match_key}: best {gate:.2f} m over "
                      f"{val['gate_tags']} tags (gate {cfg.drift_max_m:.2f} m)",
                      None, val, ecal, epoch=vid)
    # No frame shows min_tags known tags (a corner that only ever decodes the
    # hub-front pair): VERIFYING the existing epoch — nothing new is solved — may use
    # frames with verify_min_tags (>= 2) tags, under the same gate. A frame that
    # does show min_tags always decides (stronger evidence wins), and one tag never
    # verifies. Solving a new pose / lens below keeps its min_tags requirement.
    vgate = val.get("verify_gate_best_m")
    weak_only = gate is None and vgate is not None
    if not force_resolve and weak_only and vgate < cfg.drift_max_m:
        src = " (median frame)" if val.get("verify_source") == "median" else ""
        return finish("verified", "verify",
                      f"existing calibration verified on {val['verify_gate_tags']} tags: "
                      f"epoch {vid} aligns on {match_key}{src}: best {vgate:.2f} m "
                      f"(gate {cfg.drift_max_m:.2f} m); no sampled frame showed >= "
                      f"{cfg.min_tags} known tags, so this is weaker evidence than a "
                      f"{cfg.min_tags}-tag check",
                      None, val, ecal, epoch=vid)
    if weak_only and vgate >= cfg.drift_max_m:
        drift_txt = (f"epoch {vid} misaligned on {match_key} (best {vgate:.2f} m on "
                     f"{val['verify_gate_tags']}-tag frames; no frame showed >= "
                     f"{cfg.min_tags} known tags)")
    elif gate is None:
        drift_txt = (f"could not verify epoch {vid} on {match_key} (no sampled frame "
                     f"showed >= {cfg.min_tags} known tags)")
    else:
        drift_txt = (f"epoch {vid} misaligned on {match_key} (best {gate:.2f} m on "
                     f">= {cfg.min_tags}-tag frames)")
    if ecal.K is None or ecal.mode not in ("camera", "pinhole"):
        return finish("failed", "pose_resolve",
                      f"{drift_txt}; its mode '{ecal.mode}' has no lens to re-solve "
                      f"the pose against — calibrate manually", None, val, ecal, epoch=vid)
    if len(corr) < cfg.min_tags:
        return finish("failed", "pose_resolve",
                      f"{drift_txt}; only {len(corr)} known tags found (need >= "
                      f"{cfg.min_tags}) — calibrate manually", None, val, ecal, epoch=vid)
    try:
        cand = resolve_pose(corr, ecal)
    except CalibrationError as e:
        return finish("failed", "pose_resolve", f"{drift_txt}; pose solve failed: {e}",
                      None, val, ecal, epoch=vid)
    how = ""
    if cfg.locate_undecoded and background is not None and ecal.mode == "pinhole":
        # Few decoded tags (often one structure) condition a pose badly: grow it
        # outward from the epoch's lens ("pose" -> "f_lens" -> ... ladder).
        # ``lens_max_model`` caps that ladder ("pose": the epoch's lens stays fixed).
        cand, how = _grow_with_locator(cand, "", background, fm, corners, image_size, cfg,
                                       roi_detect_fn, judge, base, extra, lens=ecal,
                                       stack=loc_stack, max_model=lens_max_model)
        how = f" [{how.strip(' +')}]" if how else ""
    cval = validate(cand)
    pcfg = PoseFixConfig(min_tags=cfg.min_tags, drift_max_m=cfg.drift_max_m,
                         max_center_shift_m=cfg.max_center_shift_m)
    best = cval["gate_best_m"] if cval["gate_best_m"] is not None else float("inf")
    verdict = evaluate_fix(ecal, cand, best, cval["gate_tags"], pcfg)
    status = "ready" if verdict.passed else "failed"
    reason = f"{drift_txt}; {verdict.reason}{how}"
    if not verdict.passed:
        reason += " — calibrate manually"
    return finish(status, "pose_resolve", reason, cand, cval, cand, epoch=vid,
                  center_shift=verdict.center_shift_m, rot_deg=verdict.rotation_delta_deg)


# ------------------------------------------------- moved camera (job start)

MOVED_METHOD_LABELS = {"pose_resolve": "pose re-solve against the epoch's lens",
                       "full_solve": "fresh full solve"}


def _low_support_note(tags, diag) -> str:
    seen = {int(t): int(d[1]) for t, d in (diag or {}).items()}
    top = max(seen.values()) if seen else 0
    return "ignored low-support decodes: " + ", ".join(
        f"tag {t} ({seen.get(int(t), 0)}/{top} frames)" for t in tags)


def resolve_moved_camera(video, match_key: str, camera: str, crop, fm, versions,
                         cfg: Optional[AutoCalibConfig] = None, *, detect_fn=None,
                         masks=(), judge=None, roi_detect_fn=None, lenders=(),
                         prep: Optional[Prep] = None) -> AutoCalibResult:
    """Calibrate a camera that MOVED before ``match_key`` from this match's footage
    alone (job start: the covering epoch failed the drift check). The inputs are
    prepared ONCE, then, stopping at the first attempt whose record is "ready":

      1. pose re-solve against the covering epoch's lens (skipped without versions)
         — a re-aim / small nudge. First with that lens HELD (the locator may only
         refine the pose), then with the locator free to refit it: located tags
         usually sit on one or two structures in a band of the image, and a k1+k2
         lens fitted to them validates on those same tags yet folds at the image
         edges (2026hop qm45 live: k2 +0.55, towers / field corners way off);
      2. fresh full solve (lens + pose; ``lenders`` for corner cameras) — a re-placed
         or re-zoomed camera;
      3. only when ``low_support_tags`` flags aggregate tags and >= ``cfg.min_tags``
         tags remain: 1 and 2 again without them (a few bogus decodes wreck a solve).

    run_camera's own gates (validation vs ``cfg.drift_max_m``, plausibility, tag
    spread, pose-shift bound) decide "ready". Returns the ready result, else the
    most informative failure (the last full solve that produced a candidate). Its
    record carries ``attempts`` [{method, status, reason, excluded_tags}]."""
    cfg = cfg or AutoCalibConfig()
    detect_fn = detect_fn or make_detect_fn()
    if roi_detect_fn is None:
        from web.field.tag_locator import make_roi_detect_fn
        roi_detect_fn = make_roi_detect_fn()
    crop = tuple(int(c) for c in crop)
    if prep is None:
        prep = prepare_inputs(video, crop, fm, cfg, detect_fn, roi_detect_fn)
    diag = {int(t): d for t, d in prep.agg["diag"].items() if t in fm.tags}
    known = {int(t) for t in prep.agg["corners"] if t in fm.tags} | {
        int(t) for t in prep.med_dec}
    def stage(excl):
        # least lens freedom first: held epoch lens, then the locator's free ladder
        pose = ([("pose_resolve", excl, "pose"), ("pose_resolve", excl, None)]
                if versions else [])
        return pose + [("full_solve", excl, None)]

    plan = stage(())
    low = low_support_tags(diag)
    if low and len(known - set(low)) >= cfg.min_tags:
        plan += stage(tuple(low))
    attempts, results = [], []
    for method, excl, cap in plan:
        try:
            if method == "pose_resolve":
                r = run_camera(video, match_key, camera, crop, fm, versions, cfg=cfg,
                               detect_fn=detect_fn, masks=masks, judge=judge,
                               roi_detect_fn=roi_detect_fn, force_resolve=True,
                               prep=prep, exclude_tags=excl, lens_max_model=cap)
            else:
                r = run_camera(video, match_key, camera, crop, fm, [], cfg=cfg,
                               detect_fn=detect_fn, masks=masks, judge=judge,
                               roi_detect_fn=roi_detect_fn, lenders=lenders,
                               prep=prep, exclude_tags=excl)
        except Exception as e:           # one attempt failing never ends the search
            r = AutoCalibResult(record=new_record(
                "failed", f"{MOVED_METHOD_LABELS[method]} errored: {type(e).__name__}: {e}",
                match_key=match_key, method=method), calibration=None, overlay=None,
                median=prep.median)
        attempts.append({"method": method, "status": r.record.get("status"),
                         "reason": r.record.get("reason", ""),
                         "excluded_tags": [int(t) for t in excl],
                         "lens": ("held" if cap == "pose" else "free")
                         if method == "pose_resolve" else "solved"})
        results.append((method, excl, r))
        if r.record.get("status") == "ready":
            break
    method, excl, res = results[-1]
    if res.record.get("status") != "ready":
        full = [x for x in results if x[0] == "full_solve"]
        with_cand = [x for x in full if x[2].calibration is not None]
        method, excl, res = (with_cand or full or results)[-1]
    rec = res.record
    rec["attempts"] = attempts
    rec["moved_attempt"] = method
    note = _low_support_note(excl, diag) if excl else ""
    if note:
        rec["reason"] = f"{rec.get('reason', '')} [{note}]"
    if rec.get("status") != "ready":
        tried = "; ".join(
            f"{MOVED_METHOD_LABELS[a['method']]}"
            f"{' (lens ' + a['lens'] + ')' if a.get('lens') in ('held', 'free') else ''}"
            f"{' without tags ' + ','.join(map(str, a['excluded_tags'])) if a['excluded_tags'] else ''}"
            f": {a['status']}" for a in attempts)
        rec["reason"] = f"{rec.get('reason', '')} [tried: {tried}]"
    return res


# ------------------------------------------------------- joint corner lens (run)

JOINT_METHOD = "joint_lens"


def joint_candidate(rec: Optional[dict], camera: str) -> bool:
    """A corner camera whose OWN full solve this run failed, or came out ready with an
    own lens near its distortion fold (FOLD_RATIO_WARN), with >= 2 tags for a pose.
    Re-solves against an existing epoch (pose_resolve / verify) never join."""
    from web.field.calibration import FOLD_RATIO_WARN
    if not rec or camera == "main" or rec.get("method") != "full_solve":
        return False
    if int((rec.get("metrics") or {}).get("n_tags") or 0) < 2:
        return False
    if rec.get("status") == "failed":
        return True
    ratio = (rec.get("metrics") or {}).get("fold_ratio")
    return (rec.get("status") == "ready" and not rec.get("lens_from")
            and ratio is not None and ratio >= FOLD_RATIO_WARN)


def record_corr(rec: dict, fm) -> dict:
    """{key: (img, obj)} of an auto record's tags: auto_tags -> 4 corners ("a<id>"),
    manual_tags (located centres) -> the tag centre ("m<id>")."""
    corr = {}
    for sid, c in (rec.get("auto_tags") or {}).items():
        tid = int(sid)
        if tid in fm.tags:
            corr[f"a{tid}"] = (np.asarray(c, float).reshape(-1, 2), fm.tag_corners_3d(tid))
    for m in rec.get("manual_tags") or []:
        tid = int(m["id"])
        if tid in fm.tags and f"a{tid}" not in corr:
            corr[f"m{tid}"] = (np.array([[float(m["u"]), float(m["v"])]]),
                               fm.tag_corners_3d(tid).mean(axis=0).reshape(1, 3))
    return corr


def _validate_or_median(cal, video, crop, fm, cfg, detect_fn, median):
    """validate_across_window, falling back (as run_camera does) to the temporal
    median frame's decodes when no single frame shows cfg.min_tags tags."""
    v = (validate_across_window(cal, video, crop, fm, cfg, detect_fn) if video is not None
         else {"best_m": None, "median_m": None, "worst_m": None, "frames": 0,
               "gate_best_m": None, "gate_tags": 0})
    if v["gate_best_m"] is None and median is not None:
        dec = {t: c for t, c in detect_fn(median).items() if t in fm.tags}
        if len(dec) >= cfg.min_tags:
            e, n = tag_alignment_error(cal, dec, fm)
            if n >= cfg.min_tags and np.isfinite(e):
                v.update(gate_best_m=round(float(e), 3), gate_tags=int(n), source="median",
                         best_m=v["best_m"] if v["best_m"] is not None
                         else round(float(e), 3))
    return v


def run_joint(cams: dict, fm, cfgs: dict, detect_fn=None) -> dict:
    """Fit ONE lens to several corner cameras' tags from this run
    (joint_lens.solve_joint_lens) and judge each camera by the usual gates.

    ``cams``: {camera: {"record": its auto record (auto_tags / manual_tags / crop),
    "video": the footage it was aggregated on (or None), "median": its temporal-median
    crop (or None), "masks": overlay masks, "detect_fn": optional per-camera
    detector}}; ``cfgs``: {camera: AutoCalibConfig}.
    Returns {camera: AutoCalibResult} — status "ready" only when the joint pose is
    plausible AND validates under the camera's gate, else "failed" (with the joint
    candidate for review). Raises CalibrationError when no joint fit is possible."""
    from web.field import joint_lens
    detect_fn = detect_fn or make_detect_fn()
    inputs = {}
    for cam, d in cams.items():
        rec = d["record"]
        crop = [int(v) for v in rec["crop"]]
        inputs[cam] = (record_corr(rec, fm), (crop[2], crop[3]))
    season = next(iter(cfgs.values())).field_season
    res = joint_lens.solve_joint_lens(inputs, season)
    out = {}
    names = list(cams)
    for cam in names:
        d, cfg = cams[cam], cfgs[cam]
        rec = d["record"]
        cal = res.calibrations[cam]
        corr = inputs[cam][0]
        crop = tuple(int(v) for v in rec["crop"])
        val = _validate_or_median(cal, d.get("video"), crop, fm, cfg,
                                  d.get("detect_fn") or detect_fn, d.get("median"))
        gate = val["gate_best_m"]
        others = [c for c in names if c != cam]
        lead = (f"joint lens with {', '.join(others)} (f {res.f_px:.0f} px, k1 "
                f"{res.k1:.3f}; {res.rms_px:.2f} px RMS over {res.n_points} points of "
                f"{len(names)} cameras, {res.rms_inlier_px:.2f} px without "
                f"{len(res.outliers)} outlier{'s' if len(res.outliers) != 1 else ''}; "
                f"this camera {cal.rms_error:.2f} px)")
        why = res.plausibility.get(cam)
        if why is not None:
            status = "failed"
            reason = f"{lead}: REJECTED: physically implausible pose ({why})"
        elif gate is not None and gate < cfg.drift_max_m:
            status = "ready"
            reason = (f"{lead}; validation best {_fmt(val['best_m'])} / median "
                      f"{_fmt(val['median_m'])} / worst {_fmt(val['worst_m'])} m over "
                      f"{val['frames']} frames — check the overlay, then confirm")
        else:
            status = "failed"
            reason = (f"{lead} does not validate: best {_fmt(gate)} m on >= "
                      f"{cfg.min_tags}-tag frames vs the {cfg.drift_max_m:.2f} m gate")
        if val.get("source") == "median":
            reason += (" [validated on the median frame: no single frame shows "
                       f"{cfg.min_tags}+ tags]")
        ratio, fnote = fold_note(cal, corr, lens_fixed=True)
        if fnote:
            reason += f" [{fnote}]"
        metrics = _metrics(len(corr), cal, val, [])
        metrics["fold_ratio"] = ratio
        if val.get("source") == "median":
            metrics["val_source"] = "median"
        jsum = {"f_px": round(res.f_px, 1), "k1": round(res.k1, 4),
                "rms_px": round(res.rms_px, 2), "rms_inlier_px": round(res.rms_inlier_px, 2),
                "outliers": res.outliers, "cameras": names}
        new = new_record(status, reason, method=JOINT_METHOD,
                         match_key=rec.get("match_key"), timestamp=rec.get("timestamp"),
                         calibration=cal.to_json(), metrics=metrics,
                         per_tag=rec.get("per_tag") or {},
                         auto_tags=rec.get("auto_tags") or {},
                         manual_tags=rec.get("manual_tags") or [],
                         lens_kind="joint", lens_partner=others[0], lens_partners=others,
                         joint=jsum)
        for k in ("crop", "frame", "endgame_cutoff", "moved_mid_match"):
            if k in rec:
                new[k] = rec[k]
        overlay = None
        if d.get("median") is not None:
            corners = {int(t): np.asarray(c, float)
                       for t, c in (rec.get("auto_tags") or {}).items()}
            used = sorted({_tag_id_of_corr_key(k) for k in corr})
            overlay = render_overlay(d["median"], cal, fm, corners, used, d.get("masks") or ())
        out[cam] = AutoCalibResult(record=new, calibration=cal, overlay=overlay,
                                   median=d.get("median"))
    return out


def _tag_id_of_corr_key(k) -> int:
    return int(str(k)[1:]) if str(k)[:1] in ("a", "m", "r") else int(k)


def adopt_joint(own: dict, joint: dict) -> dict:
    """The record to keep for a camera after a joint attempt: the joint record when it
    is ready (the own result kept as own_lens_reason / own_status), else the camera's
    own record with the joint failure appended — a ready own result stays ready, a
    failed one stays failed (the joint candidate is summarised in joint_attempt)."""
    if joint.get("status") == "ready":
        out = dict(joint)
        out["own_lens_reason"] = own.get("reason", "")
        out["own_status"] = own.get("status")
        out["own_fold_ratio"] = (own.get("metrics") or {}).get("fold_ratio")
        return out
    out = dict(own)
    out["reason"] = f"{own.get('reason', '')} [{joint.get('reason', 'joint lens failed')}]"
    out["joint_attempt"] = {"status": joint.get("status"),
                            "calibration": joint.get("calibration"),
                            "metrics": joint.get("metrics"), **(joint.get("joint") or {})}
    return out


# --------------------------------------------------------------- event layout

LAYOUT_ORIGIN_TOL_PX = 4
_LAYOUT_COLOURS = {"main": (0, 255, 0), "corner_left": (255, 200, 0),
                   "corner_right": (255, 0, 255)}


def cameras_to_dict(cams: dict, frame_size=(1920, 1080)) -> dict:
    """{name: CameraLayout} -> the {"frame_size", "cameras"} dict save_event_layout takes."""
    return {"frame_size": list(frame_size),
            "cameras": {n: {"crop": list(c.crop), "masks": [list(m) for m in c.masks]}
                        for n, c in cams.items()}}


def solved_crop(version: dict, default_layout: dict, camera: str):
    """The crop a calibration version was solved in: ``source.crop`` when recorded,
    else the global default layout's crop (everything before per-event layouts)."""
    src = version.get("source") or {}
    if src.get("crop"):
        return tuple(int(v) for v in src["crop"])
    cl = default_layout.get(camera)
    return tuple(cl.crop) if cl is not None else None


def layout_conflicts(new_cams: dict, versions_by_cam: dict, default_layout: dict,
                     tol: int = LAYOUT_ORIGIN_TOL_PX) -> list:
    """Why ``new_cams`` ({name: CameraLayout}) can't be adopted: calibrations are
    CROP-LOCAL pixels, so a camera with versions must keep the crop ORIGIN they were
    solved in (within ``tol`` px). Returns human-readable conflicts (empty = safe)."""
    out = []
    for cam, vs in sorted(versions_by_cam.items()):
        for v in vs or ():
            sc = solved_crop(v, default_layout, cam)
            if sc is None:
                continue
            nc = new_cams.get(cam)
            if nc is None:
                msg = f"{cam} has calibrations but the new layout has no {cam} view"
            elif max(abs(nc.crop[0] - sc[0]), abs(nc.crop[1] - sc[1])) > tol:
                axis = "y" if abs(nc.crop[1] - sc[1]) > tol else "x"
                i = 1 if axis == "y" else 0
                msg = f"{cam} {axis} {sc[i]} vs new {nc.crop[i]}"
            else:
                continue
            if msg not in out:
                out.append(msg)
    return out


def render_layout_preview(composite_bgr, cams: dict, other: Optional[dict] = None):
    """The composite frame with each camera's crop box + name and its overlay masks
    (hatched red). ``other``: a second layout drawn thin/dashed (e.g. the detection
    that was not adopted)."""
    img = composite_bgr.copy()
    for n, c in cams.items():
        x, y, w, h = c.crop
        col = _LAYOUT_COLOURS.get(n, (0, 255, 255))
        for (mx, my, mw, mh) in c.masks:
            ov = img.copy()
            cv2.rectangle(ov, (x + mx, y + my), (x + mx + mw, y + my + mh), (0, 0, 255), -1)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), col, 3)
        cv2.putText(img, f"{n} {x},{y} {w}x{h}", (x + 8, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"{n} {x},{y} {w}x{h}", (x + 8, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    for n, c in (other or {}).items():
        x, y, w, h = c.crop
        for i in range(x, x + w, 24):                  # dashed top/bottom
            cv2.line(img, (i, y), (min(i + 12, x + w), y), (0, 165, 255), 2)
            cv2.line(img, (i, y + h - 1), (min(i + 12, x + w), y + h - 1), (0, 165, 255), 2)
        for j in range(y, y + h, 24):
            cv2.line(img, (x, j), (x, min(j + 12, y + h)), (0, 165, 255), 2)
            cv2.line(img, (x + w - 1, j), (x + w - 1, min(j + 12, y + h)), (0, 165, 255), 2)
    return img


def detect_with_preview(video):
    """(detect_layout()-shaped dict, composite median frame) from one sampling pass
    (topped up with more frames when cutaways fill much of the window). The
    preview median uses only the frames the detection used (the composite),
    not the cutaways."""
    from web.field import layout_detect as ld
    try:
        out, used = ld.detect_layout_video(str(video), (20, None), 40)
    except ValueError as e:
        raise AutoCalibError(f"could not read frames from {Path(str(video)).name} "
                             f"for layout detection") from e
    return out, median_of_frames(used)


def invalidate_stale_auto_records(event_key: str, old_cams: dict, new_cams: dict,
                                  tol: int = LAYOUT_ORIGIN_TOL_PX) -> list:
    """A ``ready`` auto-calibration candidate is crop-local to the crop it was solved
    in: when a camera's crop origin moves (or the camera disappears), mark its ready
    record failed ("layout changed — re-run") so it can't be confirmed into the
    wrong crop. Returns the cameras invalidated."""
    from web.field import store
    out = []
    for cam in sorted(set(old_cams) | set(new_cams)):
        o, n = old_cams.get(cam), new_cams.get(cam)
        moved = (o is None or n is None
                 or max(abs(o.crop[0] - n.crop[0]), abs(o.crop[1] - n.crop[1])) > tol)
        if not moved:
            continue
        rec = store.load_auto_record(event_key, cam)
        if rec and rec.get("status") == "ready":
            store.update_auto_record(event_key, cam, status="failed",
                                     reason="layout changed — re-run")
            out.append(cam)
    return out


def ensure_event_layout(event_key: str, video, *, detector: Optional[Callable] = None,
                        force: bool = False, replace_confirmed: bool = False,
                        log: Callable = print) -> dict:
    """Layout step of an auto-calibration run (once per event, before any camera).

    With no event layout record (or ``force``, i.e. re-detect): detect the broadcast
    layout on the reference video. The detection is ADOPTED (status "auto") only when
    it is safe: it has a main view, no camera with calibration versions would move
    its crop origin (versions are crop-local pixels), and the event's layout is not
    a confirmed/manual one (unless ``replace_confirmed``). Otherwise the layout in
    effect is KEPT — the existing per-event record when it is usable (only its
    ``detected`` copy and reason are updated), else the global default (status
    "kept_default", or "rejected" when no main view was found). Adopting a layout
    that moves a crop invalidates ready auto records for that camera. Renders the
    preview JPEG next to the record. Returns the record."""
    from web.field import composite_layout as cl
    from web.field import store
    rec = cl.load_event_layout_record(event_key)
    if rec is not None and not force:
        return rec
    detector = detector or detect_with_preview
    detected, composite = detector(video)
    det_cams = cl.layout_to_cameras(detected)
    default = cl.load_layout()
    current = cl.load_layout(event_key=event_key)      # in effect before this detection
    usable = rec is not None and rec.get("status") in cl.USABLE_STATUSES
    protected = (usable and not replace_confirmed
                 and (rec.get("status") == "confirmed" or rec.get("source") == "manual"))
    names = sorted(set(default) | set(det_cams) | set(current))
    versions = {c: store.load_versions(event_key, c) for c in names}
    conflicts = layout_conflicts(det_cams, versions, default)
    frame_size = detected.get("frame_size") or (1920, 1080)
    det_dict = cameras_to_dict(det_cams, frame_size)
    keep_why = None
    if "main" not in det_cams:
        keep_why = "layout detection found no main view"
    elif protected:
        keep_why = ("the event's confirmed layout is kept (re-detection stored under "
                    "'detected'; replace it explicitly to adopt)")
    elif conflicts:
        keep_why = ("existing calibrations were solved in other crops ("
                    + "; ".join(conflicts) + ")")
    if keep_why is None:
        status = "auto"
        reason = f"detected {len(det_cams)} view(s): {', '.join(sorted(det_cams))}"
        cl.save_event_layout(event_key, detected, status="auto", source="detect",
                             reason=reason, detected=det_dict["cameras"])
        stale = invalidate_stale_auto_records(event_key, current, det_cams)
        if stale:
            reason += f"; ready results invalidated for {', '.join(stale)}"
    elif usable:
        status = rec["status"]
        reason = keep_why + " — current layout kept"
        cl.save_event_layout(event_key, rec, status=status,
                             source=rec.get("source") or "detect",
                             reason=reason, detected=det_dict["cameras"])
    else:
        status = "rejected" if "main" not in det_cams else "kept_default"
        reason = keep_why + " — default layout kept"
        chosen = (detected if status == "rejected" else
                  dict(cameras_to_dict(default, frame_size),
                       confidence=detected.get("confidence"), diag=detected.get("diag")))
        cl.save_event_layout(event_key, chosen, status=status, source="detect",
                             reason=reason, detected=det_dict["cameras"])
    if composite is not None:
        try:
            fp = layout_frame_path(event_key)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(encode_jpeg(composite, 90))
            refresh_layout_preview(event_key, det_cams if status != "auto" else None)
        except Exception as e:
            log(f"[auto-calib] {event_key}: layout preview failed: {e}")
    log(f"[auto-calib] {event_key}: layout {status} — {reason}")
    return cl.load_event_layout_record(event_key)


def layout_frame_path(event_key: str) -> Path:
    """The raw composite median frame kept next to the layout record, so the
    preview can be re-rendered after a manual layout edit."""
    from web.field import composite_layout as cl
    p = cl.event_layout_preview_path(event_key)
    return p.with_name(p.stem + "_frame.jpg")


def refresh_layout_preview(event_key: str, other: Optional[dict] = None) -> bool:
    """Re-render the layout preview from the saved composite frame and the event's
    current record (crops of the record; ``other`` drawn dashed). False if either
    is missing."""
    from web.field import composite_layout as cl
    rec = cl.load_event_layout_record(event_key)
    fp = layout_frame_path(event_key)
    if rec is None or not fp.is_file():
        return False
    frame = cv2.imread(str(fp))
    if frame is None:
        return False
    if other is None and rec.get("status") != "auto" and rec.get("detected"):
        try:
            other = cl.layout_to_cameras({"cameras": rec["detected"]})
        except (KeyError, TypeError, ValueError):
            other = None
    img = render_layout_preview(frame, cl.layout_to_cameras(rec), other)
    cl.event_layout_preview_path(event_key).write_bytes(encode_jpeg(img, 85))
    return True


def record_age_s(rec: dict, now: Optional[float] = None) -> Optional[float]:
    """Seconds since the record's created_at (local time), or None if unparsable."""
    try:
        t = time.mktime(time.strptime(rec.get("created_at") or "", "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError, OverflowError):
        return None
    return (time.time() if now is None else now) - t


def skip_reason(rec: Optional[dict], force: bool, now: Optional[float] = None):
    """Why a (non-forced) run should leave this camera alone, or None to run it:
    settled records (ready / verified / confirmed) always, failed ones while younger
    than FAILED_RETRY_AFTER_S."""
    if rec is None or force:
        return None
    st = rec.get("status")
    if st in SETTLED_STATUSES:
        return st
    if st == "failed":
        age = record_age_s(rec, now)
        if age is not None and age < FAILED_RETRY_AFTER_S:
            return f"failed {age / 3600:.1f} h ago (retried after {FAILED_RETRY_AFTER_S // 3600} h)"
    return None
