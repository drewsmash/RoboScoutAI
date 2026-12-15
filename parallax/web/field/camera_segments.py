"""Split each camera of a match into STEADY segments around mid-match moves.

A broadcast camera that is re-aimed / re-zoomed during a match is steady before
and after the move; only the pan itself is unusable. ``find_camera_segments``
finds, per camera, the steady windows ``segments`` and the excised moving
windows ``gaps`` (docs/mid-match-camera-moves-2026-11.md, section 1).

How (per camera, all cameras share one decode of the coarse samples):

* Coarse pass: one frame every ``coarse_stride_s`` read sequentially from the
  video. Each sample is compared with the CURRENT SEGMENT REFERENCE (never the
  previous sample, so a slow creep accumulates until it counts). The reference
  is a small median of the segment's first steady samples (robots wash out).
* Shift between two views: the median AprilTag-centre displacement when the
  two share >= ``min_tags_for_tag_shift`` tags (sub-pixel on a static camera);
  else an ORB / RANSAC homography on a downscaled gray (``work_width``) and the
  90th percentile displacement the HOMOGRAPHY predicts at its inlier features,
  scaled back to crop pixels. (The raw p90 of the matched keypoints' own shift,
  ``view_registration.register_views``' ``disp_px``, carries ~1-2 px of ORB
  keypoint quantisation even on an identical view — too noisy for a 1.5 px
  settle test; the homography fit averages it out.) The match / inlier / ratio
  / spread gates are ``view_registration.RegistrationConfig``'s: robots and the
  crowd are RANSAC outliers, and a static broadcast graphic that registers at
  identity fails the inlier-spread gate. A failed registration is "unknown",
  which counts as moving, never as steady.
* A coarse sample off the reference (>= ``move_px`` or unknown) is a CANDIDATE;
  ``confirm_samples`` further coarse samples must stay off (or unknown). A
  candidate that comes back to the reference is a transient (robot over the
  tags, a blurred frame) and is dropped without any extra decoding when every
  off sample was merely unknown.
* Fine pass (random access, a second reader): from the last steady coarse
  sample, step ``fine_step_s``: ``f_move_start`` = the last frame still within
  ``move_px / 2`` of the reference; then the first frame from which every
  sample stays within ``settle_px`` of it for ``settle_s`` is ``f_move_end`` (may
  run past the next coarse samples; a camera still moving at ``hi`` leaves the
  gap open to ``hi``). The new reference starts at ``f_move_end``.
* A camera that settles back where it was (out-and-back pan) yields a gap with
  ``returned: True`` when the excursion is real (a registered shift >=
  ``move_px``, or registration lost for >= ``transient_fail_s``), else nothing.
* Steady runs shorter than ``min_segment_s`` fold into the neighbouring gaps.

Segments and gaps are disjoint, inclusive, and together tile ``frame_range``.
A gap is the move's ``[f_move_start, f_move_end]`` widened by ``gap_pad_s`` each
side (a knocked camera blurs before / wobbles after what the 0.2 s scan sees;
losing a few extra frames is cheap) and merged with overlapping gaps / folded
short segments; each move dict carries its excised window as ``gap``. Move dict
keys: t_s, f_move_start, f_move_end, shift_px (None when even a loose
registration fails), method ("tags" | "orb"), plus dur_s, returned (settled
back on the old reference), settled (False: still moving at ``hi``), gap,
coincident / all_cams (other cameras moved at the same time: a broadcast cut or
re-tile rather than a physical move).

Known limit: an out-and-back excursion that starts and ends between two coarse
samples is not seen. Pure apart from reading the video.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from web.field.view_registration import RegistrationConfig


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
    # --- implementation knobs (not part of the spec contract) ---
    ref_samples: int = 3             # steady samples medianed into a segment reference
    transient_fail_s: float = 2.0    # registration lost this long = real excursion
    orb_features: int = 2000         # ORB features per (downscaled) view
    orb_mask_pad: int = 6            # work px: ORB ignores the masked rects grown by this
    gap_pad_s: float = 0.4           # excise this much extra either side of a move
    coincident_s: float = 0.5        # moves this close on other cameras are "coincident"
    use_pyav: bool = True            # PyAV (frame-threaded, non-ref skip) coarse decode
    parallel: Optional[bool] = None  # per-camera threads; None = auto (safe detector only)
    reg: RegistrationConfig = field(default_factory=RegistrationConfig)


@dataclass
class CameraSegments:
    camera: str
    segments: list   # steady [f_start, f_end] (inclusive), frame order
    gaps: list       # excised moving windows (f_move_start, f_move_end), inclusive
    moves: list      # per move: {t_s, f_move_start, f_move_end, shift_px, method, ...}
    samples: int     # frames decoded for this camera (coarse + fine)
    seconds: float   # wall time of the whole call (the coarse decode is shared)
    fps: float = 30.0
    frame_range: tuple = (0, 0)
    diag: dict = field(default_factory=dict)

    @property
    def moved(self) -> bool:
        return len(self.segments) > 1 or bool(self.gaps)


# --------------------------------------------------------------------------- views

class _View:
    """One camera crop at one frame: masked BGR crop (dropped once tags are read),
    downscaled gray for ORB, lazily detected tag centres and ORB features."""

    __slots__ = ("f", "bgr", "gray", "_tags", "_feats", "_ctx")

    def __init__(self, f, bgr, gray, ctx):
        self.f, self.bgr, self.gray, self._ctx = int(f), bgr, gray, ctx
        self._tags = None
        self._feats = None

    def tags(self) -> dict:
        if self._tags is None:
            self._tags = self._ctx.detect_tags(self.bgr) if self.bgr is not None else {}
            self.bgr = None
        return self._tags

    def feats(self):
        if self._feats is None:
            self._feats = self._ctx.orb(self.gray)
        return self._feats


class _Ref:
    """Segment reference: median of up to ``ref_samples`` steady views."""

    def __init__(self, view: _View, ctx):
        self._ctx = ctx
        self.views = [view]
        self.f = view.f
        self._tags = None
        self._gray = None
        self._feats = None

    def add(self, view: _View):
        view.tags()                       # read before the crop is released
        self.views.append(view)
        self._tags = self._gray = self._feats = None

    def tags(self) -> dict:
        if self._tags is None:
            per = {}
            for v in self.views:
                for tid, c in v.tags().items():
                    per.setdefault(tid, []).append(c)
            self._tags = {tid: np.median(np.asarray(cs), axis=0) for tid, cs in per.items()}
        return self._tags

    def feats(self):
        if self._feats is None:
            if len(self.views) == 1:
                self._feats = self.views[0].feats()
            else:
                st = np.stack([v.gray for v in self.views])
                k = len(self.views) // 2
                self._gray = np.partition(st, k, axis=0)[k]
                self._feats = self._ctx.orb(self._gray)
        return self._feats


class _CamCtx:
    """Per-camera geometry + the shift measure."""

    def __init__(self, name, crop, masks, detect_fn, cfg: SegmentConfig):
        self.name = name
        self.x, self.y, self.w, self.h = (int(c) for c in crop)
        self.masks = [tuple(int(v) for v in m) for m in (masks or ())]
        self.detect_fn = detect_fn
        self.cfg = cfg
        self.scale = max(1.0, self.w / float(cfg.work_width))
        self.ww = int(round(self.w / self.scale))
        self.wh = int(round(self.h / self.scale))
        self.orb_mask = None
        if self.masks:
            m = np.full((self.wh, self.ww), 255, np.uint8)
            p = int(cfg.orb_mask_pad)
            for (mx, my, mw, mh) in self.masks:
                x0, y0 = int(mx / self.scale) - p, int(my / self.scale) - p
                x1, y1 = int((mx + mw) / self.scale) + p, int((my + mh) / self.scale) + p
                m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
            self.orb_mask = m
        self._orb = None
        self.tagless = False      # the segment reference shows < N tags: skip detection

    def view(self, frame, f) -> Optional[_View]:
        if frame is None:
            return None
        crop = frame[self.y:self.y + self.h, self.x:self.x + self.w]
        if crop.shape[0] != self.h or crop.shape[1] != self.w:
            return None
        crop = crop.copy()
        for (mx, my, mw, mh) in self.masks:
            crop[max(0, my):my + mh, max(0, mx):mx + mw] = 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if self.scale > 1.0:
            gray = cv2.resize(gray, (self.ww, self.wh), interpolation=cv2.INTER_AREA)
        return _View(f, None if self.tagless else crop, gray, self)

    def detect_tags(self, bgr) -> dict:
        if self.detect_fn is None:
            return {}
        out = {}
        for tid, c in (self.detect_fn(bgr) or {}).items():
            out[int(tid)] = np.asarray(c, float).reshape(-1, 2).mean(axis=0)
        return out

    def orb(self, gray):
        if self._orb is None:
            self._orb = cv2.ORB_create(nfeatures=int(self.cfg.orb_features))
        k, d = self._orb.detectAndCompute(gray, self.orb_mask)
        if d is None or len(k) < 4:
            return None
        return np.float32([p.pt for p in k]), d

    def measure(self, a, b):
        """(shift_px or None, method, ok) of view ``b`` relative to ``a``."""
        cfg = self.cfg
        if not self.tagless:
            ta, tb = a.tags(), b.tags()
            common = ta.keys() & tb.keys()
            if len(common) >= cfg.min_tags_for_tag_shift:
                d = [float(np.linalg.norm(tb[k] - ta[k])) for k in common]
                return float(np.median(d)), "tags", True
        fa, fb = a.feats(), b.feats()
        r = _register(fa, fb, (self.wh, self.ww), cfg.reg)
        if r is None:
            return None, "orb", False
        return r * self.scale, "orb", True

    def loose_shift(self, a, b):
        """Best-effort size of a big move the strict measure could not register (for
        reporting only): one common tag, else ORB with the spread / ratio gates
        relaxed. (None, method) when nothing registers."""
        ta, tb = a.tags(), b.tags()
        common = ta.keys() & tb.keys()
        if common:
            return float(np.median([np.linalg.norm(tb[k] - ta[k]) for k in common])), "tags"
        reg = self.cfg.reg
        loose = RegistrationConfig(n_features=reg.n_features, ransac_px=reg.ransac_px,
                                   min_matches=30, min_inliers=25, min_inlier_ratio=0.1,
                                   min_inlier_spread=0.05)
        r = _register(a.feats(), b.feats(), (self.wh, self.ww), loose)
        return (None, "orb") if r is None else (r * self.scale, "orb")


def _register(fa, fb, shape, reg: RegistrationConfig) -> Optional[float]:
    """p90 homography-predicted shift (work px) of ``fa``'s inlier features, or None
    when the views do not register under ``reg``'s gates."""
    if fa is None or fb is None:
        return None
    (pa, da), (pb, db) = fa, fb
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < max(4, reg.min_matches):
        return None
    src = pa[[m.queryIdx for m in matches]].reshape(-1, 1, 2)
    dst = pb[[m.trainIdx for m in matches]].reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, float(reg.ransac_px))
    if H is None or mask is None or not np.all(np.isfinite(H)):
        return None
    inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    if n_in < reg.min_inliers or n_in < reg.min_inlier_ratio * len(matches):
        return None
    pts = src.reshape(-1, 2)[inl]
    bw, bh = pts.max(axis=0) - pts.min(axis=0)
    if float(bw * bh) / float(shape[0] * shape[1]) < reg.min_inlier_spread:
        return None
    proj = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    d = np.linalg.norm(proj - pts, axis=1)
    v = float(np.percentile(d, 90))
    return v if np.isfinite(v) else None


# --------------------------------------------------------------------------- reading

class _Reader:
    """Random-access frame reader: grabs forward for short hops, seeks otherwise."""

    def __init__(self, video, max_hop: int = 240):
        self.video = str(video)
        self.cap = None
        self.pos = None          # index of the next frame read() would return
        self.max_hop = int(max_hop)
        self.decoded = 0

    def read(self, f: int):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.video)
        f = int(f)
        if self.pos is None or f < self.pos or f - self.pos > self.max_hop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            self.pos = f
        while self.pos < f:
            if not self.cap.grab():
                self.pos = None
                return None
            self.pos += 1
        ok, frame = self.cap.read()
        self.pos = f + 1 if ok else None
        if ok:
            self.decoded += 1
        return frame if ok else None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# --------------------------------------------------------------------------- tracker

class _CamTracker:
    def __init__(self, ctx: _CamCtx, reader_factory, lo, hi, fps, cfg: SegmentConfig):
        self.ctx, self.cfg = ctx, cfg
        self.lo, self.hi, self.fps = int(lo), int(hi), float(fps)
        self.fine = max(1, int(round(cfg.fine_step_s * fps)))
        self.settle_frames = max(1, int(round(cfg.settle_s * fps)))
        self._reader_factory = reader_factory
        self._reader = None
        self.ref: Optional[_Ref] = None
        self.last_steady_f = None
        self.pending = []                 # [(frame, shift, ok)] of off-reference samples
        self.rebase = False               # next steady coarse sample becomes the reference
        self.last_steady_shift = 0.0      # shift of the last steady coarse sample
        self.resolved_until = -1          # coarse samples <= this frame are skipped
        self.moves = []
        self.samples = 0
        self.trace = []                   # (frame, shift, method, ok) per coarse sample
        self.fine_seconds = 0.0

    # ---- helpers
    def _new_ref(self, view: _View):
        self.last_steady_shift = 0.0
        self.ctx.tagless = self.ctx.detect_fn is None
        view.tags()
        self.ref = _Ref(view, self.ctx)

    def _update_tagless(self):
        # Once the reference is complete: fewer tags than the tag path needs means
        # it can never be used this segment -> stop detecting (~5-30 ms a sample).
        if (self.ctx.detect_fn is not None
                and len(self.ref.views) >= self.cfg.ref_samples):
            self.ctx.tagless = len(self.ref.tags()) < self.cfg.min_tags_for_tag_shift

    def _fine_view(self, f) -> Optional[_View]:
        if self._reader is None:
            self._reader = self._reader_factory()
        frame = self._reader.read(f)
        self.samples += 1
        return self.ctx.view(frame, f)

    # ---- coarse samples
    def on_coarse(self, view: Optional[_View]):
        f = view.f if view is not None else None
        if view is None:
            return
        self.samples += 1
        if self.ref is None:
            self._new_ref(view)
            self.last_steady_f = view.f
            return
        shift, method, ok = self.ctx.measure(self.ref, view)
        self.trace.append((view.f, None if shift is None else round(shift, 2), method, ok))
        steady = ok and shift < self.cfg.move_px
        if steady:
            if self.pending:
                off_ok = [p for p in self.pending if p[2]]
                if off_ok:           # a registered excursion that came back: localise it
                    self._resolve(stop_f=view.f)
                    return
                self.pending = []    # transient unknowns (occlusion / blur): ignore
            self.last_steady_f = f
            self.last_steady_shift = float(shift)
            if self.rebase:
                # first steady coarse sample after a move: it replaces the settle
                # anchor (which may sit a few px short of the final rest position
                # when the camera eases in below settle_px)
                self.rebase = False
                self._new_ref(view)
                return
            if (len(self.ref.views) < self.cfg.ref_samples
                    and shift <= self.cfg.move_px / 2.0):
                self.ref.add(view)
                self._update_tagless()
            return
        self.pending.append((f, shift, ok))
        if len(self.pending) > self.cfg.confirm_samples:
            self._resolve(stop_f=None)

    # ---- fine localisation
    def _resolve(self, stop_f):
        """Fine scan from the last steady frame. ``stop_f``: the coarse sample that
        came back to the reference (scan only up to it), or None (a confirmed move:
        scan until the camera settles or ``hi``). A scan that finds nothing (or an
        excursion that settled back) BEFORE the off-reference coarse samples that
        triggered it resumes from where it stopped, so that evidence is never
        skipped (2026cascmp qm45 corner_left: a 4 px-drifted reference let the scan
        "settle" just before the end-of-match re-tile)."""
        pending = list(self.pending)
        self.pending = []
        target = int(stop_f) if stop_f is not None else max(
            [p[0] for p in pending] + [self.last_steady_f])
        while True:
            before = self.last_steady_f
            moved = self._resolve_once(stop_f, pending)
            if (moved or self.resolved_until >= target or self.resolved_until >= self.hi
                    or self.last_steady_f is None or self.last_steady_f <= before):
                return

    def _resolve_once(self, stop_f, pending) -> bool:
        """One fine scan; True when it ended in a move to a new reference (or ran
        to ``hi``), False when the camera was found on (or back on) the reference."""
        t0 = time.perf_counter()
        cfg, ctx = self.cfg, self.ctx
        ref = self.ref
        # coarse samples that REGISTERED >= move_px off (not merely unknown)
        coarse_off = any(p[2] and p[1] >= cfg.move_px for p in pending)
        # "left the reference": > move_px/2, or clearly beyond the small offset the
        # last steady coarse sample already had (a reference a few px off the rest
        # position must not make every fine sample look moved)
        off_px = max(cfg.move_px / 2.0,
                     min(cfg.move_px - 1.0, self.last_steady_shift + 2.0 * cfg.settle_px))
        f_prev = self.last_steady_f
        f_start = None
        anchor = None
        max_ok_shift = 0.0
        fail_run = fail_best = 0
        settled = None
        last_f = f_prev
        ref_method = "orb"
        f = f_prev + self.fine
        end = self.hi if stop_f is None else int(stop_f)
        frames = list(range(f, end + 1, self.fine))
        if not frames or frames[-1] != end:
            frames.append(end)
        for f in frames:
            v = self._fine_view(f)
            if v is None:
                break
            last_f = f
            sh, mth, ok = ctx.measure(ref, v)
            if ok:
                ref_method = mth
                max_ok_shift = max(max_ok_shift, sh)
                fail_run = 0
            else:
                fail_run += 1
                fail_best = max(fail_best, fail_run)
            if f_start is None:
                if ok and sh <= off_px:
                    f_prev = f
                    continue
                f_start = f_prev
                anchor = v
                continue
            s2, _, ok2 = ctx.measure(anchor, v)
            if ok2 and s2 < cfg.settle_px:
                if v.f - anchor.f >= self.settle_frames:
                    settled = anchor
                    break
            else:
                anchor = v
        self.fine_seconds += time.perf_counter() - t0

        if f_start is None:
            # never left the reference at fine resolution (single-frame glitch)
            self.last_steady_f = last_f
            self.resolved_until = last_f
            return False
        fail_s = fail_best * self.fine / self.fps
        if settled is None:
            if stop_f is not None:
                # came back by stop_f without a clean settle: treat [f_start, stop_f)
                # as an excursion when it was real
                if max_ok_shift >= cfg.move_px or fail_s >= cfg.transient_fail_s:
                    self._add_move(f_start, int(stop_f) - 1, max_ok_shift, ref_method,
                                   returned=True)
                self.last_steady_f = int(stop_f)
                self.resolved_until = int(stop_f)
                return False
            # still moving at hi (or video ended): gap to hi
            self._add_move(f_start, self.hi,
                           max_ok_shift if max_ok_shift >= cfg.move_px else None,
                           ref_method, settled=False)
            self.resolved_until = self.hi
            return True
        new_shift, method, ok = ctx.measure(ref, settled)
        back = cfg.move_px if not coarse_off else cfg.move_px / 2.0
        if not ok:
            # strict registration failed (a robot parked in front of the camera):
            # a loose registration that puts the settled view on the reference
            # means the framing never changed -> not a move (2026cur qm8 synthetic:
            # a 0.1 px "move" re-based the reference and cut a 4 s gap).
            loose, lmethod = ctx.loose_shift(ref, settled)
            if loose is not None and loose < cfg.move_px / 2.0:
                new_shift, method, ok = loose, lmethod, True
        if ok and new_shift < back:
            # settled back on the old reference: an out-and-back excursion, or an
            # occlusion / blur that only made registration fail. When coarse samples
            # did register >= move_px off, settling between move_px/2 and move_px is
            # a (small) move instead, e.g. a slow creep caught mid-way.
            if max_ok_shift >= cfg.move_px or fail_s >= cfg.transient_fail_s:
                self._add_move(f_start, settled.f, max_ok_shift, method, returned=True)
            self.last_steady_f = last_f
            self.resolved_until = last_f
            return False
        if not ok:
            new_shift, method = ctx.loose_shift(ref, settled)
        self._add_move(f_start, settled.f, new_shift, method)
        self._new_ref(settled)
        self.rebase = True
        self.last_steady_f = last_f
        self.resolved_until = last_f
        return True

    def _add_move(self, f0, f1, shift, method, returned=False, settled=True):
        self.moves.append({
            "t_s": round(f0 / self.fps, 2),
            "f_move_start": int(f0),
            "f_move_end": int(f1),
            "shift_px": None if shift is None else round(float(shift), 1),
            "method": method,
            "dur_s": round((f1 - f0) / self.fps, 2),
            "returned": bool(returned),
            "settled": bool(settled),
        })

    def finish(self):
        if self.pending:
            # off-reference at the last coarse sample(s): localise with what remains
            self._resolve(stop_f=None)
        if self._reader is not None:
            self._reader.close()


# --------------------------------------------------------------------------- segments

def _build_segments(moves, lo, hi, min_len, pad=0):
    gaps = []
    for m in sorted(moves, key=lambda m: m["f_move_start"]):
        a = max(lo, m["f_move_start"] - pad)
        b = min(hi, m["f_move_end"] + pad)
        m["gap"] = [int(a), int(b)]
        if b < a:
            continue
        if gaps and a <= gaps[-1][1] + 1:
            gaps[-1][1] = max(gaps[-1][1], b)
        else:
            gaps.append([a, b])
    while True:
        segs = []
        cur = lo
        for a, b in gaps:
            if a > cur:
                segs.append([cur, a - 1])
            cur = b + 1
        if cur <= hi:
            segs.append([cur, hi])
        short = [s for s in segs if (s[1] - s[0] + 1) < min_len]
        if not short or not gaps:
            break
        s = short[0]
        # fold the short steady run into the neighbouring gap(s)
        gaps.append([s[0], s[1]])
        gaps.sort()
        merged = []
        for a, b in gaps:
            if merged and a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        gaps = merged
    return [tuple(s) for s in segs], [tuple(g) for g in gaps]


# --------------------------------------------------------------------------- API

def _coarse_frames_av(video, targets, hi):
    """Yield (frame_index, bgr) for the first decoded frame at or after each target,
    decoding sequentially with PyAV: frame-threaded and skipping non-reference
    frames (~4x less decode work than opencv's sequential grab on broadcast h264;
    a sample lands <= ~0.1 s after its target). Raises ImportError without av."""
    import av                                     # optional dependency
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        st.codec_context.skip_frame = "NONREF"
        tb = float(st.time_base)
        rate = float(st.average_rate or st.guessed_rate or 30.0)
        start = st.start_time or 0
        if targets[0] > 0:
            c.seek(int(start + max(0.0, targets[0] / rate - 0.5) / tb), stream=st,
                   backward=True, any_frame=False)
        i = 0
        for fr in c.decode(st):
            if fr.pts is None:
                continue
            idx = int(round((fr.pts - start) * tb * rate))
            if idx > hi:
                break
            if idx < targets[i]:
                continue
            yield idx, fr.to_ndarray(format="bgr24")
            while i < len(targets) and targets[i] <= idx:
                i += 1
            if i >= len(targets):
                break


def _coarse_frames_cv(video, targets):
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, targets[0])
        pos = targets[0]
        for f in targets:
            ok = True
            while pos < f and ok:
                ok = cap.grab()
                pos += 1
            if not ok:
                return
            ok, frame = cap.read()
            pos += 1
            if not ok:
                return
            yield f, frame
    finally:
        cap.release()


def _video_frame_count(video) -> int:
    cap = cv2.VideoCapture(str(video))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def find_camera_segments(video, cams: dict, frame_range, fps, detect_fn: Optional[Callable] = None,
                         cfg: Optional[SegmentConfig] = None) -> dict:
    """Steady segments of each camera over ``frame_range`` = (lo, hi) source frames
    (inclusive). ``cams`` = {name: (crop (x, y, w, h), masks ((x, y, w, h) relative
    to the crop, zeroed before analysis))}. ``detect_fn``: BGR crop -> {tag_id:
    corners}; None = ``auto_calibrate.make_detect_fn()``; ``False`` = ORB only.
    Cameras are analysed in parallel threads when ``cfg.parallel`` allows (auto:
    only when the detector is thread-safe, i.e. one from ``make_detect_fn``).
    Returns {name: CameraSegments}."""
    cfg = cfg or SegmentConfig()
    t0 = time.perf_counter()
    fps = float(fps or 30.0)
    if detect_fn is None:
        from web.field.auto_calibrate import make_detect_fn
        detect_fn = make_detect_fn()
    elif detect_fn is False:
        detect_fn = None
    parallel = cfg.parallel
    if parallel is None:
        parallel = detect_fn is None or "make_detect_fn" in getattr(detect_fn, "__qualname__", "")
    n_frames = _video_frame_count(video)
    lo, hi = int(frame_range[0]), int(frame_range[1])
    if n_frames > 0:
        hi = min(hi, n_frames - 1)
    lo = max(0, lo)
    fine = max(1, int(round(cfg.fine_step_s * fps)))
    coarse = fine * max(1, int(round(cfg.coarse_stride_s / max(cfg.fine_step_s, 1e-6))))
    trackers = {name: _CamTracker(_CamCtx(name, spec[0], spec[1] if len(spec) > 1 else (),
                                          detect_fn, cfg),
                                  lambda: _Reader(video), lo, hi, fps, cfg)
                for name, spec in cams.items()}
    targets = list(range(lo, hi + 1, coarse)) if hi >= lo else []
    if targets and targets[-1] != hi:
        targets.append(hi)

    def step(tr, frame, f):
        if f > tr.resolved_until:
            tr.on_coarse(tr.ctx.view(frame, f))

    shared = 0
    last_read = lo - 1
    hi_eff = hi
    decoder = "none"
    pools = {}
    try:
        if targets:
            gen = None
            if cfg.use_pyav:
                try:
                    import av  # noqa: F401
                    gen = _coarse_frames_av(video, targets, hi)
                    decoder = "pyav"
                except ImportError:
                    gen = None
            if gen is None:
                gen = _coarse_frames_cv(video, targets)
                decoder = "opencv"
            if parallel and len(trackers) > 1:
                from collections import deque
                from concurrent.futures import ThreadPoolExecutor
                pools = {n: ThreadPoolExecutor(1, thread_name_prefix=f"camseg-{n}")
                         for n in trackers}
                futs = {n: deque() for n in trackers}
                for f, frame in gen:
                    shared += 1
                    last_read = f
                    for n, tr in trackers.items():
                        while len(futs[n]) >= 4:          # bound queued frames
                            futs[n].popleft().result()
                        futs[n].append(pools[n].submit(step, tr, frame, f))
                for q in futs.values():
                    while q:
                        q.popleft().result()
            else:
                for f, frame in gen:
                    shared += 1
                    last_read = f
                    for tr in trackers.values():
                        step(tr, frame, f)
        # The decode ended early (frame count over-reported / truncated file): the
        # usable range ends at the last frame read. A non-ref skip landing a few
        # frames short of hi is not that.
        hi_eff = hi
        if targets and last_read < hi - coarse:
            hi_eff = max(lo, last_read)
        for tr in trackers.values():
            tr.hi = hi_eff
        if pools:
            for f in [pools[n].submit(tr.finish) for n, tr in trackers.items()]:
                f.result()
        else:
            for tr in trackers.values():
                tr.finish()
    finally:
        for p in pools.values():
            p.shutdown(wait=True)
    seconds = time.perf_counter() - t0
    min_len = max(1, int(round(cfg.min_segment_s * fps)))
    pad = max(0, int(round(cfg.gap_pad_s * fps)))
    _mark_coincident({n: tr.moves for n, tr in trackers.items()},
                     int(round(cfg.coincident_s * fps)))
    out = {}
    for name, tr in trackers.items():
        segs, gaps = _build_segments(tr.moves, lo, hi_eff, min_len, pad)
        out[name] = CameraSegments(
            camera=name, segments=segs, gaps=gaps, moves=tr.moves,
            samples=int(tr.samples), seconds=round(seconds, 2), fps=fps,
            frame_range=(lo, hi_eff),
            diag={"coarse_shared": shared, "decoder": decoder, "parallel": bool(pools),
                  "fine_seconds": round(tr.fine_seconds, 2), "trace": tr.trace})
    return out


def _mark_coincident(moves_by_cam: dict, tol: int):
    """Annotate each move with ``coincident`` (other cameras with a move overlapping
    it within ``tol`` frames) and ``all_cams`` (every other camera moved too). All
    cameras jumping on the same frame is a broadcast re-tile / cut (2026cascmp
    end-of-match layout switch, 2026cabl centre tile swapping an ad for a camera),
    not a physical camera move; the excision is still right, but callers may want
    to treat it differently (e.g. not as a reason to recalibrate)."""
    names = list(moves_by_cam)
    for n in names:
        for m in moves_by_cam[n]:
            co = []
            for o in names:
                if o == n:
                    continue
                if any(x["f_move_start"] - tol <= m["f_move_end"]
                       and m["f_move_start"] <= x["f_move_end"] + tol
                       for x in moves_by_cam[o]):
                    co.append(o)
            m["coincident"] = co
            m["all_cams"] = len(names) > 1 and len(co) == len(names) - 1


def describe(seg: CameraSegments) -> str:
    """One-line summary of a camera's segmentation."""
    fps = seg.fps or 30.0
    if not seg.moved:
        return f"{seg.camera}: steady ({seg.samples} samples, {seg.seconds:.1f} s)"
    parts = []
    for m in seg.moves:
        sh = "?" if m.get("shift_px") is None else f"{m['shift_px']:.0f}"
        kind = " (returned)" if m.get("returned") else (
            " (unsettled)" if not m.get("settled", True) else "")
        if m.get("all_cams"):
            kind += " [all cams]"
        elif m.get("coincident"):
            kind += f" [+{','.join(m['coincident'])}]"
        parts.append(f"{m['f_move_start'] / fps:.1f}-{m['f_move_end'] / fps:.1f} s "
                     f"{sh} px {m['method']}{kind}")
    segs = ", ".join(f"{a / fps:.1f}-{b / fps:.1f}" for a, b in seg.segments) or "none"
    return (f"{seg.camera}: {len(seg.moves)} move(s) [{'; '.join(parts)}] -> "
            f"steady {segs} s ({seg.samples} samples, {seg.seconds:.1f} s)")
