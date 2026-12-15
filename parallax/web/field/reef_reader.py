"""2025 REEFSCAPE: per-frame CORAL occupancy reads for every REEF slot.

A CORAL is a bright white PVC tube; an empty branch shows purple pipe, the
black REEF base, carpet or whatever is behind it. So the read is simple: how
much of the slot's projected CORAL silhouette is white, against how white its
surroundings are. The hard parts are geometry and honesty:

* **Silhouette, not box.** The 3D CORAL cylinder (reef_geometry.coral_points)
  is projected and its convex hull rasterised, then eroded a pixel so a few
  pixels of calibration error don't pull in the neighbours.
* **Overlap down-weighting.** Pixels that also lie inside the projection of
  ANY other slot (back faces, adjacent faces, the level above or below) get a
  small weight: white there may be a different CORAL. This is what broke the
  proof of concept at the end of qm2 (back-face CORAL bleeding into front
  boxes).
* **Local background.** A ring around the silhouette (minus every slot
  silhouette) measures ambient white: a robot's white parts, white shirts
  behind the REEF, glare. The score subtracts it, and also subtracts the
  slot's own pre-match baseline (the REEF is empty before AUTO).
* **Views.** One ``View`` per camera panel in the broadcast composite (main,
  left REEF cam, right REEF cam). In the last 20 s the broadcast narrows the
  REEF cams to make room for a barge cam; ``detect_layout`` spots the switch
  from the coloured seam stripes in the bottom row, and ``register_panel``
  re-derives the narrowed panel as a similarity transform of the old crop
  (the same camera, scaled ~0.88 and re-cropped), so the same calibration
  still projects into it.
* **Occlusion.** ``occlusion_flags`` marks camera-slot reads where a tracked
  robot (a 0.9 x 0.9 x 1.0 m box at its replay position) stands between the
  camera and the slot; ``face_change_flags`` marks samples where most of a
  face jumps at once (a robot's white parts sweeping through).

Outputs per view are a score in [0, 1] and a validity weight in [0, 1]; the
fused per-slot score prefers a REEF cam for its own REEF's faces it sees
head-on. The change-point solver lives in reef_timeline.py.

Pure NumPy/OpenCV; no video I/O here (scripts/reef_events.py drives it).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field import reef_geometry as rgeo

# White = low saturation, high value (OpenCV HSV: S, V in 0..255).
WHITE_S_MAX = 45
WHITE_V_MIN = 190
# ALGAE = turquoise ball (H ~90 of 180); blue bumpers sit at H ~110.
ALGAE_H = (82, 98)
ALGAE_S_MIN = 70
ALGAE_V_MIN = 120
ALGAE_OCCLUDE = 0.35        # an "empty" read through this much ALGAE is no evidence

FACING_MIN = 0.2            # cos(face normal, direction to camera) to read a slot
# L4 CORAL stands up above the REEF: from the high broadcast cameras the L4
# CORAL on faces turned away still shows over the top (end-state AUC 0.99 main,
# 1.0 REEF cams on 2025hop qm1-4), so L4 is read at any facing.
FACING_MIN_BY_LEVEL = {"L4": -1.01}
BACK_L4_FACTOR = 0.5        # static validity of a back-face L4 read (before size/overlap)
ERODE_PX = 1                # silhouette erosion
OVERLAP_WEIGHT = 0.15       # weight of a silhouette pixel shared with another slot
BACK_PAD_PX = 0             # dilate back-face silhouettes in the overlap count by this (model error)
RING_IN_PX = 2              # background ring: from this far outside the silhouette...
RING_OUT_PX = 8             # ...to this far
MASKED_MAX = 0.25           # skip a slot when more of it than this is under a banner
MIN_EFF = 0.3               # skip a slot when overlap leaves less than this weight
REEF_CAM_PREF = 2.0         # fusion weight multiplier: REEF cam, own REEF, head-on
REEF_CAM_HEADON = 0.5       # facing above which a REEF cam counts as head-on
ROBOT_BOX_M = (0.9, 0.9, 1.0)
OCCLUDE_FRAC = 0.25         # robot hull covering this much of the silhouette = occluded
FACE_JUMP = 0.30            # score jump that counts toward a whole-face change
FACE_JUMP_MIN_SLOTS = 3     # this many slots on a face jumping at once = robot, not CORAL
FACE_JUMP_WEIGHT = 0.2      # weight multiplier for a flagged face sample

# Layered (state-dependent) reads, used for L2/L3 on faces turned away from a
# camera: their CORAL is seen THROUGH the REEF, partly hidden by the purple
# pipes and by nearer CORAL. Pipe purple measured on 2025hop back-face
# silhouettes: OpenCV H 140-160 holds nearly all saturated non-white pixels
# (~45% of an empty back slot's pixels; ALGAE turquoise sits at H 90-100).
PURPLE_H = (130, 170)
PURPLE_S_MIN = 40
PURPLE_V_MIN = 60
# Layered reads use a stricter white: real CORAL is neutral and bright (77%
# of its pixels S < 10, 85% V >= 243 on 2025hop back faces); the false whites
# in empty back slots (ALGAE highlights, pale pipe glare, shirts) spread over
# S 10-45 at lower V. S<=20/V>=220 took back-face end-state AUC from 0.99 /
# 0.94 / 0.97 to 1.0 / 0.95 / 1.0 (main / left / right REEF cam).
LAYER_WHITE_S_MAX = 20
LAYER_WHITE_V_MIN = 220
COVER_DILATE_PX = 2         # another slot's silhouette, grown this much, covers a pixel
PERSIST_SAMPLES = 10        # "stays white": white in this many consecutive samples (1 s at 10 Hz)
BACK_MIN_USABLE = 12        # fewer usable pixels than this: no read
BACK_FULL_USABLE = 150      # usable pixels for full size validity
BACK_VALID = 0.6            # validity of a back-face read at full size (front reads reach 1.0)


# ---------------------------------------------------------------- views


@dataclass
class View:
    """One camera panel of the broadcast composite.

    ``calib`` projects into its own (crop-local) image; ``xform`` (2x3, or
    None for identity) then maps those pixels into this panel, so an endgame
    panel that is a scaled re-crop of the same camera reuses the calibration.
    ``origin`` is the panel's top-left in the full broadcast frame."""
    name: str
    calib: object
    origin: tuple
    size: tuple
    masks: tuple = ()
    xform: Optional[np.ndarray] = None
    reef_cam_for: Optional[str] = None    # alliance whose REEF this camera watches
    cam_pos: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.cam_pos is None:
            self.cam_pos = rgeo.camera_position(self.calib)

    def project(self, pts, offset=None) -> tuple:
        """Field points -> (panel pixels, ok). ``ok`` = in front of the camera
        and inside the lens's monotonic region; no frame test. ``offset``
        (dx, dy) is added in CALIBRATION pixels, before any panel transform
        (a fitted per-level correction, see ``fit_offsets``)."""
        uv, ok = self.calib.project_checked(np.asarray(pts, float), margin_px=None)
        if offset is not None:
            uv = uv + np.asarray(offset, float).reshape(1, 2)
        return self.to_panel(uv), ok

    def to_panel(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float)
        if self.xform is not None:
            uv = uv @ self.xform[:, :2].T + self.xform[:, 2]
        return uv

    @property
    def camera(self) -> str:
        """The physical camera's name (an endgame panel shares its camera's)."""
        return self.name.split("@")[0]

    def crop(self, frame: np.ndarray) -> np.ndarray:
        x, y = self.origin
        w, h = self.size
        return frame[y:y + h, x:x + w]

    def mask_image(self) -> np.ndarray:
        w, h = self.size
        m = np.zeros((h, w), bool)
        for (x, y, mw, mh) in self.masks:
            m[max(0, int(y)):int(y + mh), max(0, int(x)):int(x + mw)] = True
        return m

    def with_panel(self, name_suffix: str, origin, size, panel_to_calib: np.ndarray,
                   masks: tuple = ()) -> "View":
        """The same camera shown in another panel. ``panel_to_calib`` (2x3)
        maps panel pixels to this view's calibration pixels."""
        A = np.vstack([np.asarray(panel_to_calib, float), [0.0, 0.0, 1.0]])
        inv = np.linalg.inv(A)[:2]
        return View(self.camera + name_suffix, self.calib, tuple(origin), tuple(size),
                    tuple(masks), inv, self.reef_cam_for, self.cam_pos)


def corrected_calibration(calib, rot_deg=(0.0, 0.0, 0.0), centre_shift_m=(0.0, 0.0, 0.0),
                          focal_scale: float = 1.0):
    """A copy of ``calib`` with a small pose / zoom correction: the camera
    turned by the rotation vector ``rot_deg`` (degrees, in the CAMERA frame:
    x tilts the view down, y pans right, z rolls) about its centre, the centre
    moved by ``centre_shift_m`` (field frame, metres), and both focal lengths
    scaled by ``focal_scale``. A calibration solved from distant field
    landmarks can be several pixels off on the REEF a few metres away (a
    camera height error shifts near points more than far ones); this lets a
    REEF fit refine it without touching the saved calibration."""
    R, _ = cv2.Rodrigues(np.asarray(calib.rvec, float).reshape(3, 1))
    centre = -R.T @ np.asarray(calib.tvec, float).reshape(3, 1)
    Rd, _ = cv2.Rodrigues(np.radians(np.asarray(rot_deg, float)).reshape(3, 1))
    R2 = Rd @ R
    centre2 = centre + np.asarray(centre_shift_m, float).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R2)
    K = np.array(calib.K, float).copy()
    K[0, 0] *= focal_scale
    K[1, 1] *= focal_scale
    return replace(calib, rvec=rvec.reshape(3, 1), tvec=-R2 @ centre2, K=K)


def views_from_layout(layout: Mapping, calibs: Mapping[str, object],
                      reef_cams: Optional[Mapping[str, str]] = None) -> list:
    """Composite layout JSON (web/uploads/composite_layout_<event>.json) plus
    one calibration per camera name -> [View]. ``reef_cams`` maps a camera
    name to the alliance whose REEF it watches (e.g. corner_left -> blue)."""
    reef_cams = dict(reef_cams or {})
    out = []
    for name, cam in (layout.get("cameras") or {}).items():
        if name not in calibs:
            continue
        x, y, w, h = (int(v) for v in cam["crop"])
        out.append(View(name, calibs[name], (x, y), (w, h),
                        tuple(tuple(int(v) for v in m) for m in cam.get("masks") or ()),
                        None, reef_cams.get(name)))
    return out


# ---------------------------------------------------------------- slot geometry


@dataclass
class SlotGeom:
    """One slot as one view sees it. ROI arrays are local to (x0, y0)-(x1, y1)."""
    idx: int
    key: str
    view: str
    facing: float
    depth: float
    poly: np.ndarray          # (K, 2) silhouette hull, panel pixels
    x0: int
    y0: int
    x1: int
    y1: int
    core: np.ndarray          # bool ROI: eroded silhouette, not under a banner
    weight: np.ndarray        # float32 ROI: per-pixel weight (0 outside core)
    ring: np.ndarray          # bool ROI: background ring
    area: float               # silhouette pixels
    eff: float                # sum(weight) / core pixels
    masked_frac: float
    valid: float              # static validity in [0, 1]
    samples: np.ndarray = field(default=None)   # (M, 2) panel points inside the core

    @property
    def wsum(self) -> float:
        return float(self.weight.sum())


def _raster(poly: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    pts = np.round((poly - [x0, y0]) * 16).astype(np.int32)
    cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
    return m


def slot_offset(offsets: Optional[Mapping], view: View, slot) -> Optional[tuple]:
    """Fitted pixel offset for (camera, REEF, level), or None."""
    if not offsets:
        return None
    return offsets.get(f"{view.camera}/{slot.alliance}/{slot.level}")


def silhouette(view: View, slot, n: int = 12, offsets: Optional[Mapping] = None
               ) -> Optional[np.ndarray]:
    """Convex hull of the projected CORAL cylinder, panel pixels; None if any
    rim point is behind the camera / past the lens fold."""
    uv, ok = view.project(slot.coral_points(n), slot_offset(offsets, view, slot))
    if not ok.all() or not np.isfinite(uv).all():
        return None
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)


def static_validity(facing: float, area: float, eff: float, back: bool = False) -> float:
    """How much to trust one camera's read of one slot, before occlusion.
    ``back``: an L4 slot on a face turned away (read over the top)."""
    f_face = BACK_L4_FACTOR if back else float(np.clip((facing - 0.1) / 0.6, 0.15, 1.0))
    f_area = float(min(1.0, area / 300.0))
    return f_face * f_area * float(np.clip(eff, 0.0, 1.0))


def build_geometry(view: View, slots: Sequence, *, facing_min: float = FACING_MIN,
                   erode_px: int = ERODE_PX, overlap_weight: float = OVERLAP_WEIGHT,
                   ring_in: int = RING_IN_PX, ring_out: int = RING_OUT_PX,
                   masked_max: float = MASKED_MAX, min_eff: float = MIN_EFF,
                   extra_overlap_polys: Iterable[np.ndarray] = (),
                   offsets: Optional[Mapping] = None,
                   facing_min_by_level: Optional[Mapping[str, float]] = FACING_MIN_BY_LEVEL,
                   back_pad_px: int = BACK_PAD_PX) -> list:
    """SlotGeom for every slot this view can read.

    Every slot that projects at all (facing or not) contributes to the overlap
    count; only slots facing the camera (> ``facing_min``, or the per-level
    override), fully inside the panel and mostly clear of banner masks are
    returned."""
    W, H = view.size
    cam = view.cam_pos
    pad = ring_out + 2
    polys = {}
    for i, s in enumerate(slots):
        p = silhouette(view, s, offsets=offsets)
        if p is not None:
            polys[i] = p
    count = np.zeros((H + 2 * pad, W + 2 * pad), np.int16)   # padded so ROIs never clip

    def roi_of(p):
        x0 = int(np.floor(p[:, 0].min())) - pad
        y0 = int(np.floor(p[:, 1].min())) - pad
        x1 = int(np.ceil(p[:, 0].max())) + pad + 1
        y1 = int(np.ceil(p[:, 1].max())) + pad + 1
        return x0, y0, x1, y1

    def in_padded(x0, y0, x1, y1):
        return x0 >= -pad and y0 >= -pad and x1 <= W + pad and y1 <= H + pad

    k_back = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * back_pad_px + 1,) * 2)
              if back_pad_px > 0 else None)
    back = {i for i, s in enumerate(slots)
            if cam is not None and rgeo.facing(s, cam) <= facing_min}
    for j, p in enumerate(list(polys.items()) + [(None, np.asarray(q, float)) for q in extra_overlap_polys]):
        i, p = p
        x0, y0, x1, y1 = roi_of(p)
        if not in_padded(x0, y0, x1, y1):
            # Partly outside: clip into the padded canvas.
            x0, y0 = max(x0, -pad), max(y0, -pad)
            x1, y1 = min(x1, W + pad), min(y1, H + pad)
            if x1 <= x0 or y1 <= y0:
                continue
        m = _raster(p, x0, y0, x1 - x0, y1 - y0)
        if i in back and k_back is not None:
            # Back-face CORAL sits a few pixels off the model (the per-level
            # offsets are fitted on front faces): count it over a wider area.
            m = cv2.dilate(m, k_back)
        count[y0 + pad:y1 + pad, x0 + pad:x1 + pad] += m

    banner = view.mask_image()
    k_erode = np.ones((2 * erode_px + 1,) * 2, np.uint8) if erode_px > 0 else None
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_in + 1,) * 2)
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_out + 1,) * 2)
    out = []
    for i, p in polys.items():
        s = slots[i]
        fac = rgeo.facing(s, cam) if cam is not None else 1.0
        fmin = (facing_min_by_level or {}).get(s.level, facing_min)
        if fac <= fmin:
            continue
        if (p[:, 0].min() < 1 or p[:, 1].min() < 1
                or p[:, 0].max() > W - 2 or p[:, 1].max() > H - 2):
            continue
        x0, y0, x1, y1 = roi_of(p)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        sil = _raster(p, x0, y0, x1 - x0, y1 - y0)
        core = cv2.erode(sil, k_erode) if k_erode is not None else sil.copy()
        if core.sum() < 6:
            core = sil.copy()
        # Crop everything to the panel.
        sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        sil, core = sil[sl], core[sl]
        cnt = count[cy0 + pad:cy1 + pad, cx0 + pad:cx1 + pad]
        ban = banner[cy0:cy1, cx0:cx1]
        area = float(sil.sum())
        masked_frac = float((ban & (sil > 0)).sum()) / max(area, 1.0)
        if masked_frac > masked_max:
            continue
        core_b = (core > 0) & ~ban
        weight = np.where(core_b, np.where(cnt > 1, overlap_weight, 1.0), 0.0).astype(np.float32)
        eff = float(weight.sum()) / max(float(core_b.sum()), 1.0)
        if eff < min_eff or core_b.sum() < 4:
            continue
        any_slot = cv2.dilate((cnt > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = ((cv2.dilate(sil, k_out) > 0) & ~(cv2.dilate(sil, k_in) > 0)
                & ~any_slot & ~ban)
        ys, xs = np.nonzero(core_b)
        step = max(1, len(xs) // 24)
        samples = np.stack([xs[::step] + cx0 + 0.5, ys[::step] + cy0 + 0.5], axis=1)
        depth = float(np.linalg.norm(s.coral_center() - cam)) if cam is not None else 0.0
        out.append(SlotGeom(
            idx=i, key=s.key, view=view.name, facing=fac, depth=depth, poly=p,
            x0=cx0, y0=cy0, x1=cx1, y1=cy1, core=core_b, weight=weight, ring=ring,
            area=area, eff=eff, masked_frac=masked_frac,
            valid=static_validity(fac, area, eff, back=fac <= facing_min), samples=samples))
    return out


# ---------------------------------------------------------------- per-frame reads


def white_map(panel_bgr: np.ndarray, s_max: int = WHITE_S_MAX,
              v_min: int = WHITE_V_MIN) -> np.ndarray:
    """float32 0/1 map of white pixels."""
    hsv = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)).astype(np.float32)


def colour_maps(panel_bgr: np.ndarray, purple: bool = False) -> tuple:
    """(white, algae) float32 0/1 maps from one HSV conversion; with
    ``purple`` also a third bool map of REEF-pipe purple."""
    hsv = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = ((s <= WHITE_S_MAX) & (v >= WHITE_V_MIN)).astype(np.float32)
    algae = ((h >= ALGAE_H[0]) & (h <= ALGAE_H[1]) & (s >= ALGAE_S_MIN)
             & (v >= ALGAE_V_MIN)).astype(np.float32)
    if not purple:
        return white, algae
    pipe = (h >= PURPLE_H[0]) & (h <= PURPLE_H[1]) & (s >= PURPLE_S_MIN) & (v >= PURPLE_V_MIN)
    return white, algae, pipe, (s <= LAYER_WHITE_S_MAX) & (v >= LAYER_WHITE_V_MIN)


def layer_maps(white_strict: np.ndarray, algae: np.ndarray, pipe: np.ndarray,
               algae_dilate_px: int = 0) -> tuple:
    """(white, usable) bool maps for layered reads: strict white; usable =
    not REEF-pipe purple and not ALGAE (grown by ``algae_dilate_px`` to take
    in the ball's pale highlights and printed logo)."""
    a = algae > 0
    if algae_dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * algae_dilate_px + 1,) * 2)
        a = cv2.dilate(a.astype(np.uint8), k) > 0
    return white_strict, ~pipe & ~a


def read_fraction(mask: np.ndarray, geoms: Sequence[SlotGeom]) -> np.ndarray:
    """Plain fraction of each geometry's core covered by ``mask``."""
    out = np.zeros(len(geoms), np.float32)
    for j, g in enumerate(geoms):
        roi = mask[g.y0:g.y1, g.x0:g.x1]
        c = roi[g.core]
        out[j] = float(c.mean()) if c.size else 0.0
    return out


def read_white(white: np.ndarray, geoms: Sequence[SlotGeom]) -> tuple:
    """(f_in, f_ring) per geometry: weighted white fraction inside the
    silhouette, and plain white fraction in the background ring."""
    f_in = np.zeros(len(geoms), np.float32)
    f_ring = np.zeros(len(geoms), np.float32)
    for j, g in enumerate(geoms):
        roi = white[g.y0:g.y1, g.x0:g.x1]
        f_in[j] = float((roi * g.weight).sum()) / max(g.wsum, 1e-6)
        r = roi[g.ring]
        f_ring[j] = float(r.mean()) if r.size else 0.0
    return f_in, f_ring


def slot_score(f_in, f_ring, baseline=0.0, ring_gain: float = 0.5):
    """CORAL-present score from the raw white fractions: the silhouette's
    white fraction less the larger of the slot's own baseline and
    ``ring_gain`` x the background ring's white fraction. Not clipped (it
    can go a little negative); the solver's likelihood clips it."""
    f_in = np.asarray(f_in, float)
    bg = np.maximum(np.asarray(baseline, float), ring_gain * np.asarray(f_ring, float))
    return f_in - bg


# ---------------------------------------------------------------- layout


def stripe_columns(frame: np.ndarray, y0: int = 750, y1: int = 985,
                   min_score: float = 60.0) -> list:
    """Column spans of the broadcast's coloured seam stripes in the bottom row:
    saturated and constant down the band. [(x_start, x_end, peak_score)]."""
    band = frame[y0:y1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32).mean(0)
    vstd = band.astype(np.float32).std(0).mean(1)
    score = sat - 2.0 * vstd
    idx = np.nonzero(score > min_score)[0]
    spans = []
    for i in idx:
        if spans and i - spans[-1][1] <= 2:
            spans[-1][1] = int(i)
            spans[-1][2] = max(spans[-1][2], float(score[i]))
        else:
            spans.append([int(i), int(i), float(score[i])])
    return [tuple(s) for s in spans if s[2] >= min_score + 20 or s[1] - s[0] >= 4]


def detect_layout(frame: np.ndarray, standard_seam_x: float, tol: int = 25,
                  max_stripe_frac: float = 0.06) -> dict:
    """Which bottom-row layout a broadcast frame shows.

    ``standard``: the usual two REEF cams with a seam near ``standard_seam_x``.
    ``endgame``: two seams splitting the row in three (left REEF cam, barge
    cam, right REEF cam); returns the outer panels' x extents.
    ``other``: anything else (replays, full-screen graphics). A title card on
    a flat saturated background passes the stripe test almost everywhere, so
    more than ``max_stripe_frac`` of the columns in stripes is "other"."""
    all_spans = stripe_columns(frame)
    if sum(b - a + 1 for a, b, _ in all_spans) > max_stripe_frac * frame.shape[1]:
        return {"layout": "other"}
    spans = [s for s in all_spans if s[1] - s[0] >= 4]
    for (a, b, _) in spans:
        if abs((a + b) / 2 - standard_seam_x) <= tol:
            return {"layout": "standard"}
    W = frame.shape[1]
    left = [s for s in spans if 0.2 * W < (s[0] + s[1]) / 2 < 0.4 * W]
    right = [s for s in spans if 0.6 * W < (s[0] + s[1]) / 2 < 0.8 * W]
    if left and right:
        la, ra = left[0], right[-1]
        return {"layout": "endgame", "left_panel": (0, la[0]),
                "right_panel": (ra[1] + 1, W)}
    return {"layout": "other"}


def register_panel(old_crop: np.ndarray, panel: np.ndarray,
                   old_mask: Optional[np.ndarray] = None, n_features: int = 4000) -> Optional[dict]:
    """Similarity transform panel -> old crop pixels (ORB + RANSAC).

    Robots and CORAL move between the two frames; the REEF, field walls and
    stands do not, and RANSAC keeps those. Returns {"M": 2x3, "inliers",
    "matches", "scale", "rot_deg", "rms_px"} or None."""
    orb = cv2.ORB_create(n_features)
    ga = cv2.cvtColor(old_crop, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    ma = None if old_mask is None else (~old_mask).astype(np.uint8) * 255
    ka, da = orb.detectAndCompute(ga, ma)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da)
    if len(matches) < 20:
        return None
    pb = np.float32([kb[m.queryIdx].pt for m in matches])
    pa = np.float32([ka[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pb, pa, ransacReprojThreshold=2.0,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None
    inl = inl.reshape(-1).astype(bool)
    res = (pb[inl] @ M[:, :2].T + M[:, 2]) - pa[inl]
    return {"M": M, "inliers": int(inl.sum()), "matches": len(matches),
            "scale": float(np.hypot(M[0, 0], M[1, 0])),
            "rot_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
            "rms_px": float(np.sqrt((res ** 2).sum(1).mean())) if inl.any() else float("nan")}


# ---------------------------------------------------------------- occlusion


def robot_box(xy, dims=ROBOT_BOX_M) -> np.ndarray:
    """(8, 3) corners of an axis-aligned robot box standing at field ``xy``."""
    hx, hy, hz = dims[0] / 2, dims[1] / 2, dims[2]
    x, y = float(xy[0]), float(xy[1])
    return np.array([[x + sx * hx, y + sy * hy, z]
                     for z in (0.0, hz) for sx in (-1, 1) for sy in (-1, 1)])


def _points_in_convex(pts: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Bool per point: inside a convex polygon (any winding)."""
    a = hull
    b = np.roll(hull, -1, axis=0)
    e = b - a                                         # (K, 2)
    d = pts[:, None, :] - a[None, :, :]               # (M, K, 2)
    cr = e[None, :, 0] * d[..., 1] - e[None, :, 1] * d[..., 0]
    return np.all(cr >= 0, axis=1) | np.all(cr <= 0, axis=1)


def occlusion_flags(view: View, geoms: Sequence[SlotGeom], robots_xy: Sequence,
                    dims=ROBOT_BOX_M, frac: float = OCCLUDE_FRAC,
                    any_depth: bool = False) -> np.ndarray:
    """Bool per geometry: a robot box between the camera and the slot covers
    at least ``frac`` of the slot's silhouette samples. ``any_depth``: a
    robot BEHIND the slot counts too (a slot seen through the REEF shows
    whatever stands beyond it while it is empty)."""
    occ = np.zeros(len(geoms), bool)
    if not len(robots_xy) or view.cam_pos is None:
        return occ
    cam = view.cam_pos
    hulls = []
    for xy in robots_xy:
        uv, ok = view.project(robot_box(xy, dims))
        if not ok.all():
            continue
        hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        dist = float(np.hypot(xy[0] - cam[0], xy[1] - cam[1]))
        hulls.append((hull, hull.min(0), hull.max(0), dist))
    if not hulls:
        return occ
    for j, g in enumerate(geoms):
        gxy_dist = None
        for hull, lo, hi, dist in hulls:
            if hi[0] < g.x0 or lo[0] > g.x1 or hi[1] < g.y0 or lo[1] > g.y1:
                continue
            if gxy_dist is None:
                # Horizontal distance camera -> slot, comparable to the robot's.
                gxy_dist = g.depth  # 3D, slightly larger than horizontal: errs toward "in front"
            if not any_depth and dist >= gxy_dist - 0.2:
                continue
            if _points_in_convex(g.samples, hull).mean() >= frac:
                occ[j] = True
                break
    return occ


def face_change_flags(scores: np.ndarray, valid: np.ndarray, face_of: Sequence[int],
                      jump: float = FACE_JUMP, min_slots: int = FACE_JUMP_MIN_SLOTS,
                      lookback: int = 10) -> np.ndarray:
    """(T, N) bool: sample t of slot n is part of a whole-face jump.

    Per face, a slot "jumps" at t when its score differs from its median over
    the previous ``lookback`` valid samples by more than ``jump``. When at
    least ``min_slots`` slots of one face jump together, every slot of that
    face is flagged at t: CORAL goes on one branch at a time, a robot's white
    frame sweeps across the whole face."""
    T, N = scores.shape
    flags = np.zeros((T, N), bool)
    face_of = np.asarray(face_of)
    hist = [[] for _ in range(N)]
    for t in range(T):
        jumped = np.zeros(N, bool)
        for n in range(N):
            if not valid[t, n]:
                continue
            h = hist[n]
            if len(h) >= 3 and abs(scores[t, n] - float(np.median(h))) > jump:
                jumped[n] = True
        for f in np.unique(face_of):
            sel = face_of == f
            if jumped[sel].sum() >= min_slots:
                flags[t, sel] = True
        for n in range(N):
            if valid[t, n] and not flags[t, n]:
                hist[n].append(float(scores[t, n]))
                if len(hist[n]) > lookback:
                    hist[n].pop(0)
    return flags


# ---------------------------------------------------------------- fusion


def camera_preference(view: View, slot) -> float:
    """REEF cams get REEF_CAM_PREF for their own REEF's faces seen head-on."""
    if view.reef_cam_for and slot.alliance == view.reef_cam_for and view.cam_pos is not None:
        if rgeo.facing(slot, view.cam_pos) >= REEF_CAM_HEADON:
            return REEF_CAM_PREF
    return 1.0


def fuse(scores: Mapping[str, np.ndarray], weights: Mapping[str, np.ndarray]) -> tuple:
    """Per-view (T, N) scores and weights (NaN / 0 where a view has no read)
    -> fused (T, N) score and total weight."""
    num = None
    den = None
    for v, s in scores.items():
        w = np.nan_to_num(np.asarray(weights[v], float))
        s = np.nan_to_num(np.asarray(s, float))
        num = s * w if num is None else num + s * w
        den = w.copy() if den is None else den + w
    with np.errstate(invalid="ignore", divide="ignore"):
        fused = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
    return fused, den


# ---------------------------------------------------------------- offset fit


def offset_response(white: np.ndarray, g: SlotGeom, radius: int) -> np.ndarray:
    """(2r+1, 2r+1) weighted white fraction of ``g`` shifted by every integer
    (dy, dx) in [-r, r]^2; index [dy + r, dx + r]."""
    pad = np.pad(white, radius)
    region = pad[g.y0:g.y1 + 2 * radius, g.x0:g.x1 + 2 * radius]
    return cv2.matchTemplate(region, g.weight, cv2.TM_CCORR) / max(g.wsum, 1e-6)


def fit_offsets(samples: Iterable, radius: int = 20, shrink: float = 0.002,
                min_full: int = 3) -> dict:
    """Per (camera, REEF, level) pixel offset that best separates full from
    empty slots at instants where the truth is known.

    ``samples``: iterable of (view, white_map, geoms, truth) where ``truth``
    maps a slot key to True/False. The objective per group is mean f_in over
    full slots minus mean over empty slots, less ``shrink`` x the shift length
    (ties go to no shift). Groups with fewer than ``min_full`` full samples
    keep (0, 0). Returns {"camera/alliance/level": (dx, dy)} plus a
    "_gain" entry with the objective gain per group (diagnostic)."""
    acc = {}
    for view, white, geoms, truth in samples:
        for g in geoms:
            if g.key not in truth:
                continue
            al, rest = g.key.split("_")
            k = f"{view.camera}/{al}/{rest[1:]}"
            r = offset_response(white, g, radius)
            a = acc.setdefault(k, {"full": [], "empty": []})
            a["full" if truth[g.key] else "empty"].append(r)
    out, gain = {}, {}
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    pen = shrink * np.hypot(xx, yy)
    for k, a in acc.items():
        if len(a["full"]) < min_full:
            out[k] = (0, 0)
            continue
        obj = np.mean(a["full"], axis=0)
        if a["empty"]:
            obj = obj - np.mean(a["empty"], axis=0)
        obj = obj - pen
        i, j = np.unravel_index(int(np.argmax(obj)), obj.shape)
        out[k] = (int(j - radius), int(i - radius))
        gain[k] = float(obj[i, j] - obj[radius, radius])
    out["_gain"] = gain
    return out


# ---------------------------------------------------------------- layered reads
#
# A slot's silhouette shares pixels with other slots' silhouettes (nearer
# CORAL in front of it, farther CORAL behind it). Whether such a shared pixel
# says anything about THIS slot depends on the other slot's state at that
# moment: while the other slot is empty the pixel shows what lies along the
# ray, so it is evidence; while it is full the pixel is white whether this
# slot is full or not (a nearer CORAL hides it; a farther one shows through
# the gap), so it is not. The pixels of each slot are therefore grouped by
# the set of other slots that cover them, counts are kept per group and per
# frame, and the state masks are applied later, once fill times are known
# (scripts/reef_events.py solves, masks, and solves again).


@dataclass
class Layers:
    """Pixel groups of every slot one view can see, whatever its facing.

    ``pix`` (P,) are flat panel pixel indices, ``gid`` (P,) their group;
    group g belongs to local slot ``group_of[g]`` and is covered by the
    slots where ``cover[g]`` is True (indices into the full slot list)."""
    view: str
    slot_idx: np.ndarray        # (S,) slot-list index of each local slot
    keys: list
    back: np.ndarray            # (S,) bool: face turned away (facing <= FACING_MIN)
    facing: np.ndarray          # (S,)
    depth: np.ndarray           # (S,) camera -> CORAL centre, m
    area: np.ndarray            # (S,) usable silhouette pixels before any masking
    pix: np.ndarray             # (P,) int32
    gid: np.ndarray             # (P,) int32
    group_of: np.ndarray        # (G,) int32 local slot of each group
    cover: np.ndarray           # (G, N) bool
    nearer: np.ndarray          # (S, N) bool: overlapping slot nearer the camera
    geoms: list                 # SlotGeom per local slot (bbox, samples, depth) for occlusion

    @property
    def n_groups(self) -> int:
        return len(self.group_of)


def build_layers(view: View, slots: Sequence, *, offsets: Optional[Mapping] = None,
                 levels: Sequence[str] = ("L2", "L3", "L4"), erode_px: int = ERODE_PX,
                 cover_dilate_px: int = COVER_DILATE_PX, masked_max: float = 0.5,
                 min_px: int = BACK_MIN_USABLE) -> Layers:
    """Layers for every slot of ``levels`` whose silhouette lies inside the
    panel (any facing). Covering silhouettes are grown by ``cover_dilate_px``
    (calibration slack); the slot's own pixels are its eroded silhouette less
    banner masks."""
    W, H = view.size
    N = len(slots)
    cam = view.cam_pos
    nbytes = (N + 7) // 8
    covpack = np.zeros((H, W, nbytes), np.uint8)
    k_dil = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cover_dilate_px + 1,) * 2)
             if cover_dilate_px > 0 else None)
    k_erode = np.ones((2 * erode_px + 1,) * 2, np.uint8) if erode_px > 0 else None
    polys, rois = {}, {}
    for i, s in enumerate(slots):
        p = silhouette(view, s, offsets=offsets)
        if p is None:
            continue
        x0 = int(np.floor(p[:, 0].min())) - cover_dilate_px - 1
        y0 = int(np.floor(p[:, 1].min())) - cover_dilate_px - 1
        x1 = int(np.ceil(p[:, 0].max())) + cover_dilate_px + 2
        y1 = int(np.ceil(p[:, 1].max())) + cover_dilate_px + 2
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        sil = _raster(p, x0, y0, x1 - x0, y1 - y0)
        grown = cv2.dilate(sil, k_dil) if k_dil is not None else sil
        g = grown[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] > 0
        covpack[cy0:cy1, cx0:cx1, i // 8] |= (g.astype(np.uint8) << (7 - i % 8))
        polys[i] = p
        rois[i] = (x0, y0, x1, y1, sil)
    banner = view.mask_image()
    loc, pix_all, gid_all, group_of, covers, geoms = [], [], [], [], [], []
    for i, p in polys.items():
        s = slots[i]
        if s.level not in levels:
            continue
        if p[:, 0].min() < 1 or p[:, 1].min() < 1 or p[:, 0].max() > W - 2 or p[:, 1].max() > H - 2:
            continue
        x0, y0, x1, y1, sil = rois[i]
        core = cv2.erode(sil, k_erode) if k_erode is not None else sil.copy()
        if core.sum() < 6:
            core = sil.copy()
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        sil_c, core_c = sil[sl] > 0, core[sl] > 0
        ban = banner[cy0:cy1, cx0:cx1]
        if (ban & sil_c).sum() > masked_max * max(sil_c.sum(), 1):
            continue
        core_b = core_c & ~ban
        if core_b.sum() < min_px:
            continue
        ys, xs = np.nonzero(core_b)
        ys, xs = ys + cy0, xs + cx0
        bits = covpack[ys, xs].copy()
        bits[:, i // 8] &= np.uint8(0xFF ^ (1 << (7 - i % 8)))        # not covered by itself
        uniq, inv = np.unique(bits, axis=0, return_inverse=True)
        base = len(group_of)
        j = len(loc)
        loc.append(i)
        pix_all.append((ys * W + xs).astype(np.int32))
        gid_all.append((inv.reshape(-1) + base).astype(np.int32))
        for u in uniq:
            group_of.append(j)
            covers.append(np.unpackbits(u)[:N].astype(bool))
        fac = rgeo.facing(s, cam) if cam is not None else 1.0
        depth = float(np.linalg.norm(s.coral_center() - cam)) if cam is not None else 0.0
        step = max(1, len(xs) // 24)
        geoms.append(SlotGeom(
            idx=i, key=s.key, view=view.name, facing=fac, depth=depth, poly=p,
            x0=cx0, y0=cy0, x1=cx1, y1=cy1, core=core_b, weight=core_b.astype(np.float32),
            ring=np.zeros_like(core_b), area=float(sil_c.sum()), eff=1.0, masked_frac=0.0,
            valid=1.0, samples=np.stack([xs[::step] + 0.5, ys[::step] + 0.5], axis=1)))
    S = len(loc)
    slot_idx = np.asarray(loc, np.int32)
    depth = np.array([g.depth for g in geoms])
    cover = np.asarray(covers, bool).reshape(-1, N)
    group_of = np.asarray(group_of, np.int32)
    nearer = np.zeros((S, N), bool)
    all_depth = np.array([float(np.linalg.norm(s.coral_center() - cam)) if cam is not None else 0.0
                          for s in slots])
    for j in range(S):
        ov = cover[group_of == j].any(axis=0)
        nearer[j] = ov & (all_depth < depth[j])
    return Layers(
        view=view.name, slot_idx=slot_idx, keys=[slots[i].key for i in loc],
        back=np.array([g.facing <= FACING_MIN for g in geoms], bool),
        facing=np.array([g.facing for g in geoms]), depth=depth,
        area=np.array([g.core.sum() for g in geoms], float),
        pix=np.concatenate(pix_all) if pix_all else np.zeros(0, np.int32),
        gid=np.concatenate(gid_all) if gid_all else np.zeros(0, np.int32),
        group_of=group_of, cover=cover, nearer=nearer, geoms=geoms)


def layer_pixels(L: Layers, white: np.ndarray, usable: np.ndarray) -> tuple:
    """Per-pixel (white, usable) bools of a Layers' pixels in one frame."""
    return white.reshape(-1)[L.pix] > 0, usable.reshape(-1)[L.pix] > 0


def layer_counts(L: Layers, white_px: np.ndarray, usable_px: np.ndarray) -> tuple:
    """(usable, white) pixel counts per group from per-pixel bools."""
    G = L.n_groups
    u = np.bincount(L.gid, weights=usable_px, minlength=G)
    w = np.bincount(L.gid, weights=usable_px & white_px, minlength=G)
    return u.astype(np.uint16), w.astype(np.uint16)


class PersistBuffer:
    """Per-pixel "white now and white for the next k samples" for one
    Layers, computed k samples late. ``push(n, white_px, usable_px)``
    returns [(n0, white_persist_counts)] for the rows that became final;
    ``flush()`` finalises the rest (with fewer samples to look ahead at)."""

    def __init__(self, L: Layers, k: int = PERSIST_SAMPLES):
        self.L, self.k = L, k
        self.buf = []

    def push(self, n: int, white_px: np.ndarray, usable_px: np.ndarray) -> list:
        out = []
        if self.buf and self.buf[-1][0] != n - 1:
            out = self.flush()
        self.buf.append((n, white_px, usable_px))
        if len(self.buf) > self.k:
            out.append(self._final(0))
            self.buf.pop(0)
        return out

    def _final(self, i: int) -> tuple:
        n0, _, u0 = self.buf[i]
        stay = np.logical_and.reduce([b[1] for b in self.buf[i:]])
        w = np.bincount(self.L.gid, weights=u0 & stay, minlength=self.L.n_groups)
        return n0, w.astype(np.uint16)

    def flush(self) -> list:
        out = [self._final(i) for i in range(len(self.buf))]
        self.buf = []
        return out


def layer_scores(L: Layers, usable: np.ndarray, white: np.ndarray, full: np.ndarray,
                 min_px: int = BACK_MIN_USABLE) -> tuple:
    """State-masked reads of every local slot.

    ``usable``, ``white``: (T, G) counts; ``full``: (T, N) bool state of
    every slot. A group is dropped at t when any slot covering it is full.
    Returns (score (T, S) = white / usable, NaN below ``min_px``; usable
    pixel count (T, S))."""
    usable = np.asarray(usable, np.float32)
    white = np.asarray(white, np.float32)
    blocked = (np.asarray(full, np.float32) @ L.cover.T.astype(np.float32)) > 0     # (T, G)
    keep = ~blocked
    A = np.zeros((L.n_groups, len(L.slot_idx)), np.float32)
    A[np.arange(L.n_groups), L.group_of] = 1.0
    ue = (usable * keep) @ A
    we = (white * keep) @ A
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(ue >= min_px, we / np.maximum(ue, 1.0), np.nan)
    return score, ue


def back_validity(usable_px, factor: float = BACK_VALID, full_px: float = BACK_FULL_USABLE,
                  min_px: int = BACK_MIN_USABLE):
    """Validity of a back-face read from its usable (unmasked) pixel count."""
    u = np.asarray(usable_px, float)
    return np.where(u >= min_px, factor * np.minimum(1.0, u / full_px), 0.0)


# ---------------------------------------------------------------- empirical masks (Noisy-OR)
#
# Fitted per camera from TBA-labelled end-of-AUTO / end-of-match snapshots
# (aligned to the camera's canonical calibration frame). At each candidate
# pixel p near one or more projected slot silhouettes, a Noisy-OR model
#   P(white(p) = 1 | x) = 1 - (1 - b_p) * prod_k (1 - theta_{p,k})^{x_k}
# separates each slot's true visible pixels (including real CORAL lean, gaps
# through the purple REEF structure, and hollow-bore white rings) from static
# background (b_p) and from the true occlusion footprints of nearer slots
# (theta_{p,q} for q != k). Compiled directly into the same Layers structure
# so 10 Hz video reads and endgame panel transforms work unchanged.

EMP_SEARCH_DILATE_PX = 8
EMP_SENS_TH = 0.45
EMP_SENS_MARGIN = 0.35
EMP_COV_TH = 0.08
EMP_COV_MARGIN = 0.06
EMP_BG_MAX = 0.25
EMP_COV_DILATE_PX = 2
EMP_MIN_COMPONENT_PX = 6
EMP_MIN_USABLE = BACK_MIN_USABLE


@dataclass
class EmpiricalMasks:
    """Packed per-pixel empirical sensor and cover masks in calibration pixels.

    ``sensor`` and ``cover`` are (H, W, nbytes) uint8 bit-packed masks where
    bit ``7 - (i % 8)`` of byte ``i // 8`` corresponds to slot index ``i``."""
    camera: str
    size: tuple                   # (W, H) calibration-frame size
    n_slots: int
    n_samples: int
    sensor: np.ndarray            # (H, W, nbytes) uint8
    cover: np.ndarray             # (H, W, nbytes) uint8
    fitted: np.ndarray            # (N,) bool: slot had enough empirical pixels


def _unpack_slot(packed: np.ndarray, idx: int) -> np.ndarray:
    return ((packed[:, :, idx // 8] >> (7 - idx % 8)) & 1).astype(np.uint8)


def _pack_slot(packed: np.ndarray, idx: int, mask_u8: np.ndarray) -> None:
    packed[:, :, idx // 8] |= ((mask_u8 > 0).astype(np.uint8) << (7 - idx % 8))


def _drop_tiny_components(mask_u8: np.ndarray, min_px: int = EMP_MIN_COMPONENT_PX) -> np.ndarray:
    if min_px <= 1 or not mask_u8.any():
        return mask_u8
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    out = np.zeros_like(mask_u8)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= min_px:
            out[lab == k] = 1
    return out


def fit_empirical_masks(
    view: View,
    slots: Sequence,
    samples: Iterable,
    *,
    offsets: Optional[Mapping] = None,
    search_dilate_px: int = EMP_SEARCH_DILATE_PX,
    algae_dilate_px: int = 0,
    sens_th: float = EMP_SENS_TH,
    cov_th: float = EMP_COV_TH,
    bg_max: float = EMP_BG_MAX,
    cov_dilate_px: int = EMP_COV_DILATE_PX,
    em_iters: int = 18,
    min_sensor_px: int = BACK_MIN_USABLE,
) -> EmpiricalMasks:
    """Fit per-pixel Noisy-OR sensor and cover masks for one canonical camera.

    ``samples``: iterable of ``(wstrict, algae, nonblack, truth)`` where
    ``wstrict``, ``algae``, ``nonblack`` are (H, W) bool arrays aligned to
    ``view``'s calibration frame and ``truth`` is (N,) bool occupancy."""
    W, H = view.size
    N = len(slots)
    nbytes = (N + 7) // 8
    banner = view.mask_image()
    k_search = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * search_dilate_px + 1,) * 2)

    cand_slots = [i for i, s in enumerate(slots)
                  if not view.reef_cam_for or s.alliance == view.reef_cam_for]
    search_masks = {}
    for i in cand_slots:
        p = silhouette(view, slots[i], offsets=offsets)
        if p is None:
            continue
        if p[:, 0].min() < 1 or p[:, 1].min() < 1 or p[:, 0].max() > W - 2 or p[:, 1].max() > H - 2:
            continue
        x0 = max(0, int(np.floor(p[:, 0].min())) - search_dilate_px - 1)
        y0 = max(0, int(np.floor(p[:, 1].min())) - search_dilate_px - 1)
        x1 = min(W, int(np.ceil(p[:, 0].max())) + search_dilate_px + 2)
        y1 = min(H, int(np.ceil(p[:, 1].max())) + search_dilate_px + 2)
        m = _raster(p, x0, y0, x1 - x0, y1 - y0)
        m = (cv2.dilate(m, k_search) > 0) & ~banner[y0:y1, x0:x1]
        if m.any():
            search_masks[i] = (x0, y0, x1, y1, m)

    k_alg = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * algae_dilate_px + 1,) * 2)
             if algae_dilate_px > 0 else None)
    Y_list, U_list, X_list = [], [], []
    for ws, alg, nonblack, tr in samples:
        a = np.asarray(alg, bool)
        if k_alg is not None:
            a = cv2.dilate(a.astype(np.uint8), k_alg) > 0
        Y_list.append(np.asarray(ws, bool))
        U_list.append(~a & np.asarray(nonblack, bool) & ~banner)
        X_list.append(np.asarray(tr, bool))

    sensor_pack = np.zeros((H, W, nbytes), np.uint8)
    cover_pack = np.zeros((H, W, nbytes), np.uint8)
    fitted = np.zeros(N, bool)
    if not Y_list or not search_masks:
        return EmpiricalMasks(view.camera, (W, H), N, len(Y_list), sensor_pack, cover_pack, fitted)

    Y = np.stack(Y_list, axis=0)
    U = np.stack(U_list, axis=0)
    X = np.stack(X_list, axis=0).astype(np.float32)

    active_ids = sorted(search_masks)
    slot_map = np.zeros((H, W, len(active_ids)), bool)
    for k_idx, si in enumerate(active_ids):
        x0, y0, x1, y1, m = search_masks[si]
        slot_map[y0:y1, x0:x1, k_idx] = m
    ys, xs = np.nonzero(slot_map.any(axis=2))
    P = len(ys)
    Yp = Y[:, ys, xs].astype(np.float32)
    Up = U[:, ys, xs].astype(np.float32)
    Cpk = slot_map[ys, xs, :]
    Xa = X[:, active_ids]

    eps = 1e-6
    b = np.full(P, 0.05, np.float32)
    theta = np.where(Cpk, 0.35, 0.0).astype(np.float32)
    u_sum = Up.sum(axis=0)
    den_k = Up.T @ Xa
    for _ in range(em_iters):
        log_q = np.log(np.clip(1.0 - theta, eps, 1.0))
        log_q0 = Xa @ log_q.T + np.log(np.clip(1.0 - b, eps, 1.0))[None, :]
        p1 = np.clip(1.0 - np.exp(log_q0), eps, 1.0)
        r = (Yp * Up) / p1
        b = np.clip((r.sum(axis=0) * b + 0.05) / (u_sum + 1.0), eps, 0.99)
        num_k = (r.T @ Xa) * theta
        theta = np.where(Cpk, np.clip((num_k + 0.05) / (den_k + 1.2), 0.0, 0.99), 0.0)

    sens_pk = (theta >= sens_th) & ((theta - b[:, None]) >= EMP_SENS_MARGIN) & (b[:, None] <= bg_max)
    cov_pk = (theta >= cov_th) & ((theta - b[:, None]) >= EMP_COV_MARGIN)
    k_cd = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cov_dilate_px + 1,) * 2)
            if cov_dilate_px > 0 else None)

    for k_idx, si in enumerate(active_ids):
        sm = np.zeros((H, W), np.uint8)
        sm[ys, xs] = sens_pk[:, k_idx].astype(np.uint8)
        sm = _drop_tiny_components(sm, EMP_MIN_COMPONENT_PX)
        if int(sm.sum()) >= min_sensor_px:
            _pack_slot(sensor_pack, si, sm)
            fitted[si] = True
        cm = np.zeros((H, W), np.uint8)
        cm[ys, xs] = cov_pk[:, k_idx].astype(np.uint8)
        cm = _drop_tiny_components(cm, EMP_MIN_COMPONENT_PX)
        if k_cd is not None and cm.any():
            cm = cv2.dilate(cm, k_cd)
        if cm.any():
            _pack_slot(cover_pack, si, cm)

    return EmpiricalMasks(view.camera, (W, H), N, len(Y_list), sensor_pack, cover_pack, fitted)


def build_layers_empirical(
    view: View,
    slots: Sequence,
    emp: EmpiricalMasks,
    *,
    offsets: Optional[Mapping] = None,
    levels: Sequence[str] = ("L2", "L3", "L4"),
    erode_px: int = ERODE_PX,
    cover_dilate_px: int = COVER_DILATE_PX,
    masked_max: float = 0.5,
    min_px: int = EMP_MIN_USABLE,
) -> Layers:
    """Build ``Layers`` from fitted ``EmpiricalMasks``, warping into endgame
    panels via ``view.xform`` when present, and falling back to the geometric
    silhouette for any slot that was not empirically fitted."""
    W, H = view.size
    N = len(slots)
    cam = view.cam_pos
    nbytes = (N + 7) // 8
    banner = view.mask_image()

    def warp_u8(m_calib: np.ndarray) -> np.ndarray:
        if view.xform is None and m_calib.shape == (H, W):
            return m_calib
        if view.xform is None:
            return cv2.resize(m_calib, (W, H), interpolation=cv2.INTER_NEAREST)
        return cv2.warpAffine(m_calib, view.xform, (W, H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Geometric silhouettes for fallback slots & fallback cover.
    k_dil = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cover_dilate_px + 1,) * 2)
             if cover_dilate_px > 0 else None)
    k_erode = np.ones((2 * erode_px + 1,) * 2, np.uint8) if erode_px > 0 else None

    covpack = np.zeros((H, W, nbytes), np.uint8)
    polys = {}
    for i, s in enumerate(slots):
        p = silhouette(view, s, offsets=offsets)
        if p is not None:
            polys[i] = p
        if i < emp.n_slots and emp.fitted[i]:
            cm = warp_u8(_unpack_slot(emp.cover, i))
            if cm.any():
                _pack_slot(covpack, i, cm)
        elif p is not None:
            x0 = int(np.floor(p[:, 0].min())) - cover_dilate_px - 1
            y0 = int(np.floor(p[:, 1].min())) - cover_dilate_px - 1
            x1 = int(np.ceil(p[:, 0].max())) + cover_dilate_px + 2
            y1 = int(np.ceil(p[:, 1].max())) + cover_dilate_px + 2
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx1 > cx0 and cy1 > cy0:
                sil = _raster(p, x0, y0, x1 - x0, y1 - y0)
                grown = cv2.dilate(sil, k_dil) if k_dil is not None else sil
                g = grown[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] > 0
                covpack[cy0:cy1, cx0:cx1, i // 8] |= (g.astype(np.uint8) << (7 - i % 8))

    loc, pix_all, gid_all, group_of, covers, geoms = [], [], [], [], [], []
    for i, s in enumerate(slots):
        if s.level not in levels:
            continue
        if view.reef_cam_for and s.alliance != view.reef_cam_for:
            continue
        p = polys.get(i)
        use_emp = i < emp.n_slots and bool(emp.fitted[i])
        core_full = None
        if use_emp:
            sm = warp_u8(_unpack_slot(emp.sensor, i)) > 0
            if sm.any():
                if (banner & sm).sum() > masked_max * max(sm.sum(), 1):
                    continue
                core_full = sm & ~banner
        if core_full is None or int(core_full.sum()) < min_px:
            # Geometric fallback
            if p is None:
                continue
            if p[:, 0].min() < 1 or p[:, 1].min() < 1 or p[:, 0].max() > W - 2 or p[:, 1].max() > H - 2:
                continue
            x0 = max(0, int(np.floor(p[:, 0].min())) - 1)
            y0 = max(0, int(np.floor(p[:, 1].min())) - 1)
            x1 = min(W, int(np.ceil(p[:, 0].max())) + 2)
            y1 = min(H, int(np.ceil(p[:, 1].max())) + 2)
            sil = _raster(p, x0, y0, x1 - x0, y1 - y0)
            core = cv2.erode(sil, k_erode) if k_erode is not None else sil.copy()
            if core.sum() < 6:
                core = sil.copy()
            if (banner[y0:y1, x0:x1] & (sil > 0)).sum() > masked_max * max(int(sil.sum()), 1):
                continue
            core_full = np.zeros((H, W), bool)
            core_full[y0:y1, x0:x1] = (core > 0) & ~banner[y0:y1, x0:x1]
            if int(core_full.sum()) < min_px:
                continue

        ys, xs = np.nonzero(core_full)
        cx0, cy0 = int(xs.min()), int(ys.min())
        cx1, cy1 = int(xs.max()) + 1, int(ys.max()) + 1
        core_b = core_full[cy0:cy1, cx0:cx1]
        bits = covpack[ys, xs].copy()
        bits[:, i // 8] &= np.uint8(0xFF ^ (1 << (7 - i % 8)))
        uniq, inv = np.unique(bits, axis=0, return_inverse=True)
        base = len(group_of)
        j = len(loc)
        loc.append(i)
        pix_all.append((ys * W + xs).astype(np.int32))
        gid_all.append((inv.reshape(-1) + base).astype(np.int32))
        for u in uniq:
            group_of.append(j)
            covers.append(np.unpackbits(u)[:N].astype(bool))
        fac = rgeo.facing(s, cam) if cam is not None else 1.0
        depth = float(np.linalg.norm(s.coral_center() - cam)) if cam is not None else 0.0
        step = max(1, len(xs) // 24)
        poly_use = p if p is not None else np.array([[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]], float)
        geoms.append(SlotGeom(
            idx=i, key=s.key, view=view.name, facing=fac, depth=depth, poly=poly_use,
            x0=cx0, y0=cy0, x1=cx1, y1=cy1, core=core_b, weight=core_b.astype(np.float32),
            ring=np.zeros_like(core_b), area=float(len(xs)), eff=1.0, masked_frac=0.0,
            valid=1.0, samples=np.stack([xs[::step] + 0.5, ys[::step] + 0.5], axis=1)))

    S = len(loc)
    slot_idx = np.asarray(loc, np.int32)
    depth = np.array([g.depth for g in geoms])
    cover = np.asarray(covers, bool).reshape(-1, N)
    group_of = np.asarray(group_of, np.int32)
    nearer = np.zeros((S, N), bool)
    all_depth = np.array([float(np.linalg.norm(s.coral_center() - cam)) if cam is not None else 0.0
                          for s in slots])
    for j in range(S):
        ov = cover[group_of == j].any(axis=0)
        nearer[j] = ov & (all_depth < depth[j])
    return Layers(
        view=view.name, slot_idx=slot_idx, keys=[slots[i].key for i in loc],
        back=np.array([g.facing <= FACING_MIN for g in geoms], bool),
        facing=np.array([g.facing for g in geoms]), depth=depth,
        area=np.array([g.core.sum() for g in geoms], float),
        pix=np.concatenate(pix_all) if pix_all else np.zeros(0, np.int32),
        gid=np.concatenate(gid_all) if gid_all else np.zeros(0, np.int32),
        group_of=group_of, cover=cover, nearer=nearer, geoms=geoms)


def save_empirical_masks(path, masks_by_cam: Mapping[str, EmpiricalMasks]) -> None:
    """Save {camera: EmpiricalMasks} to a single compressed .npz file."""
    arrays = {"cameras": np.array(sorted(masks_by_cam))}
    for cam, em in masks_by_cam.items():
        arrays[f"{cam}__size"] = np.array(em.size, np.int32)
        arrays[f"{cam}__n_slots"] = np.array(em.n_slots, np.int32)
        arrays[f"{cam}__n_samples"] = np.array(em.n_samples, np.int32)
        arrays[f"{cam}__sensor"] = em.sensor
        arrays[f"{cam}__cover"] = em.cover
        arrays[f"{cam}__fitted"] = em.fitted
    np.savez_compressed(path, **arrays)


def load_empirical_masks(path) -> dict:
    """Load {camera: EmpiricalMasks} saved by ``save_empirical_masks``."""
    d = np.load(path, allow_pickle=False)
    out = {}
    for cam in (str(c) for c in d["cameras"]):
        sz = d[f"{cam}__size"]
        out[cam] = EmpiricalMasks(
            camera=cam, size=(int(sz[0]), int(sz[1])),
            n_slots=int(d[f"{cam}__n_slots"]),
            n_samples=int(d[f"{cam}__n_samples"]),
            sensor=np.array(d[f"{cam}__sensor"]),
            cover=np.array(d[f"{cam}__cover"]),
            fitted=np.array(d[f"{cam}__fitted"], bool),
        )
    return out
