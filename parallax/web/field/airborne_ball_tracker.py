"""Adaptive high-Hz (60 Hz) ballistic airborne ball tracker & shot counter.

Only wakes up when ``FuelLaunchDetector`` flags an active or candidate shooter /
passer (staying at 0 ms/frame when no robot is launching). Once triggered, it
tracks individual airborne FUEL balls across consecutive 1/60 s frames (or
de-interlaced half-fields on 30i-in-60p broadcasts) inside a lightweight union
ROI covering active launch corridors + the 3-D projected HUB top hopper entrance:

  1. Extracts moving yellow airborne blobs in the ROI (handling both 30i
     interlaced half-fields with near-duplicate frame skipping, and true
     progressive 60p frames).
  2. Links detections frame-to-frame with a 2-D ballistic predictor
     (``u' = u + vu*dt``, ``v' = v + vv*dt + 0.5*g_px*dt^2``, with ``g_px``
     derived directly from the calibrated camera's vertical pixel/metre scale).
  3. Traces each ball's initial trajectory backward to the launching robot's
     top edge to identify **who shot it** — and explicitly flags
     ``ambiguous=True`` when two same-alliance shooters overlap along the
     launch ray so downstream attribution knows visual separation isn't
     feasible.
  4. Projects the 3-D HUB top hopper opening into each view with a generous
     acceptance margin: any ball arcing relatively near the top hopper entrance
     is assumed to go in (``hub_bound=True``) and counted toward per-robot shot
     counts, fire rates (balls/s), and total balls in the air.
"""
from __future__ import annotations

import bisect
from collections import deque
import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from web.field.floor_fuel import FloorFuelConfig, ViewSpec, score_yellow_fuel
from web.field.fuel_launch import (
    FuelLaunchConfig,
    ProjectionMemo,
    _absdiff_max,
    _hub_targets_2026,
    _yellow_candidates,
    ge_u8,
    interlace_vote,
    is_interlaced_frame,
    sparse_components,
)
from web.field.occlusion import occluded_by_hub
from web.field.pass_gate import BallisticCam, PassGateConfig, evaluate_pass, event_obs


@dataclass
class AirborneTrackerConfig:
    # Airborne yellow chroma (slightly softer than carpet fuel to catch motion blur)
    hue_lo_0: float = 15.0
    hue_lo_1: float = 19.0
    hue_hi_1: float = 37.0
    hue_hi_0: float = 43.0
    sat_lo: float = 50.0
    sat_hi: float = 110.0
    val_lo: float = 60.0
    val_hi: float = 115.0
    lab_b_lo: float = 136.0
    lab_b_hi: float = 154.0
    lab_a_hi_1: float = 148.0
    lab_a_hi_0: float = 165.0

    # High-Hz motion & blob geometry
    motion_diff_min: float = 19.0
    yellow_on_thresh: float = 0.28
    yellow_off_max: float = 0.22
    yellow_delta_min: float = 0.14    # allows tight streams where ball #2 enters behind ball #1
    blob_area_min_px: float = 6.0
    blob_area_max_px: float = 1400.0
    blob_max_aspect: float = 4.5
    ball_diam_m: float = 0.15

    # Adaptive high-Hz gating & interlaced duplicate handling
    target_hz: float = 60.0           # max tracking rate (capped at video_fps when lower, e.g. 24/30 fps)
    trigger_shoot_thresh: float = 0.24
    trigger_pass_thresh: float = 0.22
    hold_after_s: float = 0.80        # keep tracking at high Hz after last trigger so balls reach hub
    lookback_s: float = 0.22          # ring buffer replayed on burst start
    duplicate_frame_diff_max: float = 1.20

    # Ballistic multi-ball tracker (image space, px & px/s)
    gravity_mps2: float = 9.81
    default_px_per_m: float = 72.0
    base_gate_px: float = 24.0
    speed_gate_frac: float = 0.48
    max_speed_px_s: float = 2800.0
    min_track_hits: int = 4           # >=4 consecutive 60 Hz hits (~67 ms) kills noise fragments
    min_displacement_px: float = 34.0
    max_missed_steps: int = 4         # ~67 ms coasting across crossings / trusses (prevents track splits)
    pos_alpha: float = 0.65
    vel_alpha: float = 0.45
    main_only_high_hz: bool = True    # track at 60 Hz on main view (4x faster & eliminates multi-cam double counts)

    # 3-D HUB top hopper entrance & shooter ownership
    hub_rim_z_m: float = 1.85
    hub_rim_radius_m: float = 0.62
    hopper_tol_mult: float = 1.65     # generous acceptance around top hopper entrance
    hopper_min_radius_px: float = 38.0
    hopper_extrap_s: float = 0.72     # forward ballistic lookahead into hopper entrance (covers high arcs)
    corridor_up_m: float = 3.60
    origin_max_d_norm: float = 1.85
    origin_ambig_margin: float = 0.45  # 2nd same-alliance shooter within 0.45*bw along backward ray => ambiguous
    min_launch_rise_px: float = 12.0   # ball must genuinely arc upward (kills hub-exit falling balls!)
    min_launch_rise_px_s: float = 85.0
    dedup_window_s: float = 0.055     # dedup cross-view duplicates (same-view requires spatial overlap)
    # Volley mates (diagnostics only): a same-view, same-robot track starting
    # within 0.035 s of an emitted launch is dropped as a fragment split, but a
    # drum's side-by-side balls look exactly like that. A dropped track whose
    # start is >= this many ball diameters from the kept launch's start counts
    # as a distinct ball (``volley`` on the kept event), a closer one as a
    # fragment (``frag``). Counts and emitted events are unchanged.
    volley_min_sep_bd: float = 0.7

    # Corner-camera evidence (main_only_high_hz=False, knob airborne_corner_views):
    # corner views are tracked at the same rate, but their balls are NOT counted
    # (counting stays on the main view, so totals are unchanged). Each corner
    # ball's per-robot origin costs are fused into the overlapping main balls:
    # the shooter must explain the ball in BOTH views, which separates robots
    # that overlap along the main camera's line of sight (2026cur qm102 auto:
    # 254 near-rail credited to 9023 by the wall).
    corner_fusion_window_s: float = 0.15   # |t_launch(main) - t_launch(corner)|
    corner_miss_cost: float = 1.2         # robot in the corner's view but no corner ball supports it
    corner_unseen_cost: float = 0.0       # robot outside the corner's view: no evidence either way
    corner_cand_max_cost: float = 3.0     # candidates kept per ball (origin cost <= this)
    fusion_zone_penalty: float = 1.0      # hub ball credited to a robot past the shooting zone

    # Stream floor ("a robot can't shoot downward", knob airborne_stream_floor):
    # a volley is a column of rising balls, and the tracker often picks a ball up
    # only mid-air (dense stream, clutter by the hopper). Traced back alone, that
    # fragment lands on the first box it passes, often a robot farther back that
    # sits higher in the image (2026cur qm102 auto: 254's column passes 9023).
    # So follow the ball's backward path down through the rising balls seen just
    # before it; the lowest of them is the stream floor. A robot whose launch
    # point (box top) is above the floor can't be the shooter, and the trace also
    # runs from the floor, so the robot at the bottom of the column is reachable.
    stream_floor: bool = False
    stream_floor_window_s: float = 0.60     # rising balls seen this long before the ball
    stream_floor_corridor_px: float = 14.0  # half-width of the backward corridor ...
    stream_floor_corridor_frac: float = 0.12  # ... widening per px of backward reach
    stream_floor_gap_px: float = 45.0       # max gap between chained stream points
    stream_floor_margin_frac: float = 0.5   # box top may sit this * box height above the floor
    stream_floor_min_rise_px_s: float = 120.0  # only rising balls (image-up speed) count
    # Search corridors around EVERY robot of an alliance once any of its robots
    # is launching, not only the robots the launch detector flags. A shooter it
    # misses (no box in the view, so a projected box off its real spot) keeps
    # its corridor; otherwise the lower part of its volley is never searched
    # (2026cur qm102 auto: only 9023 flagged, region ended above 254's hopper).
    roi_alliance_wide: bool = False
    # Hidden-shooter hub rule (knob airborne_hidden_shooter): a robot whose ground
    # point this view sees through its own alliance's HUB (2-D hub shadow,
    # occlusion.occluded_by_hub) shoots balls that first appear over the hub's
    # top edge (2026cur: 254 parks behind its own hub, 12% of its zone time).
    # For such a robot the hopper rejection and the target alignment check are
    # skipped (both exist to keep exactly these balls off the robot in front),
    # and the backward trace may meet its column anywhere from its hidden box top
    # up to the hub's projected top edge. hidden_shooter_penalty is added to its
    # cost so a visible robot with an equally good trace keeps the ball.
    hidden_shooter: bool = False
    hidden_shooter_penalty: float = 0.25
    hidden_shooter_top_margin_frac: float = 0.5   # band reaches this * box height above the hub top
    hidden_shooter_emerge_px: float = 40.0        # ball's first point at most this far below the hub top
    # Pass gate (knob airborne_pass_gate, web/field/pass_gate.py): a ball is a
    # "passing" candidate when its robot stands outside its own alliance zone,
    # which alone also counted carpet-rolling, hopper-jostling and ball-hopping
    # tracks (2026cur f1m1: 897 "passes", nearly all floor balls). With the gate
    # on, a passing ball must also fly: a robust image parabola with
    # gravity-like curvature, a 3-D arc launched from its robot (speed, upward
    # speed) that lands in or near its own alliance zone. A ball that fails
    # becomes kind "airborne" (counted as neither a pass nor a shot) and keeps
    # the failed stage in ``CountedBallEvent.pass_gate``. Shots are never
    # gated; a hub-bound passing candidate is judged like any other (see
    # ``_apply_pass_gate``). Needs a pose calibration (not homography).
    pass_gate: bool = True
    pass_gate_cfg: PassGateConfig = field(default_factory=PassGateConfig)
    # Zone visitor rule (knob airborne_zone_visitor): a robot standing in the
    # OPPONENT's alliance zone (a defender) can only be the origin of a ball
    # that leaves that zone. The origin is picked from a ball's first ~33 ms
    # by the nearest box along its backward path, so a defender in contact
    # with a shooter takes that shooter's HUB shots; as the defender's they are
    # "passing" candidates, fail the pass gate and count for nobody (2026cur,
    # teleop, defender within 1.6 m of an in-zone opponent: ~1,100 such balls
    # next to ~4,600 shots left with the shooters). With the rule on, a ball
    # credited to such a visitor that is bound for the zone's HUB (the
    # hub_bound image test, against the home hub) and does not leave the zone
    # is given to the best home-alliance candidate of the backward trace, as a
    # hub-bound shot. It leaves the zone (and stays the visitor's: defenders do
    # lob fuel out of the zone) when its track is seen past that hub on the
    # midfield side (98% of real shots end at the hub), or when its arc peaks
    # past the hub: a ball still climbing over the hub is not dropping into it
    # (3.6% of real shots read that way). With no home candidate it stays as it
    # was. The visitor's key goes to ``CountedBallEvent.visitor``.
    zone_visitor_rule: bool = True
    zone_visitor_margin_m: float = 0.85       # "in the zone" reaches this far past its line (the shooting-zone edge)
    zone_visitor_past_hub_frac: float = 1.0   # track ends > this many hopper half-widths past the hub centre: it left the zone
    zone_visitor_apex_past_frac: float = 0.5  # arc apex > this many half-widths past the hub centre: flying over, it left the zone

    def to_dict(self) -> dict:
        return asdict(self)


def _air_cfg(cfg: AirborneTrackerConfig) -> FloorFuelConfig:
    return FloorFuelConfig(
        hue_lo_0=cfg.hue_lo_0, hue_lo_1=cfg.hue_lo_1,
        hue_hi_1=cfg.hue_hi_1, hue_hi_0=cfg.hue_hi_0,
        sat_lo=cfg.sat_lo, sat_hi=cfg.sat_hi,
        val_lo=cfg.val_lo, val_hi=cfg.val_hi,
        lab_b_lo=cfg.lab_b_lo, lab_b_hi=cfg.lab_b_hi,
        lab_a_hi_1=cfg.lab_a_hi_1, lab_a_hi_0=cfg.lab_a_hi_0,
    )


@dataclass
class CountedBallEvent:
    """One confirmed airborne ball counted at high Hz."""
    event_id: int
    t_launch: float
    t_end: float
    view: str
    kind: str                          # "shooting" | "passing" | "airborne"
    alliance: Optional[str]
    robot: Optional[str]
    ambiguous: bool
    hub_bound: bool
    min_hopper_norm_dist: float
    multiplicity: int = 1
    hits: int = 0
    origin_cost: float = 9.99
    points_uv: list[list[int]] = field(default_factory=list)
    robot_pos: Optional[list[float]] = None
    robot_pos_alliance: Optional[list[float]] = None
    # Raw (unsmoothed) blob detections [t_ms since t_launch, u, v], every hit:
    # exact 60 Hz timing for offline 3-D re-attribution (scripts/reattribute_shots.py).
    obs: list[list[int]] = field(default_factory=list)
    # Per-robot origin costs from the backward trace: [[robot, cost, x, y], ...]
    cands: list[list] = field(default_factory=list)
    robot_main: Optional[str] = None      # main-view pick before corner fusion
    fusion: Optional[str] = None          # "confirmed" | "reassigned" | None
    robot_live: Optional[str] = None      # live key, when finalize relabelled ``robot``
    hidden: list[str] = field(default_factory=list)   # candidates scored by the hidden-shooter hub rule
    # Pass gate verdict for a passing candidate: "pass" (kept as "passing") or
    # the failed stage (kind became "airborne"); None = not gated.
    pass_gate: Optional[str] = None
    # Volley mates (diagnostics; see AirborneConfig.volley_min_sep_bd): same-
    # instant same-robot tracks dropped as fragments of this launch, split into
    # distinct balls (start >= volley_min_sep_bd ball diameters away) and close
    # fragments; volley_sep_bd = the largest distinct-ball separation.
    volley: int = 0
    volley_sep_bd: float = 0.0
    frag: int = 0
    # Zone visitor rule: the opponent-alliance robot standing in this ball's
    # alliance zone that the backward trace picked first (the ball flew at the
    # zone's HUB, so it went to ``robot``); None = rule did not move the ball.
    visitor: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Mapping) -> "CountedBallEvent":
        """Inverse of to_dict (offline re-fusion of a saved floor_fuel doc)."""
        return cls(
            event_id=int(d["id"]), t_launch=float(d["t_launch"]), t_end=float(d["t_end"]),
            view=d.get("view", "main"), kind=d.get("kind", "shooting"),
            alliance=d.get("alliance"), robot=d.get("robot"),
            ambiguous=bool(d.get("ambiguous")), hub_bound=bool(d.get("hub_bound")),
            min_hopper_norm_dist=float(d.get("hopper_dist", 99.0)),
            multiplicity=int(d.get("mult") or 1), hits=int(d.get("hits") or 0),
            points_uv=list(d.get("pts") or ()), robot_pos=d.get("robot_pos"),
            robot_pos_alliance=d.get("robot_pos_alliance"), obs=list(d.get("obs") or ()),
            cands=list(d.get("cands") or ()), robot_main=d.get("robot_main"),
            fusion=d.get("fusion"), robot_live=d.get("robot_live"),
            hidden=list(d.get("hidden") or ()),
            pass_gate=d.get("pass_gate"),
            volley=int(d.get("volley") or 0),
            volley_sep_bd=float(d.get("volley_sep_bd") or 0.0),
            frag=int(d.get("frag") or 0),
            visitor=d.get("visitor"),
        )

    def to_dict(self) -> dict:
        d = {
            "id": int(self.event_id),
            "t_launch": round(float(self.t_launch), 3),
            "t_end": round(float(self.t_end), 3),
            "view": self.view,
            "kind": self.kind,
            "alliance": self.alliance,
            "robot": self.robot,
            "ambiguous": bool(self.ambiguous),
            "hub_bound": bool(self.hub_bound),
            "hopper_dist": round(float(self.min_hopper_norm_dist), 3),
            "mult": int(self.multiplicity),
            "hits": int(self.hits),
        }
        if self.robot_pos is not None:
            d["robot_pos"] = self.robot_pos
        if self.robot_pos_alliance is not None:
            d["robot_pos_alliance"] = self.robot_pos_alliance
        if self.points_uv:
            d["pts"] = self.points_uv
        if self.obs:
            d["obs"] = self.obs
        if self.cands:
            d["cands"] = self.cands
        if self.fusion is not None:
            d["fusion"] = self.fusion
            d["robot_main"] = self.robot_main
        if self.robot_live is not None:
            d["robot_live"] = self.robot_live
        if self.hidden:
            d["hidden"] = list(self.hidden)
        if self.pass_gate is not None:
            d["pass_gate"] = self.pass_gate
        if self.volley:
            d["volley"] = int(self.volley)
            d["volley_sep_bd"] = round(float(self.volley_sep_bd), 2)
        if self.frag:
            d["frag"] = int(self.frag)
        if self.visitor is not None:
            d["visitor"] = self.visitor
        return d


@dataclass
class _BallTrack:
    track_id: int
    view: str
    u: float
    v: float
    vu: float = 0.0
    vv: float = 0.0
    g_px: float = 700.0
    area_px: float = 40.0
    hits: int = 1
    missed: int = 0
    t_first: float = 0.0
    t_last: float = 0.0
    points: list[tuple[float, float, float]] = field(default_factory=list)
    obs: list[tuple[float, float, float]] = field(default_factory=list)   # raw (t, u, v) blob hits
    origin_robot: Optional[str] = None
    origin_alliance: Optional[str] = None
    origin_kind: str = "airborne"
    origin_cost: float = 9.99
    origin_ambiguous: bool = False
    origin_xy: Optional[tuple[float, float]] = None
    origin_cands: list = field(default_factory=list)   # [(robot, cost, x, y)] sorted
    origin_hidden: list = field(default_factory=list)  # hidden-shooter candidates (hub rule)
    hub_bound: bool = False
    hub_alliance: Optional[str] = None
    min_hopper_dist: float = 99.0
    # Zone visitor rule: closest approach to the HUB of the zone the origin
    # robot is visiting (same measure as min_hopper_dist, other alliance's hub).
    home_hub_dist: float = 99.0
    emitted: bool = False


class AirborneBallTracker:
    """Adaptive high-Hz multi-ball ballistic tracker for shooting & passing."""

    def __init__(
        self,
        field_dims: tuple[float, float],
        views: Sequence[ViewSpec],
        cfg: Optional[AirborneTrackerConfig] = None,
        prisms: Sequence = (),
        alliance_zone_x: Optional[float] = None,
        video_fps: Optional[float] = None,
    ):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or AirborneTrackerConfig()
        self.video_fps: float = float(self.cfg.target_hz)
        self.effective_hz: float = float(self.cfg.target_hz)
        self.set_video_fps(video_fps)
        self.views: dict[str, ViewSpec] = {v.name: v for v in views}
        self.alliance_zone_x = float(alliance_zone_x) if alliance_zone_x is not None else 4.03
        self.hub_targets = _hub_targets_2026((self.L, self.W), prisms, self.cfg.hub_rim_z_m)

        # Precompute projected 3-D hopper top opening ellipses & vertical pixel/m scale per view
        self._hopper_regions: dict[str, dict[str, tuple[float, float, float, float]]] = {}
        self._view_px_per_m: dict[str, float] = {}
        for vname, vspec in self.views.items():
            self._hopper_regions[vname] = self._compute_hopper_regions(vspec)
            self._view_px_per_m[vname] = self._estimate_px_per_m(vspec)

        # Hidden-shooter hub rule: each alliance's hub prism, each view's camera
        # ground point and each hub's projected silhouette (image hull).
        self._hub_prism_by_al: dict[str, object] = {}
        for pr in prisms or ():
            c = np.asarray(pr.footprint, float).mean(axis=0)
            self._hub_prism_by_al["blue" if c[0] < self.L * 0.5 else "red"] = pr
        self._cam_xy: dict[str, tuple[float, float]] = {}
        self._hub_sil: dict[str, dict[str, np.ndarray]] = {}
        if self.cfg.hidden_shooter and self._hub_prism_by_al:
            for vname, vspec in self.views.items():
                try:
                    cc = vspec.cal.camera_center
                except Exception:
                    cc = None
                if cc is None:
                    continue
                self._cam_xy[vname] = (float(cc[0]), float(cc[1]))
                self._hub_sil[vname] = self._compute_hub_silhouettes(vspec)
        self._hidden_cache: dict[tuple, bool] = {}
        # Robot fallback boxes / target pixels: the same robots are projected for
        # every ball track on every field step until the next analysis frame.
        self._proj = ProjectionMemo()
        self.hidden_stats: dict[str, int] = {"cands": 0, "won": 0}
        self._gate_cams: dict[str, Optional[BallisticCam]] = {}
        self.zone_visitor_stats: dict[str, int] = self._zone_visitor_zero()
        self._hub_out: dict[tuple, float] = {}      # (view, alliance) -> image-u sign toward midfield

        self._tracks: dict[str, dict[int, _BallTrack]] = {vname: {} for vname in self.views}
        self._next_track_id: int = 1
        self._next_event_id: int = 1

        # High-Hz activation state & cached robot context
        self._active_until_t: float = -1e9
        self._active_alliances: set[str] = set()
        self._last_launch_states: dict[str, dict] = {}
        self._last_robots_by_view: dict[str, list[dict]] = {}
        self._last_all_robot_boxes: dict[str, list] = {}
        self._last_person_boxes: dict[str, list] = {}

        # Per-view previous slice for frame differencing / duplicate detection
        self._prev_raw: dict[str, tuple[float, np.ndarray]] = {}
        self._prev_field: dict[str, tuple[float, np.ndarray]] = {}
        self._view_interlaced: dict[str, bool] = {}
        self._view_inter_votes: dict[str, list[bool]] = {}

        # Recorded outputs
        self.events: list[CountedBallEvent] = []
        self.corner_events: list[CountedBallEvent] = []   # evidence only (not counted)
        self._fusion_stats: Optional[dict] = None     # fuse once (summary may run twice)
        # Per view: recent (t, u, v) of rising balls, for the stream floor.
        self._rising: dict[str, deque] = {}
        self._relabelled: Optional[dict] = None       # final-label swap stats, once
        self.air_samples: list[tuple[float, dict[str, int]]] = []
        self.high_hz_steps: int = 0
        # (t0, u0, v0, robot, alliance, view, event) of emitted launches
        self._recent_emitted: list[tuple] = []

    @property
    def corner_fusion_on(self) -> bool:
        """Corner views tracked as attribution evidence for the main view."""
        return (not self.cfg.main_only_high_hz) and "main" in self.views \
            and any(n != "main" for n in self.views)

    def reset(self) -> None:
        for d in self._tracks.values():
            d.clear()
        self._next_track_id = 1
        self._next_event_id = 1
        self._active_until_t = -1e9
        self._active_alliances.clear()
        self._last_launch_states.clear()
        self._last_robots_by_view.clear()
        self._last_all_robot_boxes.clear()
        self._last_person_boxes.clear()
        self._proj.clear()
        self._prev_raw.clear()
        self._prev_field.clear()
        self._view_interlaced.clear()
        self._view_inter_votes.clear()
        self.events.clear()
        self.corner_events.clear()
        self._fusion_stats = None
        self._relabelled = None
        self._rising.clear()
        self.hidden_stats = {"cands": 0, "won": 0}
        self.zone_visitor_stats = self._zone_visitor_zero()
        self.air_samples.clear()
        self.high_hz_steps = 0
        self._recent_emitted.clear()

    def set_video_fps(self, video_fps: Optional[float]) -> float:
        """Configure the source video frame rate and cap ``effective_hz`` to it.

        Returns the resulting ``effective_hz = min(cfg.target_hz, video_fps)``.
        """
        target = max(1.0, float(self.cfg.target_hz))
        if video_fps is not None and math.isfinite(float(video_fps)) and float(video_fps) > 0.0:
            self.video_fps = float(video_fps)
        else:
            self.video_fps = target
        self.effective_hz = max(1.0, min(target, self.video_fps))
        return self.effective_hz

    @property
    def lookback_frames(self) -> int:
        """Number of raw frames to retain in the pre-burst lookback ring buffer."""
        return max(3, int(round(self.cfg.lookback_s * self.effective_hz)))

    @property
    def effective_min_track_hits(self) -> int:
        """Minimum hits scaled to ``effective_hz`` so 24/30 fps preserves ~50–80 ms span."""
        base = int(self.cfg.min_track_hits)
        if base <= 2 or self.effective_hz >= 55.0:
            return base
        target_span_s = (base - 1) / 60.0
        scaled = 1 + int(math.ceil(target_span_s * self.effective_hz - 1e-6))
        return max(2, min(base, scaled))

    @property
    def effective_max_missed_steps(self) -> int:
        """Maximum coasting steps scaled to ``effective_hz`` (~67–83 ms across trusses)."""
        base = int(self.cfg.max_missed_steps)
        if base <= 1 or self.effective_hz >= 55.0:
            return base
        scaled = int(math.ceil(base * (self.effective_hz / 60.0) - 1e-6))
        return max(2, min(base, scaled))

    def _compute_hopper_regions(self, vspec: ViewSpec) -> dict[str, tuple[float, float, float, float]]:
        """Project each alliance's 3-D HUB top hopper opening into ``(hu, hv, rx, ry)``."""
        cal = vspec.cal
        w, h = cal.image_size
        out: dict[str, tuple[float, float, float, float]] = {}
        r_m = self.cfg.hub_rim_radius_m
        for alliance, (hx, hy, hz) in self.hub_targets.items():
            c_uv = cal.field_to_image_visible((hx, hy, hz), margin_px=250.0, image_size=(w, h))
            if c_uv is None:
                continue
            cu, cv_ = float(c_uv[0]), float(c_uv[1])
            us, vs = [cu], [cv_]
            for ang in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                px = hx + r_m * math.cos(float(ang))
                py = hy + r_m * math.sin(float(ang))
                for dz in (-0.18, 0.25):
                    uv = cal.field_to_image_visible((px, py, hz + dz), margin_px=300.0, image_size=(w, h))
                    if uv is not None:
                        us.append(float(uv[0]))
                        vs.append(float(uv[1]))
            rx = max(self.cfg.hopper_min_radius_px, 0.5 * (max(us) - min(us)) * self.cfg.hopper_tol_mult)
            ry = max(self.cfg.hopper_min_radius_px, 0.5 * (max(vs) - min(vs)) * self.cfg.hopper_tol_mult)
            out[alliance] = (cu, cv_, rx, ry)
        return out

    def _compute_hub_silhouettes(self, vspec: ViewSpec) -> dict[str, np.ndarray]:
        """Each hub's image silhouette: convex hull ``(N, 2)`` of its footprint
        projected at the carpet and at the rim height ``hub_rim_z_m``."""
        w, h = vspec.cal.image_size
        out: dict[str, np.ndarray] = {}
        for al, pr in self._hub_prism_by_al.items():
            pts = []
            for fx, fy in np.asarray(pr.footprint, float):
                for z in (0.0, self.cfg.hub_rim_z_m):
                    uv = vspec.cal.field_to_image_visible((float(fx), float(fy), z),
                                                          margin_px=400.0, image_size=(w, h))
                    if uv is not None:
                        pts.append((float(uv[0]), float(uv[1])))
            if len(pts) >= 3:
                hull = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2)
                out[al] = hull.astype(float)
        return out

    def _hub_top_v(self, vname: str, al: str, u: float) -> Optional[float]:
        """Image row of hub ``al``'s silhouette top edge at column ``u`` (None
        when ``u`` is outside the silhouette)."""
        hull = (self._hub_sil.get(vname) or {}).get(al)
        if hull is None:
            return None
        best = None
        n = len(hull)
        for i in range(n):
            (ua, va), (ub, vb) = hull[i], hull[(i + 1) % n]
            if min(ua, ub) <= u <= max(ua, ub):
                v = min(va, vb) if ub == ua else va + (vb - va) * (u - ua) / (ub - ua)
                if best is None or v < best:
                    best = float(v)
        return best

    def _hub_hidden(self, vname: str, al: str, x: float, y: float) -> bool:
        """Is the robot at field ``(x, y)`` behind its own alliance's hub from
        view ``vname``'s camera (2-D hub shadow)?"""
        cam = self._cam_xy.get(vname)
        pr = self._hub_prism_by_al.get(al)
        if cam is None or pr is None:
            return False
        k = (vname, al, round(float(x), 1), round(float(y), 1))
        hit = self._hidden_cache.get(k)
        if hit is None:
            hit = bool(occluded_by_hub(cam, pr, (float(x), float(y))))
            if len(self._hidden_cache) > 20000:
                self._hidden_cache.clear()
            self._hidden_cache[k] = hit
        return hit

    def _estimate_px_per_m(self, vspec: ViewSpec) -> float:
        cal = vspec.cal
        w, h = cal.image_size
        vals = []
        for hx, hy, hz in self.hub_targets.values():
            p0 = cal.field_to_image_visible((hx, hy, 0.5), margin_px=300.0, image_size=(w, h))
            p1 = cal.field_to_image_visible((hx, hy, 1.5), margin_px=300.0, image_size=(w, h))
            if p0 is not None and p1 is not None:
                d = abs(float(p0[1]) - float(p1[1]))
                if 15.0 <= d <= 300.0:
                    vals.append(d)
        return float(np.median(vals)) if vals else self.cfg.default_px_per_m

    def _local_px_per_m(self, vspec: ViewSpec, x: float, y: float) -> float:
        w, h = vspec.cal.image_size
        p0 = self._proj.visible(vspec.cal, (x, y, 0.5), 200.0, (w, h))
        p1 = self._proj.visible(vspec.cal, (x, y, 1.5), 200.0, (w, h))
        if p0 is not None and p1 is not None:
            d = abs(float(p0[1]) - float(p1[1]))
            if 15.0 <= d <= 300.0:
                return d
        return self._view_px_per_m.get(vspec.name, self.cfg.default_px_per_m)

    def update_launch_state(
        self,
        t_s: float,
        launch_states: Mapping[str, dict],
        robots_by_view: Mapping[str, Sequence[dict]],
        person_boxes: Optional[Mapping[str, Sequence]] = None,
        all_robot_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> bool:
        """Refresh active shooter/passer context from the ~10 Hz launch detector.

        Returns ``True`` if high-Hz ball tracking should be active right now.
        """
        self._proj.clear()      # new robot positions: last frame's projections are done with
        self._last_launch_states = dict(launch_states or {})
        self._last_robots_by_view = {k: list(v) for k, v in (robots_by_view or {}).items()}
        if person_boxes is not None:
            self._last_person_boxes = {k: list(v) for k, v in person_boxes.items()}
        if all_robot_boxes is not None:
            self._last_all_robot_boxes = {k: list(v) for k, v in all_robot_boxes.items()}

        triggered = False
        trig_alliances: set[str] = set()
        for st in self._last_launch_states.values():
            act = st.get("action")
            s_sc = float(st.get("shoot_score") or 0.0)
            p_sc = float(st.get("pass_score") or 0.0)
            if (
                act in ("shooting", "passing")
                or s_sc >= self.cfg.trigger_shoot_thresh
                or p_sc >= self.cfg.trigger_pass_thresh
            ):
                triggered = True
                if st.get("alliance") in ("blue", "red"):
                    trig_alliances.add(str(st["alliance"]))

        if triggered:
            self._active_until_t = max(self._active_until_t, float(t_s) + self.cfg.hold_after_s)
            self._active_alliances.update(trig_alliances)
        elif float(t_s) > self._active_until_t:
            # Burst ended: finalize any lingering tracks cleanly
            self.flush()
            self._active_alliances.clear()
            self._prev_raw.clear()
            self._prev_field.clear()

        return self.is_high_hz_active(t_s)

    def is_high_hz_active(self, t_s: float) -> bool:
        return float(t_s) <= self._active_until_t

    def _compute_view_roi(
        self,
        vspec: ViewSpec,
        robots: Sequence[dict],
    ) -> Optional[tuple[int, int, int, int]]:
        """Union ROI ``(x0, y0, x1, y1)`` covering active launch corridors + hub hopper."""
        w, h = vspec.cal.image_size
        xs0, ys0, xs1, ys1 = [], [], [], []
        active_alliances = set(self._active_alliances)

        def _launching(r: dict) -> bool:
            st = self._last_launch_states.get(r["key"]) or {}
            return (st.get("action", "idle") in ("shooting", "passing")
                    or float(st.get("shoot_score") or 0.0) >= self.cfg.trigger_shoot_thresh * 0.75
                    or float(st.get("pass_score") or 0.0) >= self.cfg.trigger_pass_thresh * 0.75)

        launching = {r["key"] for r in robots if _launching(r)}
        wide = set()
        if self.cfg.roi_alliance_wide:
            wide = ({str(r.get("alliance") or "") for r in robots if r["key"] in launching}
                    | set(active_alliances)) & {"blue", "red"}

        for r in robots:
            rk = r["key"]
            st = self._last_launch_states.get(rk) or {}
            if rk not in launching and str(r.get("alliance") or "") not in wide:
                continue
            box = r.get("box")
            if box is None:
                box = self._proj.fallback_box(vspec.cal, float(r["x"]), float(r["y"]), (w, h))
            if box is None:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
            xs0.append(x1 - 2.2 * bw)
            xs1.append(x2 + 2.2 * bw)
            ceil_uv = self._proj.visible(
                vspec.cal, (float(r["x"]), float(r["y"]), self.cfg.corridor_up_m), 200.0, (w, h))
            cy0 = min(y1 - 2.6 * bh, float(ceil_uv[1]) - 30.0) if ceil_uv is not None else (y1 - 2.8 * bh)
            ys0.append(cy0)
            ys1.append(y1 + 0.35 * bh)
            al = str(r.get("alliance") or st.get("alliance") or "")
            if al in ("blue", "red"):
                active_alliances.add(al)

        hoppers = self._hopper_regions.get(vspec.name) or {}
        for al in active_alliances:
            reg = hoppers.get(al)
            if reg is not None:
                hu, hv, rx, ry = reg
                xs0.append(hu - rx * 1.35)
                xs1.append(hu + rx * 1.35)
                ys0.append(hv - ry * 1.65)
                ys1.append(hv + ry * 1.15)

        if not xs0:
            return None
        rx0 = max(0, int(math.floor(min(xs0))))
        ry0 = max(0, int(math.floor(min(ys0))))
        rx1 = min(w, int(math.ceil(max(xs1))))
        ry1 = min(h, int(math.ceil(max(ys1))))
        # Even vertical alignment preserves interlaced scanline parity
        if ry0 % 2 != 0:
            ry0 = max(0, ry0 - 1)
        if (ry1 - ry0) % 2 != 0:
            ry1 = min(h, ry1 + 1)
        if (rx1 - rx0) < 24 or (ry1 - ry0) < 24:
            return None
        return rx0, ry0, rx1, ry1

    def _extract_roi_blobs(
        self,
        a_roi: np.ndarray,
        b_roi: np.ndarray,
        roi: tuple[int, int, int, int],
        y_scale: float,
        y_offset: float,
        static_masks: Sequence,
        exclude_boxes: Sequence,
    ) -> list[tuple[float, float, float]]:
        """Extract moving yellow airborne blobs arriving in ``b_roi`` -> ``[(u, v, area_full), ...]``."""
        cfg = self.cfg
        rx0, ry0, rx1, ry1 = roi
        mh, mw = b_roi.shape[:2]
        if a_roi.shape != b_roi.shape:
            a_roi = cv2.resize(a_roi, (mw, mh), interpolation=cv2.INTER_AREA)

        diff = _absdiff_max(a_roi, b_roi)
        allow = np.ones((mh, mw), np.uint8)
        inv_ys = 1.0 / y_scale
        for m in static_masks or ():
            mx0 = max(0, int(m[0]) - rx0)
            mx1 = min(mw, int(m[0] + m[2]) - rx0)
            my0 = max(0, int((float(m[1]) - ry0 - y_offset) * inv_ys))
            my1 = min(mh, int((float(m[1] + m[3]) - ry0) * inv_ys) + 1)
            if mx1 > mx0 and my1 > my0:
                allow[my0:my1, mx0:mx1] = 0
        for box in exclude_boxes or ():
            if box is None or len(box) < 4:
                continue
            bx0 = max(0, int(box[0]) - rx0)
            bx1 = min(mw, int(box[2]) - rx0)
            # Keep the top 15% lip of robot boxes unmasked so balls leaving the shooter are caught early,
            # while masking balls bouncing inside the robot's hopper/chassis (prevents internal blob explosion)
            bh = max(1.0, float(box[3]) - float(box[1]))
            by0_px = float(box[1]) + 0.15 * bh
            by0 = max(0, int((by0_px - ry0 - y_offset) * inv_ys))
            by1 = min(mh, int((float(box[3]) - ry0) * inv_ys) + 1)
            if bx1 > bx0 and by1 > by0:
                allow[by0:by1, bx0:bx1] = 0

        # Fast uint8 BGR yellow superset pre-filter before full HSV+Lab scoring
        moving = ge_u8(diff, cfg.motion_diff_min) & (allow > 0) & _yellow_candidates(b_roi)
        my_i, mx_i = np.nonzero(moving)
        if len(mx_i) == 0:
            return []

        air_cfg = _air_cfg(cfg)
        n = len(mx_i)
        pa = score_yellow_fuel(a_roi[my_i, mx_i].reshape(1, n, 3), air_cfg).reshape(n)
        pb = score_yellow_fuel(b_roi[my_i, mx_i].reshape(1, n, 3), air_cfg).reshape(n)

        # Newly present yellow ball in b_roi (either cleanly empty in a_roi or strong rise for tight streams)
        on_b = (
            ((pb >= cfg.yellow_on_thresh) & (pa <= cfg.yellow_off_max))
            | ((pb >= cfg.yellow_on_thresh + 0.04) & ((pb - pa) >= cfg.yellow_delta_min))
        )
        if not np.any(on_b):
            return []

        # components of the on_b pixels (the mask is never built: sparse_components)
        areas, widths, heights, centroids = sparse_components(my_i[on_b], mx_i[on_b])
        min_a = cfg.blob_area_min_px / y_scale
        max_a = cfg.blob_area_max_px / y_scale
        out: list[tuple[float, float, float]] = []
        for i in range(len(areas)):
            area = float(areas[i])
            if area < min_a or area > max_a:
                continue
            bw = float(widths[i])
            bh = float(heights[i]) * y_scale
            if min(bw, bh) < 1.0:
                continue
            if max(bw, bh) / min(bw, bh) > cfg.blob_max_aspect:
                continue
            u_full = float(centroids[i, 0]) + rx0
            v_full = float(centroids[i, 1]) * y_scale + y_offset + ry0
            out.append((u_full, v_full, area * y_scale))
        return out

    def _stream_floor(self, vname: str, t0: float, u0: float, v0: float,
                      vu0: float, vv0: float) -> tuple[float, float]:
        """Lowest point (largest v) of the rising stream a ball at (u0, v0) came
        up through: rising balls seen in the last ``stream_floor_window_s``
        inside a corridor along its backward path, chained from (u0, v0) with
        gaps <= ``stream_floor_gap_px``. (u0, v0) itself when there are none."""
        cfg = self.cfg
        n = math.hypot(vu0, vv0)
        if n < 1e-6:
            return u0, v0
        bu, bv = -vu0 / n, -vv0 / n          # backward = down the image for a rising ball
        pts = []
        for tp, pu, pv in self._rising.get(vname, ()):
            if tp < t0 - cfg.stream_floor_window_s or tp > t0 + 0.05:
                continue
            ru, rv = pu - u0, pv - v0
            along = ru * bu + rv * bv
            if along <= 0.0:
                continue
            if abs(ru * bv - rv * bu) > cfg.stream_floor_corridor_px + cfg.stream_floor_corridor_frac * along:
                continue
            pts.append((along, pu, pv))
        pts.sort()
        reach, fu, fv = 0.0, u0, v0
        for along, pu, pv in pts:
            if along - reach > cfg.stream_floor_gap_px:
                break
            reach = along
            if pv > fv:
                fu, fv = pu, pv
        return fu, fv

    def _attribute_track_origin(
        self,
        tr: _BallTrack,
        vspec: ViewSpec,
        robots: Sequence[dict],
    ) -> None:
        """Backward ballistic trace from ``tr``'s start to identify launching robot & ambiguity."""
        if len(tr.points) < 2 or not robots:
            return
        t0, u0, v0 = tr.points[0]
        t1, u1, v1 = tr.points[min(2, len(tr.points) - 1)]
        dt0 = max(1e-3, t1 - t0)
        vu0 = (u1 - u0) / dt0
        vv0 = (v1 - v0) / dt0 - 0.5 * tr.g_px * dt0
        # Trace origins: the ball's first point, plus the stream floor below it.
        origins = [(u0, v0)]
        floor_v = None
        if self.cfg.stream_floor and vv0 < -self.cfg.stream_floor_min_rise_px_s:
            fu, fv = self._stream_floor(vspec.name, t0, u0, v0, vu0, vv0)
            floor_v = fv
            if fv > v0 + 4.0:
                origins.append((fu, fv))

        w, h = vspec.cal.image_size
        hoppers = self._hopper_regions.get(vspec.name) or {}
        cands: list[tuple[float, str, str, str, float, float]] = []  # (cost, robot_key, alliance, kind, rx, ry)
        hidden_keys: set[str] = set()
        for r in robots:
            box = r.get("box")
            if box is None:
                box = self._proj.fallback_box(vspec.cal, float(r["x"]), float(r["y"]), (w, h))
            if box is None:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
            rcx, rtop = 0.5 * (x1 + x2), y1
            # A robot can't shoot downward: its launch point is at or below the
            # lowest point this ball's stream was seen rising through.
            if floor_v is not None and rtop < floor_v - self.cfg.stream_floor_margin_frac * bh:
                continue
            al = str(r.get("alliance") or "blue")
            rx, ry = float(r["x"]), float(r["y"])
            ax = rx if al == "blue" else (self.L - rx)
            kind = "shooting" if ax <= (self.alliance_zone_x + 0.85) else "passing"

            # Hidden-shooter hub rule: the hub hides this robot, so its balls first
            # appear over the hub's top edge; its launch point is anywhere on its
            # column from its box top up to that edge (top_lo).
            hidden = False
            top_lo = rtop
            if (self.cfg.hidden_shooter and kind == "shooting"
                    and self._hub_hidden(vspec.name, al, rx, ry)):
                v_edge0 = self._hub_top_v(vspec.name, al, u0)
                if v_edge0 is not None and v0 <= v_edge0 + self.cfg.hidden_shooter_emerge_px:
                    v_edge = self._hub_top_v(vspec.name, al, rcx)
                    v_edge = v_edge0 if v_edge is None else min(v_edge, v_edge0)
                    hidden = True
                    top_lo = min(rtop, v_edge - self.cfg.hidden_shooter_top_margin_frac * bh)

            # Reject high-overhead / Hub-rim arrivals from falsely snapping to a robot
            # parked directly in front of the Hub (e.g. balls shot from behind the Hub prism
            # or an unboxed corner that only become visible high up near the hopper entrance).
            if not hidden and kind == "shooting" and al in hoppers and v0 < (rtop - 0.90 * bh):
                hu, hv, hrx, hry = hoppers[al]
                if math.hypot((u0 - hu) / hrx, (v0 - hv) / hry) <= 1.35:
                    continue

            # Horizontal target alignment check (skipped for a hidden robot: its
            # position is a coast estimate and the hub is between it and the camera)
            if kind == "shooting":
                tgt3 = self.hub_targets.get(al, (4.62, self.W * 0.5, self.cfg.hub_rim_z_m))
            else:
                tx = self.alliance_zone_x * 0.55 if al == "blue" else (self.L - self.alliance_zone_x * 0.55)
                tgt3 = (tx, ry, 1.10)
            tgt_uv = self._proj.visible(vspec.cal, tgt3, 600.0, (w, h))
            dx_tgt = (float(tgt_uv[0]) - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
            if not hidden and abs(dx_tgt) >= 35.0:
                sgn = 1.0 if dx_tgt > 0 else -1.0
                if vu0 * sgn < -120.0:
                    continue

            # Ballistic backward trace over tau in [0, 0.42 s] to find closest pass to robot top
            # (long enough to trace back past a background robot to a foreground launcher!)
            best_tau_d = 1e9
            for ou, ov in origins:
                for tau in (0.0, 0.03, 0.06, 0.10, 0.14, 0.18, 0.24, 0.32, 0.42):
                    ub = ou - vu0 * tau
                    vb = ov - vv0 * tau + 0.5 * tr.g_px * (tau ** 2)
                    du_n = abs(ub - rcx) / bw
                    if top_lo <= vb <= rtop:
                        dv_n = 0.0
                    else:
                        dv_n = min(abs(vb - rtop), abs(vb - top_lo)) / bh
                    # Ball must be near or above robot top (not way below floor)
                    if vb > y2 + 0.25 * bh:
                        continue
                    d = math.hypot(du_n, 0.65 * dv_n)
                    if d < best_tau_d:
                        best_tau_d = d
            if best_tau_d > self.cfg.origin_max_d_norm:
                continue

            # Bonus if LaunchNet / FuelLaunchDetector also thinks this robot is actively launching
            st = self._last_launch_states.get(r["key"]) or {}
            sc = float(st.get("shoot_score") or 0.0) if kind == "shooting" else float(st.get("pass_score") or 0.0)
            active_bonus = -0.35 * min(1.0, sc / 0.45)
            cost = best_tau_d + active_bonus
            if hidden:
                cost += self.cfg.hidden_shooter_penalty
                self.hidden_stats["cands"] += 1
                hidden_keys.add(str(r["key"]))
            cands.append((cost, str(r["key"]), al, kind, rx, ry))

        if not cands:
            return
        cands.sort(key=lambda x: x[0])
        best_cost, best_rk, best_al, best_kind, best_rx, best_ry = cands[0]
        # Check if a SECOND shooter on the SAME alliance has a nearly indistinguishable ray
        same_al_runner_up = next((c for c in cands[1:] if c[2] == best_al), None)
        ambig = bool(
            same_al_runner_up is not None
            and (same_al_runner_up[0] - best_cost) < self.cfg.origin_ambig_margin
        )
        if best_rk in hidden_keys:
            self.hidden_stats["won"] += 1
        tr.origin_robot = best_rk
        tr.origin_alliance = best_al
        tr.origin_kind = best_kind
        tr.origin_cost = float(best_cost)
        tr.origin_ambiguous = ambig
        tr.origin_xy = (float(best_rx), float(best_ry))
        tr.origin_cands = [
            (rk, float(c), float(x), float(y), al)
            for c, rk, al, _k, x, y in cands
            if c <= self.cfg.corner_cand_max_cost
        ][:6]
        tr.origin_hidden = sorted(hidden_keys)

    def _hopper_min_dist(self, tr: _BallTrack, hop: tuple) -> float:
        """Closest approach of ``tr`` to the hopper ellipse ``hop`` (hu, hv, rx,
        ry), in ellipse radii (<= 1 = inside): its points so far and its forward
        ballistic path from the latest one."""
        hu, hv, rx, ry = hop
        best = 99.0
        # 1) Observed points
        for _t, pu, pv in tr.points:
            d = math.hypot((pu - hu) / rx, (pv - hv) / ry)
            if d < best:
                best = d
        # 2) Forward ballistic extrapolation from latest point (only if moving toward hub horizontally)
        dx_to_hub = hu - tr.u
        moving_toward = (abs(dx_to_hub) < rx * 1.1) or (tr.vu * dx_to_hub > -40.0 * abs(dx_to_hub))
        if moving_toward:
            for dt_f in (0.04, 0.08, 0.14, 0.20, 0.28, 0.36, 0.46, 0.58, self.cfg.hopper_extrap_s):
                pu = tr.u + tr.vu * dt_f
                pv = tr.v + tr.vv * dt_f + 0.5 * tr.g_px * (dt_f ** 2)
                d = math.hypot((pu - hu) / rx, (pv - hv) / ry)
                if d < best:
                    best = d
        return best

    # ------------------------------------------------------------ zone visitor rule

    @staticmethod
    def _zone_visitor_zero() -> dict[str, int]:
        return {"hub_balls": 0, "reassigned": 0, "left_zone": 0, "no_home_candidate": 0}

    def _visited_zone(self, al: Optional[str], x: float) -> Optional[str]:
        """The alliance whose zone a robot of alliance ``al`` at field x stands
        in as a visitor (within ``zone_visitor_margin_m`` of its line), or None."""
        if al not in ("blue", "red"):
            return None
        from_their_wall = (self.L - x) if al == "blue" else x
        if from_their_wall <= self.alliance_zone_x + self.cfg.zone_visitor_margin_m:
            return "red" if al == "blue" else "blue"
        return None

    def _hub_out_sign(self, vspec: ViewSpec, al: str) -> float:
        """Image-u direction (+1 / -1) from ``al``'s HUB toward midfield in this
        view, i.e. the way a ball leaves ``al``'s zone; 0.0 when unknown."""
        key = (vspec.name, al)
        if key not in self._hub_out:
            sgn = 0.0
            hop = (self._hopper_regions.get(vspec.name) or {}).get(al)
            tgt = self.hub_targets.get(al)
            if hop is not None and tgt is not None:
                hx, hy, hz = tgt
                step = 2.0 if hx < self.L * 0.5 else -2.0
                try:
                    uv = vspec.cal.field_to_image_visible((hx + step, hy, hz), margin_px=600.0,
                                                          image_size=vspec.cal.image_size)
                except Exception:
                    uv = None
                if uv is not None and abs(float(uv[0]) - hop[0]) > 1.0:
                    sgn = 1.0 if float(uv[0]) > hop[0] else -1.0
            self._hub_out[key] = sgn
        return self._hub_out[key]

    @staticmethod
    def _arc_apex_u(tr: _BallTrack) -> Optional[float]:
        """Image u of the top of ``tr``'s ballistic arc: least-squares fit of
        its raw detections (u linear in t, v under the track's image gravity),
        which reaches past the end of a short track. None with too few points."""
        obs = tr.obs if len(tr.obs) >= 4 else tr.points
        if len(obs) < 4 or tr.g_px <= 0.0:
            return None
        o = np.asarray(obs, np.float64)
        t = o[:, 0] - o[0, 0]
        if t[-1] < 0.04:
            return None
        A = np.stack([np.ones(len(t)), t], axis=1)
        cu, *_ = np.linalg.lstsq(A, o[:, 1], rcond=None)
        cv_, *_ = np.linalg.lstsq(A, o[:, 2] - 0.5 * tr.g_px * t * t, rcond=None)
        t_apex = max(0.0, -float(cv_[1]) / tr.g_px)     # falling from the start: the first point
        return float(cu[0] + cu[1] * t_apex)

    def _apply_zone_visitor_rule(self, tr: _BallTrack, vspec: ViewSpec) -> Optional[str]:
        """Zone visitor rule (cfg.zone_visitor_rule), on a finished track: a
        ball credited to a robot visiting the opponent's zone that flew at that
        zone's HUB, and not on past it, goes to the best home-alliance candidate
        of the backward trace as a hub-bound shot. Returns the visitor's key
        when the ball was moved, else None (``tr`` untouched)."""
        cfg = self.cfg
        if not cfg.zone_visitor_rule or tr.origin_robot is None or tr.origin_xy is None:
            return None
        home = self._visited_zone(tr.origin_alliance, tr.origin_xy[0])
        if home is None or tr.home_hub_dist > 1.0 or not tr.points:
            return None
        st = self.zone_visitor_stats
        st["hub_balls"] += 1
        # Left the zone: the track is seen past the hub on the midfield side,
        # or its arc peaks past the hub (still climbing as it crosses it).
        hop = (self._hopper_regions.get(vspec.name) or {}).get(home)
        sgn = self._hub_out_sign(vspec, home)
        if hop is not None and sgn:
            past = (tr.points[-1][1] - hop[0]) * sgn / hop[2]
            apex_u = self._arc_apex_u(tr)
            apex_past = (apex_u - hop[0]) * sgn / hop[2] if apex_u is not None else -99.0
            if past > cfg.zone_visitor_past_hub_frac or apex_past > cfg.zone_visitor_apex_past_frac:
                st["left_zone"] += 1
                return None
        # Home robots the backward trace also accepted, standing where a robot
        # shoots at its hub from (as _shot_kind for a hub-bound ball); by cost.
        homes = [c for c in tr.origin_cands
                 if c[4] == home and self._shot_kind(home, c[2], True, "passing") == "shooting"]
        if not homes:
            st["no_home_candidate"] += 1
            return None
        rk, cost, x, y, _al = homes[0]
        visitor = tr.origin_robot
        tr.origin_robot = rk
        tr.origin_alliance = home
        tr.origin_kind = "shooting"
        tr.origin_cost = float(cost)
        tr.origin_xy = (float(x), float(y))
        tr.origin_ambiguous = bool(len(homes) > 1 and (homes[1][1] - cost) < cfg.origin_ambig_margin)
        tr.hub_bound = True
        tr.hub_alliance = home
        tr.min_hopper_dist = float(tr.home_hub_dist)
        st["reassigned"] += 1
        return visitor

    def _check_hopper_bound(self, tr: _BallTrack, vspec: ViewSpec) -> None:
        """Check if ``tr`` passes near (or ballistically extrapolates into) the top hopper entrance."""
        hoppers = self._hopper_regions.get(vspec.name) or {}
        if not hoppers or len(tr.points) < 2:
            return

        # Candidate alliances: if origin is known, check its own hub first; else check both
        alliances = (
            [tr.origin_alliance]
            if tr.origin_alliance in hoppers
            else list(hoppers.keys())
        )
        best_d = tr.min_hopper_dist
        best_al = tr.hub_alliance

        for al in alliances:
            d = self._hopper_min_dist(tr, hoppers[al])
            if d < best_d:
                best_d = d
                best_al = al

        # Zone visitor rule: also follow the ball against the HUB of the zone
        # its origin robot is visiting (judged when the track ends).
        if self.cfg.zone_visitor_rule and tr.origin_robot is not None and tr.origin_xy is not None:
            home = self._visited_zone(tr.origin_alliance, tr.origin_xy[0])
            if home in hoppers:
                tr.home_hub_dist = min(tr.home_hub_dist, self._hopper_min_dist(tr, hoppers[home]))

        tr.min_hopper_dist = float(best_d)
        if best_d <= 1.0:
            tr.hub_bound = True
            tr.hub_alliance = best_al
            if tr.origin_alliance is None and best_al is not None:
                tr.origin_alliance = best_al
            if tr.origin_kind == "airborne":
                tr.origin_kind = "shooting"
            elif tr.origin_kind == "passing" and tr.origin_xy is not None and tr.origin_alliance in ("blue", "red"):
                # Balls genuinely arcing into the HUB from near the alliance/hub line are shots, not passes!
                ox = tr.origin_xy[0]
                ax = ox if tr.origin_alliance == "blue" else (self.L - ox)
                if ax <= (self.alliance_zone_x + 1.65):
                    tr.origin_kind = "shooting"

    def _finalize_track(self, tr: _BallTrack, vspec: ViewSpec) -> Optional[CountedBallEvent]:
        if tr.emitted:
            return None
        tr.emitted = True
        if tr.hits < self.effective_min_track_hits or len(tr.points) < 2:
            return None
        t0, u0, v0 = tr.points[0]
        t1, u1, v1 = tr.points[-1]
        disp = math.hypot(u1 - u0, v1 - v0)
        if disp < self.cfg.min_displacement_px:
            return None

        # Require genuine upward airborne launch for EVERY counted shot/pass
        # (eliminates scored balls falling OUT of the bottom of the HUB or bouncing on carpet!)
        min_v = min(p[2] for p in tr.points)
        initial_rise_px = v0 - min_v
        t_i, u_i, v_i = tr.points[min(2, len(tr.points) - 1)]
        dt_i = max(1e-3, t_i - t0)
        vv0 = (v_i - v0) / dt_i - 0.5 * tr.g_px * dt_i
        if initial_rise_px < self.cfg.min_launch_rise_px and vv0 > -self.cfg.min_launch_rise_px_s:
            return None
        # Before the fragment dedup below: a ball handed back to a home robot
        # is one of that robot's launches.
        visitor = self._apply_zone_visitor_rule(tr, vspec)
        if tr.origin_robot is None and not tr.hub_bound:
            return None

        # Reject tracks that started directly inside/below the hub chute exit (not launched by a robot)
        hoppers = self._hopper_regions.get(tr.view) or {}
        if tr.hub_alliance in hoppers and tr.origin_robot is None:
            hu, hv, rx, ry = hoppers[tr.hub_alliance]
            if abs(u0 - hu) < rx * 0.75 and v0 > hv + ry * 0.35:
                return None

        corner_evidence = self.corner_fusion_on and tr.view != "main"
        # Deduplicate cross-view duplicates (dedup_window_s) and same-view rapid track-fragment
        # splits (0.035s => still allows up to ~28.5 balls/s per robot for dual-barrel shooters!)
        for rt, ru, rv, rrob, ral, rview, rev in self._recent_emitted[-32:]:
            if self.corner_fusion_on and rview != tr.view:
                continue    # corner balls are fused into main balls, never deduplicated
            dt_d = abs(t0 - rt)
            if rview != tr.view and dt_d <= self.cfg.dedup_window_s:
                if tr.origin_robot is not None and rrob == tr.origin_robot:
                    return None
                if tr.origin_robot is None and tr.origin_alliance == ral:
                    return None
            elif rview == tr.view and dt_d <= 0.035:
                if tr.origin_robot is not None and rrob == tr.origin_robot:
                    self._note_volley_mate(rev, u0 - ru, v0 - rv, vspec)
                    return None

        # Estimate ball multiplicity for merged double-ball blobs in dense streams
        px_m = self._view_px_per_m.get(vspec.name, self.cfg.default_px_per_m)
        single_ball_area = max(18.0, math.pi * ((0.5 * self.cfg.ball_diam_m * px_m) ** 2))
        mult = 1
        if tr.area_px >= single_ball_area * 2.4:
            mult = min(3, max(1, int(round(tr.area_px / single_ball_area))))

        # Sample up to 10 evenly-spaced [u, v] points along the 60 Hz trajectory for HUD rendering
        n_pts = len(tr.points)
        if n_pts <= 10:
            pts_uv = [[int(round(p[1])), int(round(p[2]))] for p in tr.points]
        else:
            idxs = np.linspace(0, n_pts - 1, 10).round().astype(int).tolist()
            pts_uv = [[int(round(tr.points[i][1])), int(round(tr.points[i][2]))] for i in idxs]

        r_pos = None
        r_pos_al = None
        if tr.origin_xy is not None:
            ox, oy = tr.origin_xy
            r_pos = [round(ox, 2), round(oy, 2)]
            if tr.origin_alliance == "red":
                r_pos_al = [round(self.L - ox, 2), round(self.W - oy, 2)]
            else:
                r_pos_al = [round(ox, 2), round(oy, 2)]

        ev = CountedBallEvent(
            event_id=self._next_event_id,
            t_launch=float(t0),
            t_end=float(t1),
            view=tr.view,
            kind=tr.origin_kind,
            alliance=tr.origin_alliance,
            robot=tr.origin_robot,
            ambiguous=bool(tr.origin_ambiguous or tr.origin_robot is None),
            hub_bound=bool(tr.hub_bound),
            min_hopper_norm_dist=float(tr.min_hopper_dist),
            multiplicity=mult,
            hits=int(tr.hits),
            origin_cost=float(tr.origin_cost),
            points_uv=pts_uv,
            robot_pos=r_pos,
            robot_pos_alliance=r_pos_al,
            obs=[[int(round((ot - t0) * 1000.0)), int(round(ou)), int(round(ov))]
                 for ot, ou, ov in tr.obs],
            cands=[[rk, round(c, 3), round(x, 2), round(y, 2), al]
                   for rk, c, x, y, al in tr.origin_cands],
            hidden=list(tr.origin_hidden),
            visitor=visitor,
        )
        self._next_event_id += 1
        if corner_evidence:
            # Evidence only: kept out of _recent_emitted so the main view's
            # fragment dedup (and so its counts) is identical to main-only.
            self.corner_events.append(ev)
            return None
        self._apply_pass_gate(ev, vspec)
        self.events.append(ev)
        self._recent_emitted.append((float(t0), float(u0), float(v0), ev.robot, ev.alliance,
                                     ev.view, ev))
        if len(self._recent_emitted) > 64:
            self._recent_emitted = self._recent_emitted[-64:]
        return ev

    def _note_volley_mate(self, ev: Optional[CountedBallEvent], du: float, dv: float,
                          vspec: ViewSpec) -> None:
        """Diagnostics only: record a dropped same-instant track on the kept
        event ``ev`` (still in ``self.events``; serialised at summary time) as a
        distinct side-by-side ball or a fragment of the same one, by the start
        separation in ball diameters. Never changes counts or emission."""
        if ev is None:
            return
        px_m = self._view_px_per_m.get(vspec.name, self.cfg.default_px_per_m)
        bd_px = max(1e-6, self.cfg.ball_diam_m * px_m)
        sep = math.hypot(du, dv) / bd_px
        if sep >= self.cfg.volley_min_sep_bd:
            ev.volley += 1
            ev.volley_sep_bd = max(ev.volley_sep_bd, sep)
        else:
            ev.frag += 1

    def _gate_cam(self, vspec: ViewSpec) -> Optional[BallisticCam]:
        """The view's calibration prepared for the 3-D pass fit; None without a
        pose calibration (homography mode)."""
        if vspec.name not in self._gate_cams:
            cam = None
            cal = vspec.cal
            if getattr(cal, "mode", "") != "homography" and getattr(cal, "rvec", None) is not None:
                try:
                    cam = BallisticCam(cal)
                except Exception:
                    cam = None
            self._gate_cams[vspec.name] = cam
        return self._gate_cams[vspec.name]

    def _apply_pass_gate(self, ev: CountedBallEvent, vspec: Optional[ViewSpec]) -> None:
        """Pass gate (cfg.pass_gate) on a "passing" ball: failed balls become kind
        "airborne"; the verdict goes to ``ev.pass_gate``.

        ``hub_bound`` is an image test (the track crosses a HUB's ellipse). For a
        robot far outside its zone, which is the only way a hub-bound ball gets
        kind "passing" (see ``_shot_kind``), a lob into the alliance zone flies
        past the HUB in the image and trips that test too. So the gate judges
        these balls like any other: one it verifies landed in the zone, not in
        the HUB, and loses ``hub_bound``; one it rejects keeps the flag and
        counts as neither a pass nor a shot."""
        if not self.cfg.pass_gate or ev.kind != "passing":
            return
        if vspec is None:
            if ev.hub_bound:
                ev.kind, ev.pass_gate = "airborne", "hub_bound"
            return
        cam = self._gate_cam(vspec)
        if cam is None:
            if ev.hub_bound:
                ev.kind, ev.pass_gate = "airborne", "hub_bound"
            return
        ts, uv = event_obs(ev)
        verdict = evaluate_pass(ts, uv, ev.robot_pos, ev.alliance, vspec.cal, self.L,
                                self.alliance_zone_x, self.cfg.pass_gate_cfg, cam=cam)
        ev.pass_gate = verdict.reason
        if verdict.ok:
            ev.hub_bound = False
        else:
            ev.kind = "airborne"

    def _step_view_slice(
        self,
        vspec: ViewSpec,
        t_s: float,
        dt_s: float,
        a_roi: np.ndarray,
        b_roi: np.ndarray,
        roi: tuple[int, int, int, int],
        y_scale: float,
        y_offset: float,
        robots: Sequence[dict],
        static_masks: Sequence,
        exclude_boxes: Sequence,
    ) -> list[CountedBallEvent]:
        """Advance ballistic multi-ball tracks for one 1/60 s image pair."""
        cfg = self.cfg
        blobs = self._extract_roi_blobs(
            a_roi, b_roi, roi, y_scale, y_offset, static_masks, exclude_boxes,
        )
        vtracks = self._tracks[vspec.name]
        tids = list(vtracks.keys())
        new_events: list[CountedBallEvent] = []

        # 1) Predict active tracks forward with gravity
        preds = np.zeros((len(tids), 2), np.float64)
        gates = np.zeros(len(tids), np.float64)
        for i, tid in enumerate(tids):
            tr = vtracks[tid]
            pu = tr.u + tr.vu * dt_s
            pv = tr.v + tr.vv * dt_s + 0.5 * tr.g_px * (dt_s ** 2)
            preds[i, 0] = pu
            preds[i, 1] = pv
            if tr.hits == 1:
                # Velocity is still unknown on hit 1: scale the link gate with dt_s so
                # 24/30 fps shots (moving 25–45 px per frame) link cleanly on hit 2.
                gates[i] = min(
                    cfg.max_speed_px_s * dt_s,
                    max(cfg.base_gate_px, cfg.base_gate_px * (dt_s * 60.0)),
                )
            else:
                spd = math.hypot(tr.vu, tr.vv)
                gates[i] = max(cfg.base_gate_px, cfg.speed_gate_frac * spd * dt_s + 16.0)

        matched_t: set[int] = set()
        matched_b: set[int] = set()

        # 2) Hungarian assignment
        if tids and blobs:
            b_xy = np.array([[b[0], b[1]] for b in blobs], np.float64)
            dist = np.hypot(preds[:, 0:1] - b_xy[None, :, 0], preds[:, 1:2] - b_xy[None, :, 1])
            big = 1e6
            cost = np.where(dist <= gates[:, None], dist, big)
            rows, cols = linear_sum_assignment(cost)
            for r_i, c_i in zip(rows.tolist(), cols.tolist()):
                if dist[r_i, c_i] > gates[r_i]:
                    continue
                tid = tids[r_i]
                tr = vtracks[tid]
                bu, bv, barea = blobs[c_i]
                step_dt = max(1e-3, float(t_s) - tr.t_last)
                inst_vu = (bu - tr.u) / step_dt
                inst_vv = (bv - tr.v) / step_dt
                spd = math.hypot(inst_vu, inst_vv)
                if spd > cfg.max_speed_px_s:
                    continue
                if tr.hits == 1:
                    tr.vu = inst_vu
                    tr.vv = inst_vv
                else:
                    pred_vv = tr.vv + tr.g_px * step_dt
                    tr.vu = (1.0 - cfg.vel_alpha) * tr.vu + cfg.vel_alpha * inst_vu
                    tr.vv = (1.0 - cfg.vel_alpha) * pred_vv + cfg.vel_alpha * inst_vv
                tr.u = (1.0 - cfg.pos_alpha) * preds[r_i, 0] + cfg.pos_alpha * bu
                tr.v = (1.0 - cfg.pos_alpha) * preds[r_i, 1] + cfg.pos_alpha * bv
                tr.area_px = 0.6 * tr.area_px + 0.4 * barea
                tr.hits += 1
                tr.missed = 0
                tr.t_last = float(t_s)
                tr.points.append((float(t_s), tr.u, tr.v))
                tr.obs.append((float(t_s), float(bu), float(bv)))
                if cfg.stream_floor and tr.vv < -cfg.stream_floor_min_rise_px_s:
                    ring = self._rising.setdefault(vspec.name, deque())
                    ring.append((float(t_s), float(bu), float(bv)))
                    while ring and ring[0][0] < float(t_s) - 2.0:
                        ring.popleft()
                if tr.hits == 2 or (tr.origin_robot is None and tr.hits <= 4):
                    self._attribute_track_origin(tr, vspec, robots)
                self._check_hopper_bound(tr, vspec)
                matched_t.add(tid)
                matched_b.add(c_i)

        # 3) Coast unmatched tracks & retire finished ones
        to_drop = []
        for i, tid in enumerate(tids):
            if tid in matched_t:
                continue
            tr = vtracks[tid]
            tr.missed += 1
            tr.u = float(preds[i, 0])
            tr.v = float(preds[i, 1])
            tr.vv += tr.g_px * dt_s
            if tr.missed > self.effective_max_missed_steps:
                ev = self._finalize_track(tr, vspec)
                if ev is not None:
                    new_events.append(ev)
                to_drop.append(tid)
        for tid in to_drop:
            del vtracks[tid]

        # 4) Spawn new tracks for unmatched blobs
        px_m = self._view_px_per_m.get(vspec.name, cfg.default_px_per_m)
        g_px = cfg.gravity_mps2 * px_m
        for j, (bu, bv, barea) in enumerate(blobs):
            if j in matched_b:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            vtracks[tid] = _BallTrack(
                track_id=tid,
                view=vspec.name,
                u=bu, v=bv,
                g_px=g_px,
                area_px=barea,
                hits=1, missed=0,
                t_first=float(t_s), t_last=float(t_s),
                points=[(float(t_s), bu, bv)],
                obs=[(float(t_s), float(bu), float(bv))],
            )

        return new_events

    def step_raw_frame(
        self,
        t_s: float,
        view_frames: Mapping[str, np.ndarray],
        robots_by_view: Optional[Mapping[str, Sequence[dict]]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
        all_robot_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> list[CountedBallEvent]:
        """Process one raw video frame at up to ``effective_hz`` while active.

        Automatically caps tracking rate at ``min(cfg.target_hz, video_fps)`` and handles:
          * **Interlaced 30i-in-60p** (``effective_hz >= 45``): skips near-duplicate
            container frames and extracts two field steps ``(even_mid, odd)`` at
            ``1 / effective_hz`` per unique frame.
          * **Progressive 24p/30p/60p/120p**: diffs consecutive frames directly at
            native ``effective_hz`` (never exceeding the video's native frame rate).
        """
        if not self.is_high_hz_active(t_s):
            return []

        r_by_v = robots_by_view if robots_by_view is not None else self._last_robots_by_view
        p_boxes = person_boxes if person_boxes is not None else self._last_person_boxes
        all_rb = all_robot_boxes if all_robot_boxes is not None else self._last_all_robot_boxes

        new_events: list[CountedBallEvent] = []
        any_stepped = False
        eff_hz = max(1.0, float(self.effective_hz))
        min_step_dt = 0.85 / eff_hz
        max_step_dt = max(0.12, 3.2 / max(eff_hz, 10.0))

        # Track on main view at effective_hz (optionally also corner views if main_only_high_hz=False)
        for vname, bgr in view_frames.items():
            vspec = self.views.get(vname)
            if vspec is None or bgr is None:
                continue
            if self.cfg.main_only_high_hz and vname != "main" and "main" in self.views:
                continue
            rlist = list(r_by_v.get(vname) or ())
            if self.corner_fusion_on and vname != "main":
                have = {r.get("key") for r in rlist}
                rlist.extend(dict(r, box=None) for r in (r_by_v.get("main") or ())
                             if r.get("key") not in have)
            if vname != "main" and not rlist:
                continue
            w, h = vspec.cal.image_size
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

            roi = self._compute_view_roi(vspec, rlist)
            if roi is None:
                continue
            rx0, ry0, rx1, ry1 = roi
            crop = bgr[ry0:ry1, rx0:rx1]

            prev_raw = self._prev_raw.get(vname)
            if prev_raw is not None:
                pt, pimg = prev_raw
                dt_raw = float(t_s) - pt
                # Throttle high-fps inputs (e.g. 120 fps -> target_hz=60) to effective_hz
                if 0.0 <= dt_raw < min_step_dt:
                    continue
                if self.video_fps >= 45.0 and pimg.shape == bgr.shape and dt_raw < 0.03:
                    # Full-frame coarse strided diff skips H.264 duplicate frames in BOTH
                    # 30i-in-60p and 30p-in-60p YouTube broadcasts (mean<0.9 & max<90 vs real >2.0 & max~240).
                    sub_d = cv2.absdiff(pimg[::8, ::8], bgr[::8, ::8])
                    if float(sub_d.mean()) < self.cfg.duplicate_frame_diff_max and int(sub_d.max()) < 90:
                        continue
            self._prev_raw[vname] = (float(t_s), bgr)

            # Interlaced vs progressive, decided once per view from 3 frames that moved
            # since the previous (non-duplicate) one: static scan-line-pitch texture
            # fakes combing on a single still frame (see is_interlaced_frame). Until 3
            # votes are in, the votes so far (or this frame alone) decide. Only split
            # fields when effective_hz >= 45 so 24/30 fps videos max out at native rate.
            if vname in self._view_interlaced:
                inter_now = self._view_interlaced[vname]
            else:
                pimg_v = prev_raw[1] if prev_raw is not None else None
                votes = self._view_inter_votes.setdefault(vname, [])
                vote = interlace_vote(bgr, pimg_v) if pimg_v is not None else None
                if vote is not None:
                    votes.append(vote)
                if votes:
                    inter_now = sum(votes) * 2 > len(votes)
                    if len(votes) >= 3:
                        self._view_interlaced[vname] = inter_now
                else:
                    inter_now = is_interlaced_frame(bgr, prev_bgr=pimg_v)
            is_inter = bool(inter_now) and eff_hz >= 45.0

            static_masks = list(getattr(vspec.cal, "masks", ()) or ()) + list(vspec.masks or ())
            excl = list(p_boxes.get(vname) or ())
            if vname in all_rb:
                excl.extend(all_rb[vname])
            else:
                excl.extend(r["box"] for r in rlist if r.get("box") is not None)

            if is_inter:
                even = crop[0::2]
                odd = crop[1::2]
                nh = min(len(even) - 1, len(odd))
                if nh < 4:
                    continue
                f0 = cv2.addWeighted(even[:nh], 0.5, even[1:nh + 1], 0.5, 0.0)
                f1 = odd[:nh]
                field_dt = 1.0 / eff_hz
                # Step 1: previous odd field -> current even field (if close in time)
                pf = self._prev_field.get(vname)
                if pf is not None and pf[1].shape == f0.shape and 0.005 <= (float(t_s) - pf[0]) <= max(0.06, 3.2 * field_dt):
                    dt1 = float(t_s) - pf[0]
                    new_events.extend(self._step_view_slice(
                        vspec, float(t_s), dt1, pf[1], f0, roi, 2.0, 0.0,
                        rlist, static_masks, excl,
                    ))
                    any_stepped = True
                # Step 2: current even field -> current odd field (exact 1/effective_hz apart)
                t_odd = float(t_s) + field_dt
                new_events.extend(self._step_view_slice(
                    vspec, t_odd, field_dt, f0, f1, roi, 2.0, 1.0,
                    rlist, static_masks, excl,
                ))
                self._prev_field[vname] = (t_odd, f1)
                any_stepped = True
            else:
                if prev_raw is None:
                    continue
                pt, pimg = prev_raw
                dt = float(t_s) - pt
                if dt < 0.004 or dt > max_step_dt:
                    continue
                prev_crop = pimg[ry0:ry1, rx0:rx1]
                new_events.extend(self._step_view_slice(
                    vspec, float(t_s), dt, prev_crop, crop, roi, 1.0, 0.0,
                    rlist, static_masks, excl,
                ))
                any_stepped = True

        if any_stepped:
            self.high_hz_steps += 1
            in_air = {"blue": 0, "red": 0}
            for vtracks in self._tracks.values():
                for tr in vtracks.values():
                    if tr.hits >= 2 and tr.missed == 0 and tr.hub_bound and tr.origin_alliance in in_air:
                        in_air[tr.origin_alliance] += 1
            self.air_samples.append((float(t_s), in_air))

        return new_events

    def flush(self) -> list[CountedBallEvent]:
        """Finalize all remaining open ball tracks."""
        out: list[CountedBallEvent] = []
        for vname, vtracks in self._tracks.items():
            vspec = self.views.get(vname)
            if vspec is None:
                vtracks.clear()
                continue
            for tr in list(vtracks.values()):
                ev = self._finalize_track(tr, vspec)
                if ev is not None:
                    out.append(ev)
            vtracks.clear()
        return out

    def _shot_kind(self, al: Optional[str], x: float, hub_bound: bool, kind: str) -> str:
        if al not in ("blue", "red"):
            return kind
        ax = x if al == "blue" else (self.L - x)
        if ax <= self.alliance_zone_x + 0.85 or (hub_bound and ax <= self.alliance_zone_x + 1.65):
            return "shooting"
        return "passing"

    def fuse_corner_evidence(self) -> dict:
        """Re-attribute main-view balls with the corner views' evidence.

        For a main ball with per-robot origin costs ``Cm`` and, in each corner
        view that counted balls of the same alliance within
        ``corner_fusion_window_s``, ``Cc_v(r)`` = the lowest cost robot ``r``
        gets from any of those corner balls (``corner_miss_cost`` when no corner
        ball supports a robot the corner can see; ``corner_unseen_cost`` when the
        robot is outside that corner's view), the shooter is
        ``argmin_r Cm(r) + sum_v Cc_v(r)``. A robot the main trace rejected gets
        ``origin_max_d_norm + 0.25`` from the main view. Two robots shooting at
        once both get corner support, so the main trace still splits their
        balls; a robot that only LOOKS like the source in the main view (on the
        same line of sight) gets no corner support and loses.
        Idempotent per event; returns counters.
        """
        stats = {"main_balls": 0, "with_corner_evidence": 0, "confirmed": 0,
                 "reassigned": 0, "corner_balls": len(self.corner_events)}
        if not self.corner_fusion_on or not self.corner_events:
            return stats
        cfg = self.cfg
        corner = sorted(self.corner_events, key=lambda e: e.t_launch)
        cts = [e.t_launch for e in corner]
        main_miss = cfg.origin_max_d_norm + 0.25
        seen_cache: dict[tuple, bool] = {}

        def in_view(vname: str, x: float, y: float) -> bool:
            k = (vname, round(x, 1), round(y, 1))
            if k not in seen_cache:
                vs = self.views.get(vname)
                ok = False
                if vs is not None:
                    try:
                        ok = bool(vs.cal.in_view([(x, y, 0.5)], margin_px=0.0)[0])
                    except Exception:
                        ok = False
                seen_cache[k] = ok
            return seen_cache[k]

        for ev in self.events:
            if ev.view != "main" or ev.fusion is not None or ev.alliance not in ("blue", "red"):
                continue
            stats["main_balls"] += 1
            al = ev.alliance
            lo = bisect.bisect_left(cts, ev.t_launch - cfg.corner_fusion_window_s)
            hi = bisect.bisect_right(cts, ev.t_launch + cfg.corner_fusion_window_s)
            by_view: dict[str, list[CountedBallEvent]] = {}
            for ce in corner[lo:hi]:
                if ce.alliance == al and ce.cands:
                    by_view.setdefault(ce.view, []).append(ce)
            if not by_view:
                continue
            stats["with_corner_evidence"] += 1
            pos: dict[str, tuple[float, float]] = {}
            cm: dict[str, float] = {}
            for rk, c, x, y, *rest in ev.cands:
                if (rest[0] if rest else al) != al:
                    continue
                cm[rk] = min(cm.get(rk, 9e9), float(c))
                pos[rk] = (float(x), float(y))
            cc: dict[str, dict[str, float]] = {}
            for vname, ces in by_view.items():
                best: dict[str, float] = {}
                for ce in ces:
                    for rk, c, x, y, *rest in ce.cands:
                        if (rest[0] if rest else al) != al:
                            continue
                        best[rk] = min(best.get(rk, 9e9), float(c))
                        pos.setdefault(rk, (float(x), float(y)))
                cc[vname] = best
            if not pos:
                continue
            total: dict[str, float] = {}
            for rk, (x, y) in pos.items():
                t = cm.get(rk, main_miss)
                if ev.hub_bound and cfg.fusion_zone_penalty > 0.0:
                    ax = x if al == "blue" else (self.L - x)
                    if ax > self.alliance_zone_x + 1.65:
                        t += cfg.fusion_zone_penalty
                for vname, best in cc.items():
                    if rk in best:
                        t += best[rk]
                    else:
                        t += cfg.corner_miss_cost if in_view(vname, x, y) else cfg.corner_unseen_cost
                total[rk] = t
            ranked = sorted(total.items(), key=lambda kv: kv[1])
            pick, pick_cost = ranked[0]
            runner = ranked[1][1] if len(ranked) > 1 else None
            ev.robot_main = ev.robot
            ev.ambiguous = bool(runner is not None and (runner - pick_cost) < cfg.origin_ambig_margin)
            if pick == ev.robot:
                ev.fusion = "confirmed"
                stats["confirmed"] += 1
                continue
            ev.fusion = "reassigned"
            stats["reassigned"] += 1
            ev.robot = pick
            x, y = pos[pick]
            ev.robot_pos = [round(x, 2), round(y, 2)]
            ev.robot_pos_alliance = ([round(self.L - x, 2), round(self.W - y, 2)]
                                     if al == "red" else [round(x, 2), round(y, 2)])
            ev.kind = self._shot_kind(al, x, ev.hub_bound, ev.kind)
            if ev.pass_gate is not None or ev.kind == "passing":
                # new shooter, new launch point: gate the ball again
                ev.pass_gate = None
                self._apply_pass_gate(ev, self.views.get(ev.view))
        return stats

    def summarize_window(self, t_start: float, t_end: float, alliance: str) -> dict:
        """Summarize high-Hz hub-bound ball counts and airborne density in ``[t_start, t_end]``."""
        per_robot_clean: dict[str, float] = {}
        per_robot_all: dict[str, float] = {}
        ambig_balls = 0.0
        unattr_balls = 0.0
        total_hub_balls = 0.0

        for ev in self.events:
            if not ev.hub_bound:
                continue
            if ev.alliance != alliance:
                continue
            if not (t_start <= ev.t_launch <= t_end):
                continue
            m = float(ev.multiplicity)
            total_hub_balls += m
            if ev.robot is not None:
                per_robot_all[ev.robot] = per_robot_all.get(ev.robot, 0.0) + m
                if ev.ambiguous:
                    ambig_balls += m
                else:
                    per_robot_clean[ev.robot] = per_robot_clean.get(ev.robot, 0.0) + m
            else:
                unattr_balls += m

        air_vals = [
            int(cnts.get(alliance, 0))
            for ts, cnts in self.air_samples
            if t_start <= ts <= t_end
        ]
        ambig_frac = (ambig_balls + unattr_balls) / total_hub_balls if total_hub_balls > 0 else 1.0
        return {
            "per_robot_clean": per_robot_clean,
            "per_robot_all": per_robot_all,
            "ambiguous_balls": ambig_balls,
            "unattributed_balls": unattr_balls,
            "total_hub_balls": total_hub_balls,
            "ambiguity_frac": round(float(ambig_frac), 3),
            "mean_balls_in_air": round(float(np.mean(air_vals)), 2) if air_vals else 0.0,
            "peak_balls_in_air": max(air_vals) if air_vals else 0,
        }

    def relabel_robots(self, resolve: Callable[..., Optional[str]]) -> dict:
        """Swap live robot keys for final labels on every ball (counted and
        corner evidence): ``resolve(key, t, x, y, alliance)`` returns the
        final key for a robot at field (x, y) at video time t, or ``key``.
        ``robot`` goes through ``robot_pos``; ``robot_main`` and the origin
        candidates through each candidate's own position. Runs after corner
        fusion, which pairs main and corner balls by live key. Once only."""
        if self._relabelled is not None:
            return self._relabelled
        stats = {"balls": 0, "relabelled": 0, "slot_to_team": 0}
        for ev in list(self.events) + list(self.corner_events):
            stats["balls"] += 1
            t = float(ev.t_launch)
            al = ev.alliance
            cmap: dict = {}
            new_cands = []
            for c in ev.cands:
                rk, cost, x, y, *rest = c
                cal = rest[0] if rest else al
                nk = cmap.get(rk)
                if nk is None:
                    nk = resolve(rk, t, float(x), float(y), cal) or rk
                    cmap[rk] = nk
                new_cands.append([nk, cost, x, y, *rest])
            ev.cands = new_cands
            if ev.robot_main is not None:
                ev.robot_main = cmap.get(ev.robot_main, ev.robot_main)
            if ev.robot is None:
                continue
            if ev.robot_pos:
                nk = resolve(ev.robot, t, float(ev.robot_pos[0]), float(ev.robot_pos[1]), al) or ev.robot
            else:
                nk = cmap.get(ev.robot, ev.robot)
            if nk != ev.robot:
                stats["relabelled"] += int(ev.multiplicity)
                if not str(ev.robot).isdigit():
                    stats["slot_to_team"] += int(ev.multiplicity)
                ev.robot_live, ev.robot = ev.robot, nk
        self._relabelled = stats
        return stats

    def summary(self, relabel: Optional[Callable[..., Optional[str]]] = None) -> dict:
        """Match-wide counted ball summary (after corner fusion, when on, and
        the final-label swap when ``relabel`` is given; see relabel_robots)."""
        if self.corner_fusion_on:
            if self._fusion_stats is None:
                self._fusion_stats = self.fuse_corner_evidence()
            fusion = self._fusion_stats
        else:
            fusion = None
        relabelled = self.relabel_robots(relabel) if relabel is not None else None
        shots_by_robot: dict[str, int] = {}
        clean_shots_by_robot: dict[str, int] = {}
        passes_by_robot: dict[str, int] = {}
        hub_balls_by_alliance = {"blue": 0, "red": 0}
        ambig_by_alliance = {"blue": 0, "red": 0}

        for ev in self.events:
            m = int(ev.multiplicity)
            if ev.hub_bound and ev.alliance in hub_balls_by_alliance:
                hub_balls_by_alliance[ev.alliance] += m
                if ev.ambiguous:
                    ambig_by_alliance[ev.alliance] += m
            if ev.robot is not None:
                if ev.kind == "shooting" and ev.hub_bound:
                    shots_by_robot[ev.robot] = shots_by_robot.get(ev.robot, 0) + m
                    if not ev.ambiguous:
                        clean_shots_by_robot[ev.robot] = clean_shots_by_robot.get(ev.robot, 0) + m
                elif ev.kind == "passing":
                    passes_by_robot[ev.robot] = passes_by_robot.get(ev.robot, 0) + m

        # Subsample air_samples to ~5 Hz for compact HUD display
        air_compact = []
        last_air_t = -1e9
        for ts, cnts in self.air_samples:
            if (ts - last_air_t) >= 0.18:
                air_compact.append([round(float(ts), 2), int(cnts.get("blue", 0)), int(cnts.get("red", 0))])
                last_air_t = ts

        main_hoppers = self._hopper_regions.get("main") or {}
        return {
            "video_fps": round(float(self.video_fps), 2),
            "effective_hz": round(float(self.effective_hz), 2),
            "high_hz_steps": int(self.high_hz_steps),
            "total_events": len(self.events),
            "hub_balls_by_alliance": hub_balls_by_alliance,
            "ambiguous_hub_balls_by_alliance": ambig_by_alliance,
            "shots_by_robot": shots_by_robot,
            "clean_shots_by_robot": clean_shots_by_robot,
            "passes_by_robot": passes_by_robot,
            "hopper_regions": {
                al: [round(float(v), 1) for v in reg]
                for al, reg in main_hoppers.items()
            },
            "air_samples": air_compact,
            "events": [ev.to_dict() for ev in self.events],
            **({"corner_fusion": fusion,
                "corner_events": [ev.to_dict() for ev in self.corner_events]}
               if fusion is not None else {}),
            **({"final_labels": relabelled} if relabelled is not None else {}),
            **({"hidden_shooter": dict(self.hidden_stats)} if self.cfg.hidden_shooter else {}),
            **({"pass_gate": self._pass_gate_summary()} if self.cfg.pass_gate else {}),
            # tracks judged by the zone visitor rule (before the fragment dedup)
            # and "balls": counted balls it moved to a home robot
            **({"zone_visitor": {**self.zone_visitor_stats,
                                 "balls": sum(1 for ev in self.events if ev.visitor is not None)}}
               if self.cfg.zone_visitor_rule else {}),
        }

    def _pass_gate_summary(self) -> dict:
        """Counted balls the pass gate looked at: kept passes and reasons."""
        reasons: dict[str, int] = {}
        for ev in self.events:
            if ev.pass_gate is not None:
                reasons[ev.pass_gate] = reasons.get(ev.pass_gate, 0) + 1
        return {"checked": sum(reasons.values()), "passed": reasons.get("pass", 0),
                "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}
