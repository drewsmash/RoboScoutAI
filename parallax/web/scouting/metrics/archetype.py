"""Robot archetypes (2026 REBUILT): height class and (provisional) shooter type.

HEIGHT CLASS — can the robot drive under the TRENCH (clearance
``TRENCH_CLEARANCE_M`` ~ 0.565 m)? Two independent methods:

* trench use (``barrier_crossings``): every barrier crossing of the team's
  samples is put in a lane. A robot that regularly crosses under the trench is
  a "trench" bot; one that crosses often but (almost) never there is a "bump"
  bot (too tall). Tall robots still show 0-2 stray trench crossings from
  identity errors, hence share thresholds, not zero.
* image height (``robot_height``): the low quartile of per-box heights from
  tight detector boxes + the calibration, vs. the clearance: "fits" /
  "tall" with a no-call band between. The raw heights carry an event-wide
  bias from the calibration (the same robots read 7-10 cm higher at
  2026cascmp than at 2026cur; cascmp's trench users had a raw median of 0.62 m,
  above the 0.565 m clearance), so they are ANCHORED per event: shifted so the
  median of the teams whose trench use says "trench" sits ``trench_bot_margin_m``
  under the clearance (2026cur's reference median: 0.541 m). Needs
  ``height_ref_min_teams`` such teams, else the raw heights are used.

DISPLAYED HEIGHT — the classes above use the anchored height
(``image.anchored_height_m``) and nothing below changes them. The inches shown
(``image.height_m`` / ``height_in``) get one more step: the image method
under-reads tall robots by roughly a third of their excess over the trench
robots (2026cur raw p25: trench class 21.4 in, bump class 26.7 in, where bump
robots are built to just under 30 in), so the part of the anchored height above
the nominal trench robot (clearance - ``trench_bot_margin_m``, ~21.3 in) is
stretched by a factor g fitted to robots of known height
(``web/scouting/known_heights.json``). OFF BY DEFAULT since 2026-12-09: the only
reference so far (3128 at 30 in) was an estimate, and a 3D box fitted to robot
masks reads bump robots near 25 in, so no measured reference exists yet. g is the median over the reference
robots at the event that read at least 5 cm above the nominal, clipped to
1.0-2.5; with none, ``height_stretch_default`` (1.5); g = 1 (off) when the event
is not anchored or ``height_reference_stretch`` is off. Heights at or below the
nominal are untouched and the order never changes. Robots seen using the trench
(trench-use class "trench") are known to fit under it, so their figure is not
stretched (``image.stretched`` False): whatever they read above the nominal is
measurement error such as fuel heaped over an open hopper. Expect about +-2 in on tall
robots. A reference height that is only a person's ESTIMATE
(``estimates_in`` in the same file; 2026: 3128 at about 29 in) never moves a
figure. It gives tall robots a RANGE instead (``image.height_range_in`` =
[the figure as it stands, that figure stretched to fit the estimate]; None for
robots that use the trench, for ranges under half an inch, and at events the
estimated robot did not attend). ``raw_height_m`` is the raw camera value; ``anchored_height_m``,
``p10_m`` and ``p50_m`` are anchored but not stretched.

The class is functional: a robot that does not go under the trench plays as
a bump robot whatever its size, and regular trench use proves it fits whatever
the image says. So trench use decides whenever it is known (source "both" when
the measured height agrees, else "trench"); the measured height decides only
when the robot's crossings are too few to tell (source "image"). ``agree`` is
True / False when both methods are known, None otherwise; disagreements (a short
robot that never uses the trench, or a trench user that measures tall) keep the
trench-use class and are listed in ``event_summary.height_conflicts``.

SHOOTER TYPE: "drum" = several balls leave the robot side by side at the
same moment; "turret" = they leave single file, one behind another. The type
comes from the tracked balls ALONE, at two levels (``shooter.confidence``).
Scout labels (``web/scouting/known_shooters.json``) are ground truth for
checking the rule and never set the type: a labelled team carries
``scout_label`` and ``scout_agrees`` (None when the rule made no call), and
``event_summary.shooter_scout_check`` scores the rule against them.

* "confident": the tracked balls are clear. The SIDE-BY-SIDE SHARE
  (``shooter_stream.side_by_side_by_robot``) is how often one of the robot's
  young in-flight balls has its nearest in-flight neighbour BESIDE it (offset
  across the direction of travel) rather than ahead of or behind it, judged
  against the event's median (``side_by_side_rel``). A confident drum needs
  ``side_by_side_rel`` >= ``drum_side_rel`` AND a peak fire rate at least
  ``drum_peak_rel`` x the event's median peak (``peak_rel``): every drum-side
  mistake against pit scouting was a slow robot. A confident turret needs
  ``side_by_side_rel`` <= ``turret_side_rel``.
* "verify": not clear enough (or no side-by-side data); a person should check.
  ``lean`` ("drum" if ``side_by_side_rel`` >= 1, else "turret") is only a hint.

``type`` and ``computed_type`` are the same confident call (None otherwise); a
scout label it contradicts is listed in
``event_summary.shooter_label_disagreements``.
Against pit scouting at 2026cur + 2026cascmp the confident tier was right on
about 19 calls in 20 and covered about half the teams; the thresholds were chosen
on those same two events, so expect a little worse elsewhere.

Why so cautious: against 13 scout-labelled 2026cur robots (drum 254, 3128,
166, 1024, 1477, 1714, 8613; turret 987, 1987, 59, 125, 294, 302) no feature
from the tracked balls separated the classes reliably. Fire rate fails outright
(125 is a turret at 18 balls/s, 1024 a drum at 13), and the tracked-ball
features (volley mates, stream width, overlap and side-by-side measures) topped
out around AUC 0.90-0.95 with the classes overlapping. The side-by-side share
does order all 13 correctly on the full event (drums 0.050-0.106, turrets
0.029-0.041; event median 0.051), but 13 robots are no proof and the margin is
small, so the thresholds are wide: at 2026cur they leave drums 1024 and 1714
and turrets 294 and 302 "unknown" rather than risk a wrong call. Fire rate
alone does not decide the type (fast turrets and slow drums exist); it only
gates the confident drum call. Burst and stream width stay in the output as
descriptive numbers.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Optional

from web.scouting import barrier_crossings, field_rules, robot_height
from web.scouting import fire_rate as peak_rate
from web.scouting.registry import Metric, register

M_PER_IN = 0.0254
STRETCH_MIN, STRETCH_MAX = 1.0, 2.5      # clip on the fitted display stretch
HEIGHT_RANGE_MIN_M = 0.5 * 0.0254        # a range narrower than half an inch is shown as one figure
STRETCH_MIN_ABOVE_M = 0.05               # a reference robot must read this far above the nominal


def _team_int(v) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _r(v, nd=3):
    return None if v is None else round(float(v), nd)


def _fuel_doc(md) -> Optional[dict]:
    fa = getattr(md, "fuel_attribution", None)
    if fa is None:
        ff = getattr(md, "floor_fuel", None)
        if isinstance(ff, dict) and (ff.get("point_attribution") or ff.get("volleys")):
            fa = ff
    return fa if isinstance(fa, dict) else None


def trench_class(n: int, n_trench: int, n_trench_matches: int, p: dict) -> str:
    share = n_trench / n if n else 0.0
    if n >= int(p["bump_min_crossings"]) and share <= float(p["bump_max_share"]):
        return "bump"
    if (n_trench >= int(p["trench_min_crossings"]) and n_trench_matches >= int(p["trench_min_matches"])
            and share >= float(p["trench_min_share"])):
        return "trench"
    return "unknown"


def image_class(height_m: Optional[float], clearance_m: float, p: dict) -> str:
    if height_m is None:
        return "unknown"
    if height_m <= clearance_m + float(p["fits_margin_m"]):
        return "fits"
    if height_m >= clearance_m + float(p["tall_margin_m"]):
        return "tall"
    return "unknown"


_IMAGE_TO_HEIGHT = {"fits": "trench", "tall": "bump", "unknown": "unknown"}


def combine(trench: str, image: str) -> tuple:
    """(class, source, agree) from the trench-use class and the image class:
    trench use decides when known, the image class otherwise."""
    a, b = trench, _IMAGE_TO_HEIGHT.get(image, "unknown")
    if a != "unknown":
        if b == "unknown":
            return a, "trench", None
        return (a, "both", True) if a == b else (a, "trench", False)
    if b != "unknown":
        return b, "image", None
    return "unknown", None, None


def shooter_type(side_rel: Optional[float], peak_rel: Optional[float], p: dict) -> tuple:
    """(computed_type, lean): the confident call ("drum" | "turret" | None) and
    the hint for a person verifying ("drum" | "turret" | None without side data).
    A confident drum needs both side-by-side balls and at least the event's
    typical fire rate; a confident turret only rarely-side-by-side balls."""
    if side_rel is None:
        return None, None
    lean = "drum" if side_rel >= 1.0 else "turret"
    if side_rel >= float(p["drum_side_rel"]) and peak_rel is not None and peak_rel >= float(p["drum_peak_rel"]):
        return "drum", lean
    if side_rel <= float(p["turret_side_rel"]):
        return "turret", lean
    return None, lean


KNOWN_SHOOTERS_PATH = Path(__file__).resolve().parents[1] / "known_shooters.json"
_KNOWN_CACHE: dict = {}


def _json_once(path: Path) -> dict:
    """A small JSON object file, read once per path; {} when missing or invalid."""
    key = str(path)
    if key not in _KNOWN_CACHE:
        try:
            doc = json.loads(Path(path).read_text())
            if not isinstance(doc, dict):
                raise ValueError("not an object")
        except (OSError, ValueError):
            doc = {}
        _KNOWN_CACHE[key] = doc
    return _KNOWN_CACHE[key]


def known_shooters(year: int, path: Optional[Path] = None) -> dict:
    """{team: "drum" | "turret"} scout labels for ``year`` from
    known_shooters.json (read once per path); {} when missing or invalid."""
    out: dict = {}
    yr = _json_once(Path(path or KNOWN_SHOOTERS_PATH)).get(str(year))
    if isinstance(yr, dict):
        for kind in ("drum", "turret"):
            for t in yr.get(kind) or ():
                ti = _team_int(t)
                if ti is not None:
                    out[ti] = kind
    return out


KNOWN_HEIGHTS_PATH = Path(__file__).resolve().parents[1] / "known_heights.json"


def known_heights(year: int, path: Optional[Path] = None, key: str = "heights_in") -> dict:
    """{team: true height in m} of reference robots for ``year`` from
    known_heights.json (read once per path); {} when missing or invalid.
    ``key`` "heights_in" = measured (tape or CAD), "estimates_in" = a person's
    estimate, which only ever widens a figure into a range."""
    out: dict = {}
    yr = _json_once(Path(path or KNOWN_HEIGHTS_PATH)).get(str(year))
    hs = yr.get(key) if isinstance(yr, dict) else None
    if isinstance(hs, dict):
        for t, h in hs.items():
            ti = _team_int(t)
            try:
                hm = float(h) * M_PER_IN
            except (TypeError, ValueError):
                continue
            if ti is not None and hm > 0:
                out[ti] = hm
    return out


def stretch_height(anchored_m: Optional[float], nominal_m: float, g: float) -> Optional[float]:
    """Displayed height: unchanged at or below the typical trench robot
    (``nominal_m``), the part above it stretched by ``g``."""
    if anchored_m is None:
        return None
    return anchored_m if anchored_m <= nominal_m else nominal_m + g * (anchored_m - nominal_m)


@register
class Archetype(Metric):
    key = "archetype"
    title = "Robot archetypes"
    version = 11            # 11: peak/burst count a re-acquired ball once
    years = (2026,)
    description = ("Height class (fits under the TRENCH or too tall: from trench use and from "
                   "image height) and a provisional shooter type (drum vs turret) per team.")
    default_params = {
        "margin_m": barrier_crossings.MARGIN_M, "max_gap_s": barrier_crossings.MAX_GAP_S,
        "v_max": barrier_crossings.V_MAX_MPS,
        "trench_min_crossings": 4, "trench_min_matches": 3, "trench_min_share": 0.10,
        "bump_max_share": 0.06, "bump_min_crossings": 15,
        "height_quantile": 25, "height_min_obs": 100, "height_min_matches": 2,
        "fits_margin_m": 0.02, "tall_margin_m": 0.065,
        "height_event_anchor": True, "height_ref_min_teams": 8, "trench_bot_margin_m": 0.025,
        "height_reference_stretch": False, "height_stretch_default": 1.5,
        "height_estimate_range": True,
        "stream_min_chunks": 15, "stream_ref_min_teams": 8,
        "side_min_n": 150, "side_ref_min_teams": 8, "drum_side_rel": 1.20, "turret_side_rel": 0.65,
        "drum_peak_rel": 1.0,
    }
    param_bounds = {
        "margin_m": (0.0, 1.0), "max_gap_s": (0.2, 15.0), "v_max": (1.0, 20.0),
        "trench_min_crossings": (1, 100), "trench_min_matches": (1, 30),
        "trench_min_share": (0.0, 1.0), "bump_max_share": (0.0, 1.0),
        "bump_min_crossings": (1, 500),
        "height_quantile": (1, 99), "height_min_obs": (1, 100000), "height_min_matches": (1, 30),
        "fits_margin_m": (-0.3, 0.3), "tall_margin_m": (-0.3, 0.5),
        "height_ref_min_teams": (1, 500), "trench_bot_margin_m": (-0.2, 0.3),
        "height_stretch_default": (1.0, 2.5),
        "stream_min_chunks": (1, 1000), "stream_ref_min_teams": (1, 200),
        "side_min_n": (1, 1000000), "side_ref_min_teams": (1, 200),
        "drum_side_rel": (0.5, 10.0), "turret_side_rel": (0.0, 2.0), "drum_peak_rel": (0.5, 2.0),
    }

    def compute(self, matches: list, params: dict) -> dict:
        from web.field.overlay_geometry import TRENCH_CLEARANCE_M
        p = {**self.default_params, **(params or {})}
        year = matches[0].year if matches else 2026
        rules = field_rules.auto_rules(year)
        clearance = float(TRENCH_CLEARANCE_M)

        n_matches: Counter = Counter()
        lanes: dict = defaultdict(Counter)
        trench_matches: dict = defaultdict(set)
        heights: dict = defaultdict(list)
        height_matches: Counter = Counter()
        peak_wins: dict = defaultdict(list)
        burst_wins: dict = defaultdict(list)
        stream: dict = defaultdict(list)
        side: dict = defaultdict(lambda: [0, 0])          # team -> [beside, n]

        for md in matches:
            roster = {int(t) for a in ("red", "blue") for t in (md.alliances.get(a) or [])
                      if t is not None}
            roster |= {int(t) for t in (md.teams or {})}
            for t in roster:
                n_matches[t] += 1
            if rules is not None:
                for t, tm in (md.teams or {}).items():
                    for c in barrier_crossings.crossings(
                            tm.samples or (), rules, float(p["margin_m"]),
                            float(p["max_gap_s"]), float(p["v_max"])):
                        lanes[int(t)][c["lane"]] += 1
                        if c["lane"] == "trench":
                            trench_matches[int(t)].add(md.match_key)
            for t, hs in (getattr(md, "robot_height", None) or {}).items():
                ti = _team_int(t)
                if ti is not None and hs:
                    heights[ti].extend(float(h) for h in hs)
                    height_matches[ti] += 1
            fa = _fuel_doc(md)
            bt = (fa or {}).get("ball_tracking") or {}
            for src, dst in ((bt.get("peak_windows_by_robot"), peak_wins),
                             (bt.get("burst_windows_by_robot"), burst_wins)):
                for rk, ws in (src or {}).items():
                    ti = _team_int(rk)
                    if ti is not None:
                        dst[ti].extend(int(c) for c in ws or ())
            for rk, rows in (bt.get("stream_width_by_robot") or {}).items():
                ti = _team_int(rk)
                if ti is not None:
                    stream[ti].extend(float(row[0]) for row in rows or () if row)
            for rk, c in (bt.get("side_by_side_by_robot") or {}).items():
                ti = _team_int(rk)
                if ti is not None and isinstance(c, dict):
                    side[ti][0] += int(c.get("beside") or 0)
                    side[ti][1] += int(c.get("n") or 0)

        hits = peak_rate.PEAK_MIN_HITS
        # pass 1: trench-use class and the RAW image-height summary per team
        trench_of: dict = {}
        raw_of: dict = {}
        for t in sorted(n_matches):
            lc = lanes.get(t, Counter())
            n_cross = sum(lc.values())
            n_tr = lc.get("trench", 0)
            trench_of[t] = {"class": trench_class(n_cross, n_tr, len(trench_matches.get(t, ())), p),
                            "crossings": n_cross, "trench_crossings": n_tr,
                            "bump_crossings": lc.get("bump", 0), "other_crossings": lc.get("other", 0),
                            "trench_share": _r(n_tr / n_cross) if n_cross else None,
                            "matches_with_trench": len(trench_matches.get(t, ()))}
            hs = heights.get(t, [])
            hm = height_matches.get(t, 0)
            enough = len(hs) >= int(p["height_min_obs"]) and hm >= int(p["height_min_matches"])
            raw_of[t] = robot_height.summarise(hs, float(p["height_quantile"])) if enough else \
                {"height_m": None, "p10_m": None, "p50_m": None, "n": len(hs)}

        # per-event anchor: the calibration leaves an event-wide height bias of
        # several cm (same robots read +7..10 cm higher at 2026cascmp than at
        # 2026cur), while the ordering within an event is good. Teams seen using
        # the trench are built just under its clearance, so their median sets it.
        ref = [raw_of[t]["height_m"] for t in raw_of
               if trench_of[t]["class"] == "trench" and raw_of[t]["height_m"] is not None]
        ref_med = round(float(median(ref)), 4) if ref else None
        anchored = bool(p["height_event_anchor"]) and len(ref) >= int(p["height_ref_min_teams"])
        offset = (clearance - float(p["trench_bot_margin_m"])) - ref_med if anchored else 0.0

        def shift(v):
            return None if v is None else round(v + offset, 3)

        # display stretch above the typical trench robot, fitted to robots of
        # known height (the image method compresses tall robots)
        nominal = clearance - float(p["trench_bot_margin_m"])
        stretch_refs: list = []
        if not (anchored and bool(p["height_reference_stretch"])):
            g, g_src = 1.0, "off"
        else:
            for rt, true_m in sorted(known_heights(year).items()):
                a = shift(raw_of[rt]["height_m"]) if rt in raw_of else None
                if a is None or a < nominal + STRETCH_MIN_ABOVE_M:
                    continue
                stretch_refs.append({"team": rt, "true_in": _r(true_m / M_PER_IN, 1),
                                     "anchored_in": _r(a / M_PER_IN, 1),
                                     "stretch": _r((true_m - nominal) / (a - nominal))})
            if stretch_refs:
                g = min(STRETCH_MAX, max(STRETCH_MIN, float(median(r["stretch"] for r in stretch_refs))))
                g_src = "reference"
            else:
                g, g_src = float(p["height_stretch_default"]), "default"

        def show(v):
            v = stretch_height(v, nominal, g)
            return None if v is None else round(v, 3)

        # an ESTIMATED reference height never moves a figure: it turns a tall
        # robot's figure into a range, from the reading as it stands up to that
        # reading stretched to fit the estimate
        est_refs: list = []
        g_est = None
        if anchored and g_src != "reference" and bool(p["height_estimate_range"]):
            for rt, est_m in sorted(known_heights(year, key="estimates_in").items()):
                a = shift(raw_of[rt]["height_m"]) if rt in raw_of else None
                if a is None or a < nominal + STRETCH_MIN_ABOVE_M:
                    continue
                est_refs.append({"team": rt, "estimate_in": _r(est_m / M_PER_IN, 1),
                                 "anchored_in": _r(a / M_PER_IN, 1),
                                 "stretch": _r((est_m - nominal) / (a - nominal))})
            if est_refs:
                g_est = min(STRETCH_MAX, max(STRETCH_MIN, float(median(r["stretch"] for r in est_refs))))

        # stream width relative to the event's typical width: its scale in ball
        # diameters differs between events (camera, ball size in the image)
        sw_of = {t: (round(float(median(stream[t])), 3)
                     if len(stream.get(t, ())) >= int(p["stream_min_chunks"]) else None)
                 for t in n_matches}
        sw_known = [v for v in sw_of.values() if v is not None]
        sw_relative = len(sw_known) >= int(p["stream_ref_min_teams"]) and median(sw_known) > 0
        sw_event_med = round(float(median(sw_known)), 3) if sw_known else None

        # side-by-side share, pooled over the event, relative to the event median
        sbs_of = {t: (round(side[t][0] / side[t][1], 4)
                      if side.get(t) and side[t][1] >= int(p["side_min_n"]) else None)
                  for t in n_matches}
        sbs_known = [v for v in sbs_of.values() if v is not None]
        sbs_med = float(median(sbs_known)) if sbs_known else None
        sbs_relative = (len(sbs_known) >= int(p["side_ref_min_teams"])
                        and sbs_med is not None and sbs_med > 0)
        labels = known_shooters(year)

        # the event's typical peak fire rate (gates the confident drum call)
        peak_of = {t: peak_rate.sustained_peak(peak_wins.get(t, ()), peak_rate.PEAK_MIN_HITS)
                   for t in n_matches}
        peak_known = [v for v in peak_of.values() if v is not None]
        peak_med = float(median(peak_known)) if peak_known else None
        peak_relative = (len(peak_known) >= int(p["side_ref_min_teams"])
                         and peak_med is not None and peak_med > 0)

        teams: dict = {}
        c_counts: Counter = Counter()
        verify: list = []
        h_counts: Counter = Counter()
        s_counts: Counter = Counter()
        b_counts: Counter = Counter()
        disagreements: list = []
        sc = {"labelled": 0, "right": 0, "wrong": 0, "verify": 0}   # the rule scored against scout labels
        conflicts: list = []
        for t in sorted(n_matches):
            trench, raw = trench_of[t], raw_of[t]
            tcls = trench["class"]
            h_m = shift(raw["height_m"])
            icls = image_class(h_m, clearance, p)
            # a robot seen using the trench is known to fit under it: whatever it
            # reads above the nominal is measurement error, so it is not stretched
            stretched = g_src != "off" and tcls != "trench" and h_m is not None
            h_show = show(h_m) if stretched else h_m
            image = {"class": icls, "height_m": h_show, "anchored_height_m": h_m, "stretched": stretched,
                     "raw_height_m": raw["height_m"],
                     "height_in": _r(h_show / M_PER_IN, 1) if h_show is not None else None,
                     "p10_m": shift(raw["p10_m"]), "p50_m": shift(raw["p50_m"]),
                     "height_range_in": None,
                     "n": len(heights.get(t, [])), "matches": height_matches.get(t, 0)}
            if g_est is not None and tcls != "trench" and h_show is not None:
                hi = stretch_height(h_show, nominal, g_est)
                if hi - h_show >= HEIGHT_RANGE_MIN_M:
                    image["height_range_in"] = [_r(h_show / M_PER_IN, 1), _r(hi / M_PER_IN, 1)]
            hcls, hsrc, agree = combine(tcls, icls)
            if agree is False:
                conflicts.append(t)
            h_counts[hcls] += 1

            peak = peak_of[t]
            burst = peak_rate.sustained_peak(burst_wins.get(t, ()), hits)
            sw = stream.get(t, [])
            sw_med = sw_of[t]
            sw_rel = (round(sw_med / float(median(sw_known)), 3)
                      if sw_relative and sw_med is not None else None)
            sbs = sbs_of[t]
            sbs_rel = round(sbs / sbs_med, 3) if sbs_relative and sbs is not None else None
            peak_rel = round(peak / peak_med, 3) if peak_relative and peak is not None else None
            computed, lean = shooter_type(sbs_rel, peak_rel, p)
            stype, basis = computed, ("side_by_side" if computed else None)
            confidence = "confident" if computed else "verify"
            scout_label = labels.get(t)             # ground truth only: never sets the type
            scout_agrees = None
            if scout_label is not None:
                sc["labelled"] += 1
                if computed is None:
                    sc["verify"] += 1
                else:
                    scout_agrees = computed == scout_label
                    sc["right" if scout_agrees else "wrong"] += 1
                    if not scout_agrees:
                        disagreements.append(t)
            s_counts[stype or "unknown"] += 1
            b_counts[basis or "none"] += 1
            c_counts[confidence] += 1
            if confidence == "verify":
                verify.append(t)

            teams[str(t)] = {
                "team_number": t, "matches": n_matches[t], "n_counted": n_matches[t],
                "rank": None, "low_data": tcls == "unknown" and icls == "unknown",
                "height": {"class": hcls, "source": hsrc, "agree": agree,
                           "trench": trench, "image": image},
                "shooter": {"type": stype, "basis": basis, "computed_type": computed,
                            "lean": lean, "confidence": confidence,
                            "needs_verification": confidence == "verify",
                            "scout_label": scout_label, "scout_agrees": scout_agrees,
                            "provisional": True, "peak_rel": peak_rel,
                            "side_by_side_share": sbs, "side_by_side_rel": sbs_rel,
                            "side_by_side_n": side[t][1] if t in side else 0,
                            "peak_fire_rate_bps": peak, "burst_balls_025s": burst,
                            "stream_width_bd": sw_med, "stream_width_rel": sw_rel,
                            "stream_chunks": len(sw)},
            }

        if anchored:
            anchor_txt = (f"Image heights are shifted per event ({offset:+.3f} m here) so the "
                          f"{len(ref)} teams seen using the trench sit {float(p['trench_bot_margin_m']):.3f} m "
                          f"under its clearance: the camera calibration alone leaves an event-wide "
                          f"bias of several cm. ")
            if g_src != "off":
                anchor_txt += (
                    f"The inches shown are calibrated in two steps: that shift, then the part "
                    f"above the typical trench robot is stretched by {g:.2f}x, a factor fitted to "
                    + ("a robot of known height at this event"
                       if g_src == "reference" else "a default factor measured at other events")
                    + ", because uncorrected the image method under-reads tall robots by roughly "
                      "a third of the excess. Expect about +-2 in on tall robots. Robots seen "
                      "using the trench are known to fit under it, so their figure is not "
                      "stretched. ")
            if g_est is not None:
                anchor_txt += (
                    "A tall robot's height is given as a range: the low end is the camera "
                    "reading, the high end is that reading scaled so a robot whose height is "
                    f"estimated at {est_refs[0]['estimate_in']:.0f} in (team {est_refs[0]['team']}) "
                    "comes out right. ")
        else:
            anchor_txt = (f"Image heights are unanchored (raw camera heights, which can carry an "
                          f"event-wide bias of several cm): only {len(ref)} teams seen using the "
                          f"trench have an image height, fewer than "
                          f"{int(p['height_ref_min_teams'])} needed to anchor them. "
                          if bool(p["height_event_anchor"]) else
                          "Image heights are unanchored (anchoring turned off), so they can carry "
                          "an event-wide bias of several cm from the camera calibration. ")
        return {
            "teams": teams, "params": p, "trench_clearance_m": round(clearance, 4),
            "height_calibration": {"anchored": anchored, "offset_m": round(offset, 4),
                                   "reference_teams": len(ref), "reference_median_raw_m": ref_med,
                                   "stretch": round(g, 3), "stretch_source": g_src,
                                   "stretch_references": stretch_refs,
                                   "estimate_stretch": round(g_est, 3) if g_est is not None else None,
                                   "estimate_references": est_refs},
            "stream_calibration": {"relative": bool(sw_relative), "median_bd": sw_event_med,
                                   "teams": len(sw_known)},
            "side_calibration": {"relative": bool(sbs_relative),
                                 "median_share": round(sbs_med, 4) if sbs_med is not None else None,
                                 "teams": len(sbs_known),
                                 "peak_reference_bps": round(peak_med, 2) if peak_relative else None,
                                 "peak_reference_teams": len(peak_known)},
            "event_summary": {
                "height_class": {k: h_counts.get(k, 0) for k in ("trench", "bump", "unknown")},
                "shooter_type": {k: s_counts.get(k, 0) for k in ("drum", "turret", "unknown")},
                "height_conflicts": sorted(conflicts),
                "shooter_basis": {k: b_counts.get(k, 0) for k in ("side_by_side", "none")},
                "shooter_label_disagreements": sorted(disagreements),
                "shooter_confidence": {k: c_counts.get(k, 0) for k in ("confident", "verify")},
                "shooter_scout_check": dict(sc),
                "shooter_verify_teams": sorted(verify),
            },
            "legend": (
                f"Height class: a team that regularly drives under the TRENCH "
                f"({clearance:.3f} m clearance) is a trench bot, one that crosses the barrier "
                f"often but never there is a bump bot; separately, the low quartile of its "
                f"image height says it fits under or is too tall, and the two methods are "
                f"combined: trench use decides when it is known, the measured height decides "
                f"when the robot's crossings are too few to tell, and teams where the two "
                f"disagree are listed. "
                + anchor_txt +
                "Shooter type: a drum launches several balls side by side, a turret single "
                "file. It is decided from the tracked balls alone, at two levels: confident = the "
                "tracked balls are clear (a drum's balls fly side by side AND it fires at least "
                "as fast as the event's typical robot; a turret's balls rarely sit side by "
                "side); verify = not clear enough, a person should check, and the lean is only "
                "a hint. Checked against pit scouting at two events, confident calls were right "
                "about 19 times in 20 and covered about half the teams; those thresholds were "
                "chosen on the same two events, so expect a little worse elsewhere."),
        }
