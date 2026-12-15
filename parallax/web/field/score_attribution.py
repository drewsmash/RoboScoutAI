"""Actual-match-score point attribution for shooting & passing (2026 REBUILT).

Combines:
  1. Per-robot shooting/passing intervals from ``FuelLaunchDetector``.
  2. High-Hz (60 Hz) hub-bound ball counts, fire rates, ambiguity flags, and
     total airborne ball counts from ``AirborneBallTracker``.
  3. Actual match score deltas from live scoreboard OCR (``ScoreOcrFilter`` /
     ``meta.json`` ``scores``) AND optional official TBA ``hubScore`` shift
     breakdowns (which strip tower climbs & fouls cleanly).
  4. Match13 per-team teleop/auto Expected Points (xP) ratios from
     ``web.match13``.

Tiered attribution cascade for every actual-score increment:
  * **Tier 1 (``solo``)**: Only 1 robot on the alliance is shooting in the
    flight+scoreboard latency window -> 100% of actual points go to it, and its
    empirical solo fire rate (balls/s) is calibrated.
  * **Tier 2A (``fire_rate_direct``)**: 2+ teammates shooting simultaneously
    with clean high-Hz visual ball separation -> split actual points in
    proportion to each robot's measured high-Hz hub-bound ball count / fire rate.
  * **Tier 2B (``fire_rate_solo_cal``)**: 2+ teammates shooting simultaneously
    where direct visual separation is ambiguous, but each active shooter's
    mechanical fire rate was calibrated from solo volleys in the same match ->
    split by ``solo_fire_rate_bps * active_s``.
  * **Tier 3 (``match13_xp``)**: When fire-rate separation isn't feasible,
    verify/count total balls in the air and split actual points by each active
    shooter's **Match13 teleop xP ratio** (or auto xP in auto), weighted by
    overlap duration. Falls back cleanly to duration ratio if Match13 data is
    unavailable.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from web import match13
from web.scouting.games import rebuilt2026


@dataclass
class AttributionConfig:
    # Flight (~0.5 s) + hub sensor (~0.4 s) + scoreboard OCR lag (~0.5-1.5 s)
    latency_min_s: float = 0.25
    latency_max_s: float = 3.20
    latency_expand_max_s: float = 4.50

    # Active shooter inclusion inside lookback window
    shoot_active_thresh: float = 0.36
    shoot_soft_thresh: float = 0.16

    # Fire-rate separation feasibility thresholds (for multi-robot overlap)
    min_direct_balls: float = 2.0
    max_ambiguity_frac: float = 0.45
    solo_cal_min_s: float = 1.5
    solo_cal_min_pts: float = 4.0
    min_fire_rate_bps: float = 0.8
    max_fire_rate_bps: float = 22.0

    # Non-fuel jump guard (e.g. +10/+20/+30 endgame climb or +15 foul when idle)
    non_fuel_jump_min: int = 10

    # Match13 xP ratio floor
    match13_min_xp: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)


def _ev_get(ev: Any, key: str, default: Any = None) -> Any:
    if isinstance(ev, Mapping):
        return ev.get(key, default)
    return getattr(ev, key, default)


def _normalize_events(ball_events: Sequence[Any]) -> list[dict]:
    out = []
    for ev in ball_events or ():
        out.append({
            "t_launch": float(_ev_get(ev, "t_launch", 0.0)),
            "t_end": float(_ev_get(ev, "t_end", 0.0)),
            "kind": str(_ev_get(ev, "kind", "airborne")),
            "alliance": _ev_get(ev, "alliance"),
            "robot": _ev_get(ev, "robot"),
            "ambiguous": bool(_ev_get(ev, "ambiguous", False)),
            "hub_bound": bool(_ev_get(ev, "hub_bound", False)),
            "mult": float(_ev_get(ev, "mult", _ev_get(ev, "multiplicity", 1)) or 1.0),
        })
    out.sort(key=lambda e: e["t_launch"])
    return out


def _summarize_ball_window(
    events: Sequence[dict],
    air_samples: Sequence[tuple[float, Mapping[str, int]]],
    t0: float,
    t1: float,
    alliance: str,
) -> dict:
    clean_by_r: dict[str, float] = defaultdict(float)
    all_by_r: dict[str, float] = defaultdict(float)
    ambig = 0.0
    unattr = 0.0
    total = 0.0
    for ev in events:
        if not ev["hub_bound"] or ev["alliance"] != alliance:
            continue
        tl = ev["t_launch"]
        if tl < t0 or tl > t1:
            continue
        m = ev["mult"]
        total += m
        rb = ev["robot"]
        if rb is not None:
            all_by_r[str(rb)] += m
            if ev["ambiguous"]:
                ambig += m
            else:
                clean_by_r[str(rb)] += m
        else:
            unattr += m
    air_vals = [
        int(cnts.get(alliance, 0))
        for ts, cnts in (air_samples or ())
        if t0 <= ts <= t1
    ]
    ambig_frac = (ambig + unattr) / total if total > 0.0 else 1.0
    return {
        "clean_by_r": dict(clean_by_r),
        "all_by_r": dict(all_by_r),
        "total_hub_balls": total,
        "unattr_hub_balls": unattr,
        "ambiguity_frac": ambig_frac,
        "mean_balls_in_air": float(np.mean(air_vals)) if air_vals else 0.0,
        "peak_balls_in_air": max(air_vals) if air_vals else 0,
    }


def _de_lag_samples(
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
) -> tuple[list[tuple[float, str, str, str, float, float, bool, float, float]], bool]:
    """Flatten launch timeline into lag-compensated tuples plus whether ``has_box`` telemetry exists.

    Each tuple is ``(t_eff, robot, alliance, action, shoot_score, dt, has_box, dist_hub_m, ax_m)``.
    """
    L_m, W_m = 16.541, 8.069
    by_r: dict[str, list[tuple[float, str, str, float, bool, float, float]]] = defaultdict(list)
    has_box_telemetry = False
    for t_s, st_map in launch_timeline or ():
        for rk, st in (st_map or {}).items():
            lag = float(st.get("t_lag_s") or 0.0)
            t_eff = max(0.0, float(t_s) - lag)
            al = str(st.get("alliance") or "blue")
            act = str(st.get("action") or "idle")
            sc = float(st.get("shoot_score") or 0.0)
            if "has_box" in st:
                has_box_telemetry = True
                hb = bool(st.get("has_box"))
            else:
                hb = True
            dist_hub = st.get("dist_hub_m")
            ax_m = -1.0
            if st.get("x") is not None and st.get("y") is not None:
                rx, ry = float(st["x"]), float(st["y"])
                ax_m = (L_m - rx) if al == "red" else rx
                if dist_hub is None:
                    hx = (L_m - 4.625) if al == "red" else 4.625
                    dist_hub = float(np.hypot(rx - hx, ry - W_m * 0.5))
            dh = float(dist_hub) if dist_hub is not None else 99.0
            by_r[str(rk)].append((t_eff, al, act, sc, hb, dh, ax_m))

    flat: list[tuple[float, str, str, str, float, float, bool, float, float]] = []
    for rk, rows in by_r.items():
        rows.sort(key=lambda x: x[0])
        dts = [rows[i + 1][0] - rows[i][0] for i in range(len(rows) - 1) if rows[i + 1][0] > rows[i][0]]
        med_dt = float(np.median(dts)) if dts else 0.1
        med_dt = max(0.02, min(0.5, med_dt))
        for i, (t_eff, al, act, sc, hb, dh, ax_m) in enumerate(rows):
            if i + 1 < len(rows):
                dt = max(0.02, min(0.5, rows[i + 1][0] - t_eff))
            else:
                dt = med_dt
            flat.append((t_eff, rk, al, act, sc, dt, hb, dh, ax_m))
    flat.sort(key=lambda x: x[0])
    return flat, has_box_telemetry


def _shift_bucket_name(period: Optional[str], remaining: Optional[float]) -> str:
    p = str(period or "").lower()
    if p in ("auto", "auto_pause"):
        return "auto"
    if p == "teleop":
        if remaining is not None:
            return rebuilt2026.teleop_shift(float(remaining))
        return "teleop"
    return "unknown"


def _choose_multi_robot_weights(
    active_robots: list[str],
    active_s: Mapping[str, float],
    win_balls: Mapping[str, Any],
    solo_rates: Mapping[str, float],
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]],
    period: str,
    cfg: AttributionConfig,
) -> tuple[dict[str, float], str]:
    """Compute normalized attribution weights across 2+ simultaneous shooters."""
    clean_by_r = win_balls["clean_by_r"]
    total_clean = sum(float(clean_by_r.get(r, 0.0)) for r in active_robots)
    ambig_frac = float(win_balls["ambiguity_frac"])

    # Tier 2A: Direct high-Hz visual fire-rate / ball-count separation
    # Require >=2 active shooters with clean visual counts (if only 1 of 2+ active shooters
    # has clean balls, the other(s) are likely occluded/merged — fall through to solo_cal / M13).
    n_with_clean = sum(1 for r in active_robots if float(clean_by_r.get(r, 0.0)) > 0.0)
    max_ambig = min(cfg.max_ambiguity_frac, 0.38) if period == "auto" else cfg.max_ambiguity_frac

    # Dense rapid-fire streams (>=8.5 b/s, e.g. dual-barrel/high-rate shooters) visibly merge
    # in flight and under-count discrete 60Hz blobs relative to slower teammates; when all
    # active shooters have calibrated solo rates and visual counts are severely under-counted,
    # prefer empirical solo_cal over merged-stream blob counts.
    all_have_solo = all(r in solo_rates for r in active_robots)
    any_ultra_rapid = any(solo_rates.get(r, 0.0) >= 8.5 for r in active_robots)
    exp_total_solo = (
        sum(solo_rates[r] * max(float(active_s.get(r, 0.2)), 0.2) for r in active_robots)
        if all_have_solo else 0.0
    )
    merged_rapid_stream = bool(
        all_have_solo and any_ultra_rapid and exp_total_solo > 0.0
        and total_clean < 0.45 * exp_total_solo
    )

    if (
        not merged_rapid_stream
        and total_clean >= cfg.min_direct_balls
        and ambig_frac <= max_ambig
        and n_with_clean >= 2
    ):
        raw_w = {}
        for r in active_robots:
            cb = float(clean_by_r.get(r, 0.0))
            if r in solo_rates:
                # Rescue dense rapid-fire streams where visual blob counting under-counts
                # a robot's already-calibrated solo fire rate.
                exp_b = solo_rates[r] * max(float(active_s.get(r, 0.2)), 0.2)
                floor_frac = 0.65 if solo_rates[r] >= 8.5 else 0.35
                raw_w[r] = max(cb, floor_frac * exp_b) if cb > 0.0 else (floor_frac * exp_b)
            elif cb > 0.0:
                raw_w[r] = cb
            else:
                raw_w[r] = 0.35
        tot = sum(raw_w.values())
        if tot > 0.0:
            return {r: raw_w[r] / tot for r in active_robots}, "fire_rate_direct"

    # Tier 2B: Solo-calibrated empirical fire rate from isolated volleys in this match
    if all(r in solo_rates for r in active_robots):
        raw_w = {
            r: solo_rates[r] * max(float(active_s.get(r, 0.2)), 0.2)
            for r in active_robots
        }
        tot = sum(raw_w.values())
        if tot > 0.0:
            return {r: raw_w[r] / tot for r in active_robots}, "fire_rate_solo_cal"

    # Tier 3: Total balls in air + Match13 teleop (or auto) xP ratios
    xp_w, used_m13 = match13.xp_ratios(
        active_robots, match13_xp,
        period=("auto" if period == "auto" else "teleop"),
        min_xp=cfg.match13_min_xp,
    )
    if used_m13:
        raw_w = {
            r: xp_w[r] * max(float(active_s.get(r, 0.2)), 0.2)
            for r in active_robots
        }
        tot = sum(raw_w.values())
        if tot > 0.0:
            return {r: raw_w[r] / tot for r in active_robots}, "match13_xp"

    # Last resort when neither fire rates nor Match13 xP are available: active duration ratio
    raw_w = {r: max(float(active_s.get(r, 0.1)), 0.1) for r in active_robots}
    tot = sum(raw_w.values())
    return {r: raw_w[r] / tot for r in active_robots}, "duration_fallback"


def attribute_match_points(
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
    score_timeline: Sequence[tuple[float, Mapping[str, int], Optional[str], Optional[float]]],
    *,
    ball_events: Sequence[Any] = (),
    air_samples: Sequence[tuple[float, Mapping[str, int]]] = (),
    tba_hub_scores: Optional[Mapping[str, Mapping[str, Any]]] = None,
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]] = None,
    alliances: Optional[Mapping[str, Sequence[Any]]] = None,
    cfg: Optional[AttributionConfig] = None,
) -> dict[str, Any]:
    """Attribute actual match points to individual shooting robots across a full match.

    Parameters
    ----------
    launch_timeline:
        ``[(t_s, {robot_key: state_dict}), ...]`` on the SAME clock as ``score_timeline``
        and ``ball_events`` (typically match time ``t_match`` or source video ``t_s``).
    score_timeline:
        ``[(t_s, {"blue": int, "red": int}, period, remaining), ...]`` sorted by ``t_s``.
    ball_events:
        High-Hz ``CountedBallEvent``s (or dicts) from ``AirborneBallTracker``.
    air_samples:
        High-Hz ``[(t_s, {"blue": n_in_air, "red": n_in_air}), ...]`` from ``AirborneBallTracker``.
    tba_hub_scores:
        Optional official TBA ``hubScore`` breakdown per alliance:
        ``{"blue": {"autoCount": ..., "teleopCount": ..., "shift1Count": ..., ...}, "red": {...}}``.
    match13_xp:
        Optional Match13 per-team xP map from ``web.match13.get_match_team_xp(...)``.
    alliances:
        Optional roster ``{"blue": ["3128", ...], "red": [...]}``.
    """
    cfg = cfg or AttributionConfig()
    events = _normalize_events(ball_events)
    flat_launch, has_box_telemetry = _de_lag_samples(launch_timeline)

    # Collect roster / known robots per alliance
    roster: dict[str, list[str]] = {"blue": [], "red": []}
    has_explicit_roster: dict[str, bool] = {"blue": False, "red": False}
    for al in ("blue", "red"):
        seen = set()
        for t in (alliances or {}).get(al) or ():
            if t is not None:
                s = str(t).strip()
                if s and s not in seen:
                    seen.add(s)
                    roster[al].append(s)
        if roster[al]:
            has_explicit_roster[al] = True
        else:
            for _t, rk, ral, _act, _sc, _dt, _hb, _dh, _ax in flat_launch:
                if ral == al and rk not in seen:
                    seen.add(rk)
                    roster[al].append(rk)
    roster_set = {al: set(roster[al]) for al in ("blue", "red")}

    # Compute total shooting duration & high-Hz ball counts per robot (for telemetry & fire rates)
    shoot_s_total: dict[str, float] = defaultdict(float)
    shoot_s_by_shift: dict[tuple[str, str], float] = defaultdict(float)
    pass_s_total: dict[str, float] = defaultdict(float)
    shots_counted_by_r: dict[str, float] = defaultdict(float)
    clean_shots_by_r: dict[str, float] = defaultdict(float)
    passes_counted_by_r: dict[str, float] = defaultdict(float)

    # Build quick lookup from t_s -> (period, remaining) using score_timeline
    sc_sorted = sorted(score_timeline or (), key=lambda x: float(x[0]))
    sc_ts = np.array([float(x[0]) for x in sc_sorted], float) if sc_sorted else np.zeros(0, float)

    def _period_shift_at(t_q: float) -> tuple[str, str]:
        if len(sc_ts) == 0:
            return "teleop", "unknown"
        idx = int(np.searchsorted(sc_ts, t_q))
        idx = max(0, min(len(sc_sorted) - 1, idx))
        p_raw = str(sc_sorted[idx][2] or "").lower()
        p = "auto" if p_raw in ("auto", "auto_pause") else (p_raw or "unknown")
        rem = sc_sorted[idx][3]
        return p, _shift_bucket_name(p_raw, rem)

    for t_eff, rk, _al, act, _sc, dt, _hb, _dh, _ax in flat_launch:
        if act == "shooting":
            shoot_s_total[rk] += dt
            _p, sh = _period_shift_at(t_eff)
            shoot_s_by_shift[(rk, sh)] += dt
        elif act == "passing":
            pass_s_total[rk] += dt

    for ev in events:
        rb = ev["robot"]
        if rb is None:
            continue
        rb = str(rb)
        if ev["kind"] == "shooting" and ev["hub_bound"]:
            shots_counted_by_r[rb] += ev["mult"]
            if not ev["ambiguous"]:
                clean_shots_by_r[rb] += ev["mult"]
        elif ev["kind"] == "passing":
            passes_counted_by_r[rb] += ev["mult"]

    # Extract positive OCR score increments per alliance
    increments: list[dict[str, Any]] = []
    prev_scores: dict[str, Optional[int]] = {"blue": None, "red": None}
    for t_s, sc_map, period, remaining in sc_sorted:
        p_raw = str(period or "").lower()
        if p_raw in ("auto", "auto_pause"):
            p_str = "auto"
        elif p_raw:
            p_str = p_raw
        else:
            p_str = "unknown"
        sh_name = _shift_bucket_name(p_raw, remaining)
        for al in ("blue", "red"):
            v = (sc_map or {}).get(al)
            if v is None:
                continue
            iv = int(v)
            pv = prev_scores[al]
            if pv is not None and iv > pv:
                increments.append({
                    "t": float(t_s),
                    "alliance": al,
                    "delta": int(iv - pv),
                    "score_after": iv,
                    "period": p_str,
                    "shift": sh_name,
                })
            if pv is None or iv >= pv:
                prev_scores[al] = iv

    # Helper: gather active & soft shooting evidence + visibility context for an alliance in [w0, w1]
    def _window_evidence(t_now: float, al: str, lat_max: float) -> tuple[dict[str, float], dict[str, float], dict, float, dict]:
        w0 = t_now - lat_max
        w1 = t_now - cfg.latency_min_s
        if w1 < w0:
            w1 = t_now
        rset = roster_set[al]
        active_s: dict[str, float] = defaultdict(float)
        soft_s: dict[str, float] = defaultdict(float)
        unlabelled_s = 0.0
        boxed_roster: set[str] = set()
        az_boxed_roster: set[str] = set()
        min_dist_hub: dict[str, float] = {}
        for t_eff, rk, ral, act, sc, dt, hb, dh, ax_m in flat_launch:
            if ral != al or t_eff < w0 or t_eff > w1:
                continue
            if has_explicit_roster[al] and rk not in rset:
                if act == "shooting" or sc >= cfg.shoot_active_thresh:
                    unlabelled_s += dt
                continue
            if hb:
                boxed_roster.add(rk)
                if ax_m < 0.0 or ax_m <= 5.8:
                    az_boxed_roster.add(rk)
            if dh < min_dist_hub.get(rk, 99.0):
                min_dist_hub[rk] = dh
            if act == "shooting" or sc >= cfg.shoot_active_thresh:
                active_s[rk] += dt
            elif sc >= cfg.shoot_soft_thresh:
                soft_s[rk] += dt * max(0.2, sc)
        wb = _summarize_ball_window(events, air_samples, w0, t_now, al)
        if has_explicit_roster[al]:
            wb["clean_by_r"] = {k: v for k, v in wb["clean_by_r"].items() if k in rset}
            wb["all_by_r"] = {k: v for k, v in wb["all_by_r"].items() if k in rset}

        # Determine which explicit roster teammates were missing/unboxed in this window
        if has_box_telemetry and has_explicit_roster[al] and len(roster[al]) >= 2:
            missing_roster = [r for r in roster[al] if r not in boxed_roster]
        else:
            missing_roster = []
            boxed_roster = set(roster[al])
            az_boxed_roster = set(roster[al])

        # Only admit a non-LaunchNet robot into active_s from 60Hz balls if strongly confirmed (>=4 clean balls)
        for rb, cnt in wb["clean_by_r"].items():
            if cnt >= 4.0 and rb not in active_s:
                active_s[rb] = max(active_s[rb], 0.45)

        # Missing/unboxed shooter recovery (conservation of 3 robots):
        # When hub-bound balls launch from an UNBOXED origin (robot is None) while teammate(s)
        # have no visible box in main, ONLY trigger unboxed-teammate recovery if no non-Hub-front
        # visible teammate is already confirmed shooting (otherwise the unattributed rim balls
        # likely belong to the already-active shooter, not to an idle unboxed teammate!).
        unattr_b = float(wb.get("unattr_hub_balls") or 0.0)
        non_hub_active = [
            r for r in active_s
            if min_dist_hub.get(r, 99.0) > 2.1 or wb["clean_by_r"].get(r, 0.0) >= 2.0
        ]
        if missing_roster and unattr_b >= 2.0 and not non_hub_active:
            unlabelled_s = max(unlabelled_s, 1.0)

        win_ctx = {
            "boxed": boxed_roster,
            "az_boxed": az_boxed_roster,
            "missing": missing_roster,
            "min_dist_hub": min_dist_hub,
            "unattr_only_missing": bool(missing_roster and unattr_b >= 2.0 and not active_s and not soft_s),
        }
        return dict(active_s), dict(soft_s), wb, unlabelled_s, win_ctx

    def _is_suspect_missing_solo(
        r_only: str,
        inc: Mapping[str, Any],
        wb: Mapping[str, Any],
        win_ctx: Mapping[str, Any],
    ) -> bool:
        """True when 1 visible robot claims solo while >=1 teammate is unboxed/missing and
        evidence suggests the unboxed robot (fast/corner/behind-Hub) is contributing."""
        missing = win_ctx["missing"]
        if not missing:
            return False
        clean_r = float(wb["clean_by_r"].get(r_only, 0.0))
        if clean_r >= 2.0:
            return False
        unattr_b = float(wb.get("unattr_hub_balls") or 0.0)
        delta = float(inc["delta"])
        per = str(inc["period"])
        dh = float(win_ctx["min_dist_hub"].get(r_only, 99.0))
        if unattr_b >= 1.0:
            return True
        if per == "auto" and dh <= 2.1 and delta >= 3.0:
            return True
        if delta >= 5.0:
            return True
        return False

    # PASS 1: Inspect every increment, resolve solo shooters first & calibrate empirical solo fire rates
    solo_pts_acc: dict[str, float] = defaultdict(float)
    solo_s_acc: dict[str, float] = defaultdict(float)
    solo_intervals_counted: dict[str, float] = defaultdict(float)  # last t_end per robot to avoid double counting dt
    prepped: list[tuple[dict, dict[str, float], dict[str, float], dict, float, dict]] = []

    for inc in increments:
        act_s, soft_s, wb, unlab_s, wctx = _window_evidence(inc["t"], inc["alliance"], cfg.latency_max_s)
        if not act_s and not soft_s and wb["total_hub_balls"] <= 0.0:
            # Try slightly wider latency window (broadcast scoreboard sometimes lags 3.5-4.5s)
            act_s, soft_s, wb, unlab_s, wctx = _window_evidence(inc["t"], inc["alliance"], cfg.latency_expand_max_s)
        prepped.append((inc, act_s, soft_s, wb, unlab_s, wctx))

        # Only calibrate solo rate when no unlabelled or suspicious unboxed teammate is co-shooting!
        if len(act_s) == 1 and unlab_s < 0.35:
            r_only = next(iter(act_s))
            if _is_suspect_missing_solo(r_only, inc, wb, wctx):
                continue
            solo_pts_acc[r_only] += float(inc["delta"])
            # Track non-overlapping wall time covered by solo increments
            prev_t = solo_intervals_counted.get(r_only, -1e9)
            w0 = max(prev_t, inc["t"] - cfg.latency_max_s)
            w1 = inc["t"] - cfg.latency_min_s
            if w1 > w0:
                solo_s_acc[r_only] += min(act_s[r_only], w1 - w0)
            solo_intervals_counted[r_only] = max(prev_t, w1)

    solo_rates: dict[str, float] = {}
    for rk, pts in solo_pts_acc.items():
        dur = solo_s_acc.get(rk, 0.0)
        if dur >= cfg.solo_cal_min_s and pts >= cfg.solo_cal_min_pts:
            rate = float(pts) / max(dur, 0.1)
            solo_rates[rk] = max(cfg.min_fire_rate_bps, min(cfg.max_fire_rate_bps, rate))

    def _split_with_missing_or_unlabelled(
        r_only: str,
        r_dur: float,
        others: list[str],
        other_dur: float,
        period: str,
    ) -> tuple[dict[str, float], str]:
        cands = [r_only] + [o for o in others if o != r_only]
        xp_w, used_m13 = match13.xp_ratios(
            cands, match13_xp,
            period=("auto" if period == "auto" else "teleop"),
            min_xp=cfg.match13_min_xp,
        )
        o_list = [o for o in others if o != r_only]
        o_xp_sum = sum(xp_w.get(o, 1.0) for o in o_list) or 1.0
        raw_w = {r_only: xp_w.get(r_only, 1.0) * max(float(r_dur), 0.2)}
        for o in o_list:
            raw_w[o] = xp_w.get(o, 1.0) * (max(float(other_dur), 0.2) * (xp_w.get(o, 1.0) / o_xp_sum))
        tot_w = sum(raw_w.values()) or 1.0
        return {r: v / tot_w for r, v in raw_w.items()}, ("match13_xp" if used_m13 else "duration_fallback")

    # PASS 2: Attribute every OCR increment using the tiered cascade
    ocr_pts_by_robot: dict[str, float] = defaultdict(float)
    ocr_pts_by_robot_period: dict[tuple[str, str], float] = defaultdict(float)
    ocr_pts_by_robot_shift: dict[tuple[str, str], float] = defaultdict(float)
    method_pts: dict[str, float] = defaultdict(float)
    robot_method_pts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    non_fuel_pts: dict[str, float] = {"blue": 0.0, "red": 0.0}
    attributed_events: list[dict] = []

    for inc, act_s, soft_s, wb, unlab_s, wctx in prepped:
        al = inc["alliance"]
        delta = float(inc["delta"])
        period = inc["period"]
        shift = inc["shift"]
        t_s = inc["t"]

        weights: dict[str, float] = {}
        method = "unattributed"

        if len(act_s) == 1 and unlab_s >= 0.6 and len(roster[al]) >= 2:
            # An unlabelled/missing teammate is co-shooting alongside the 1 labelled shooter:
            # avoid giving 100% as fake solo; split using equal-duration Match13 xP / solo prior
            # (never inflate duration of an unboxed robot above the visible robot).
            r_only = next(iter(act_s))
            others = wctx["missing"] or [r for r in roster[al] if r != r_only]
            r_dur = max(float(act_s[r_only]), 0.4)
            other_dur = min(r_dur, max(0.4, float(unlab_s))) if wctx["missing"] else float(unlab_s)
            weights, method = _split_with_missing_or_unlabelled(
                r_only, r_dur, others, other_dur, period,
            )
        elif len(act_s) == 1:
            r_only = next(iter(act_s))
            if _is_suspect_missing_solo(r_only, inc, wb, wctx):
                # Missing/unboxed teammate while visible robot lacks clean visual ball proof:
                # split across [r_only] + missing_roster weighted by Match13 xP at equal duration.
                r_dur = max(float(act_s[r_only]), 0.4)
                weights, method = _split_with_missing_or_unlabelled(
                    r_only, r_dur, wctx["missing"], r_dur, period,
                )
            else:
                weights = {r_only: 1.0}
                method = "solo"
        elif len(act_s) >= 2:
            active_list = sorted(act_s.keys())
            weights, method = _choose_multi_robot_weights(
                active_list, act_s, wb, solo_rates, match13_xp, period, cfg,
            )
        elif soft_s:
            if len(soft_s) == 1:
                r_only = next(iter(soft_s))
                if wctx["missing"] and delta >= 6.0 and float(wb["clean_by_r"].get(r_only, 0.0)) < 2.0:
                    weights, sub_m = _split_with_missing_or_unlabelled(
                        r_only, soft_s[r_only], wctx["missing"], max(0.85, float(soft_s[r_only])), period,
                    )
                    method = f"soft_{sub_m}"
                else:
                    weights = {r_only: 1.0}
                    method = "soft_solo"
            else:
                soft_list = sorted(soft_s.keys())
                weights, sub_m = _choose_multi_robot_weights(
                    soft_list, soft_s, wb, solo_rates, match13_xp, period, cfg,
                )
                method = f"soft_{sub_m}"
        elif wb["total_hub_balls"] > 0.0 or wb["peak_balls_in_air"] > 0:
            # Balls were in the air heading to hub, but robot shooter missed LaunchNet
            if wb["clean_by_r"]:
                tot_c = sum(wb["clean_by_r"].values())
                # If only 1-2 noisy balls landed on a single robot while a teammate is unboxed
                # during a large burst (delta >= 5), avoid awarding 100% fake balls_only.
                if (
                    len(wb["clean_by_r"]) == 1
                    and tot_c < 3.0
                    and delta >= 5.0
                    and wctx["missing"]
                ):
                    r_only = next(iter(wb["clean_by_r"]))
                    weights, method = _split_with_missing_or_unlabelled(
                        r_only, 0.5, wctx["missing"], 0.5, period,
                    )
                else:
                    weights = {r: v / tot_c for r, v in wb["clean_by_r"].items()}
                    method = "balls_only"
            elif roster[al]:
                # If unattributed hub-bound balls are flying while teammate(s) are unboxed
                # and no visible robot fired LaunchNet, prioritize the unboxed/missing robot(s)
                # (or all unboxed + alliance-zone robots when balls are generic).
                if wctx.get("unattr_only_missing") and wctx["missing"]:
                    cands = list(wctx["missing"])
                else:
                    cands = [
                        r for r in roster[al]
                        if (r in wctx["missing"]) or (r in wctx["az_boxed"])
                    ] or roster[al]
                xp_w, used_m13 = match13.xp_ratios(
                    cands, match13_xp,
                    period=("auto" if period == "auto" else "teleop"),
                    min_xp=cfg.match13_min_xp,
                )
                weights = xp_w
                method = "airborne_match13_xp" if used_m13 else "airborne_uniform"
        else:
            # No shooter detected AND no hub-bound balls in air: likely climb / foul jump!
            if delta >= cfg.non_fuel_jump_min and shift in ("endgame", "auto", "unknown"):
                non_fuel_pts[al] += delta
                method_pts["non_fuel_ignored"] += delta
                attributed_events.append({
                    "t": round(t_s, 2), "alliance": al, "delta": int(delta),
                    "period": period, "shift": shift, "method": "non_fuel_ignored",
                    "balls_in_air": wb["peak_balls_in_air"], "splits": {},
                })
                continue
            # Small score drift (e.g. delayed hub ball rolling through after volley ended)
            if roster[al]:
                # Prefer already-seen shooters or missing teammates over visibly idle neutral-zone robots
                prior_shooters = [r for r in roster[al] if shoot_s_total.get(r, 0.0) > 0.3]
                cands = prior_shooters or roster[al]
                xp_w, used_m13 = match13.xp_ratios(
                    cands, match13_xp,
                    period=("auto" if period == "auto" else "teleop"),
                    min_xp=cfg.match13_min_xp,
                )
                weights = xp_w
                method = "residual_match13_xp" if used_m13 else "residual_uniform"

        splits = {}
        for rk, w in weights.items():
            pts = delta * float(w)
            ocr_pts_by_robot[rk] += pts
            ocr_pts_by_robot_period[(rk, period)] += pts
            ocr_pts_by_robot_shift[(rk, shift)] += pts
            robot_method_pts[rk][method] += pts
            splits[rk] = round(pts, 2)
        method_pts[method] += delta
        attributed_events.append({
            "t": round(t_s, 2),
            "alliance": al,
            "delta": int(delta),
            "period": period,
            "shift": shift,
            "method": method,
            "hub_balls_counted": round(float(wb["total_hub_balls"]), 1),
            "balls_in_air": int(wb["peak_balls_in_air"]),
            "ambiguity_frac": round(float(wb["ambiguity_frac"]), 2),
            "splits": splits,
        })

    # PASS 3: Optional official TBA hubScore reconciliation (strips climbs/fouls & handles OCR gaps)
    final_auto: dict[str, float] = defaultdict(float)
    final_teleop: dict[str, float] = defaultdict(float)
    final_shifts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    reconciled_with_tba = False

    SHIFT_TBA_KEYS = (
        ("auto", "autoCount", "auto"),
        ("transition", "transitionCount", "teleop"),
        ("shift1", "shift1Count", "teleop"),
        ("shift2", "shift2Count", "teleop"),
        ("shift3", "shift3Count", "teleop"),
        ("shift4", "shift4Count", "teleop"),
        ("endgame", "endgameCount", "teleop"),
    )

    def _shift_fallback_shares(al_teams: list[str], sh_name: str, per_name: str) -> dict[str, float]:
        sh_dur = {r: shoot_s_by_shift.get((r, sh_name), 0.0) for r in al_teams}
        active_sh = [r for r, d in sh_dur.items() if d > 0.15]
        if active_sh:
            xp_w, _ = match13.xp_ratios(active_sh, match13_xp, period=per_name, min_xp=cfg.match13_min_xp)
            raw = {
                r: sh_dur[r] * solo_rates.get(r, xp_w.get(r, 1.0) * 10.0)
                for r in active_sh
            }
            s_raw = sum(raw.values())
            if s_raw > 0.0:
                return {r: raw.get(r, 0.0) / s_raw for r in al_teams}
        xp_w, _ = match13.xp_ratios(al_teams, match13_xp, period=per_name, min_xp=cfg.match13_min_xp)
        return xp_w

    for al in ("blue", "red"):
        al_teams = roster[al]
        tba_al = (tba_hub_scores or {}).get(al) if isinstance(tba_hub_scores, Mapping) else None
        has_shift_tba = bool(
            isinstance(tba_al, Mapping)
            and any(tba_al.get(k) is not None for _, k, _ in SHIFT_TBA_KEYS[1:])
        )
        has_period_tba = bool(
            isinstance(tba_al, Mapping)
            and (tba_al.get("autoCount") is not None or tba_al.get("teleopCount") is not None
                 or tba_al.get("auto") is not None or tba_al.get("teleop") is not None)
        )

        if has_shift_tba and al_teams:
            reconciled_with_tba = True
            for sh_name, tba_k, per_name in SHIFT_TBA_KEYS:
                target = float(tba_al.get(tba_k) or 0.0)
                if target <= 0.0:
                    continue
                # Distribute official shift fuel count using our OCR-attributed shift shares.
                # Guard against frozen/broken OCR (e.g. 7 OCR pts vs 133 TBA pts) by smoothly
                # blending with shift fallback prior whenever OCR coverage < 45% on large shifts.
                ocr_sh = {r: ocr_pts_by_robot_shift.get((r, sh_name), 0.0) for r in al_teams}
                tot_ocr = sum(ocr_sh.values())
                if tot_ocr > 0.0:
                    ocr_shares = {r: v / tot_ocr for r, v in ocr_sh.items()}
                    if target >= 15.0 and tot_ocr < 0.45 * target:
                        fb_shares = _shift_fallback_shares(al_teams, sh_name, per_name)
                        w_ocr = max(0.0, min(1.0, tot_ocr / (0.45 * target)))
                        shares = {
                            r: w_ocr * ocr_shares[r] + (1.0 - w_ocr) * fb_shares.get(r, 0.0)
                            for r in al_teams
                        }
                    else:
                        shares = ocr_shares
                else:
                    shares = _shift_fallback_shares(al_teams, sh_name, per_name)
                for r, w in shares.items():
                    pts = target * w
                    final_shifts[r][sh_name] += pts
                    if per_name == "auto":
                        final_auto[r] += pts
                    else:
                        final_teleop[r] += pts
        elif has_period_tba and al_teams:
            reconciled_with_tba = True
            for per_name, k1, k2 in (("auto", "autoCount", "auto"), ("teleop", "teleopCount", "teleop")):
                target = float(tba_al.get(k1) if tba_al.get(k1) is not None else (tba_al.get(k2) or 0.0))
                if target <= 0.0:
                    continue
                ocr_p = {r: ocr_pts_by_robot_period.get((r, per_name), 0.0) for r in al_teams}
                tot_ocr = sum(ocr_p.values())
                if tot_ocr > 0.0:
                    ocr_shares = {r: v / tot_ocr for r, v in ocr_p.items()}
                    if target >= 15.0 and tot_ocr < 0.45 * target:
                        xp_w, _ = match13.xp_ratios(al_teams, match13_xp, period=per_name, min_xp=cfg.match13_min_xp)
                        w_ocr = max(0.0, min(1.0, tot_ocr / (0.45 * target)))
                        shares = {
                            r: w_ocr * ocr_shares[r] + (1.0 - w_ocr) * xp_w.get(r, 0.0)
                            for r in al_teams
                        }
                    else:
                        shares = ocr_shares
                else:
                    xp_w, _ = match13.xp_ratios(al_teams, match13_xp, period=per_name, min_xp=cfg.match13_min_xp)
                    shares = xp_w
                for r, w in shares.items():
                    if per_name == "auto":
                        final_auto[r] += target * w
                    else:
                        final_teleop[r] += target * w
        else:
            # No TBA breakdown: use live OCR attributed totals directly
            for r in al_teams:
                final_auto[r] += ocr_pts_by_robot_period.get((r, "auto"), 0.0)
                final_teleop[r] += (
                    ocr_pts_by_robot_period.get((r, "teleop"), 0.0)
                    + ocr_pts_by_robot_period.get((r, "unknown"), 0.0)
                )

    # Collect shooting robot locations (~0.5 s cadence) per robot for shot charts & analytics
    L_m, W_m = 16.541, 8.069
    hub_xy = {"blue": (4.625, W_m * 0.5), "red": (L_m - 4.625, W_m * 0.5)}
    shoot_locs_by_r: dict[str, list[dict]] = defaultdict(list)
    last_loc_t: dict[str, float] = {}
    for t_s, st_map in launch_timeline or ():
        for rk, st in (st_map or {}).items():
            if st.get("action") != "shooting":
                continue
            al = str(st.get("alliance") or "blue")
            if has_explicit_roster.get(al) and str(rk) not in roster_set[al]:
                continue
            if st.get("x") is None or st.get("y") is None:
                continue
            lag = float(st.get("t_lag_s") or 0.0)
            t_eff = max(0.0, float(t_s) - lag)
            if (t_eff - last_loc_t.get(str(rk), -1e9)) < 0.45:
                continue
            last_loc_t[str(rk)] = t_eff
            x, y = float(st["x"]), float(st["y"])
            ax, ay = (L_m - x, W_m - y) if al == "red" else (x, y)
            hx, hy = hub_xy.get(al, (4.625, W_m * 0.5))
            dist_m = float(np.hypot(x - hx, y - hy))
            per_s, sh_s = _period_shift_at(t_eff)
            shoot_locs_by_r[str(rk)].append({
                "t": round(t_eff, 2),
                "period": per_s,
                "shift": sh_s,
                "x": round(x, 2),
                "y": round(y, 2),
                "ax": round(ax, 2),
                "ay": round(ay, 2),
                "dist_to_hub_m": round(dist_m, 2),
            })

    # Assemble per-robot summary
    robots_out: dict[str, dict] = {}
    for al in ("blue", "red"):
        for rk in roster[al]:
            auto_p = float(final_auto.get(rk, 0.0))
            tele_p = float(final_teleop.get(rk, 0.0))
            tot_p = auto_p + tele_p
            sh_s = float(shoot_s_total.get(rk, 0.0))
            est_rate = (
                solo_rates.get(rk)
                if rk in solo_rates
                else (tot_p / sh_s if sh_s >= 1.0 and tot_p > 0 else (
                    shots_counted_by_r.get(rk, 0.0) / sh_s if sh_s >= 1.0 else None
                ))
            )
            locs = shoot_locs_by_r.get(rk) or []
            mean_pos = (
                [round(float(np.mean([p["x"] for p in locs])), 2),
                 round(float(np.mean([p["y"] for p in locs])), 2)]
                if locs else None
            )
            mean_pos_al = (
                [round(float(np.mean([p["ax"] for p in locs])), 2),
                 round(float(np.mean([p["ay"] for p in locs])), 2)]
                if locs else None
            )
            dists_m = [p["dist_to_hub_m"] for p in locs]
            dist_stats = (
                {
                    "mean": round(float(np.mean(dists_m)), 2),
                    "min": round(float(np.min(dists_m)), 2),
                    "max": round(float(np.max(dists_m)), 2),
                }
                if dists_m else None
            )
            robots_out[rk] = {
                "robot": rk,
                "alliance": al,
                "auto_points": round(auto_p, 1),
                "teleop_points": round(tele_p, 1),
                "total_points": round(tot_p, 1),
                "ocr_points": round(float(ocr_pts_by_robot.get(rk, 0.0)), 1),
                "shooting_s": round(sh_s, 2),
                "passing_s": round(float(pass_s_total.get(rk, 0.0)), 2),
                "shots_counted_60hz": int(round(shots_counted_by_r.get(rk, 0.0))),
                "clean_shots_60hz": int(round(clean_shots_by_r.get(rk, 0.0))),
                "passes_counted_60hz": int(round(passes_counted_by_r.get(rk, 0.0))),
                "solo_fire_rate_bps": round(float(solo_rates[rk]), 2) if rk in solo_rates else None,
                "estimated_fire_rate_bps": round(float(est_rate), 2) if est_rate is not None else None,
                "mean_shooting_pos": mean_pos,
                "mean_shooting_pos_alliance": mean_pos_al,
                "shooting_dist_to_hub_m": dist_stats,
                "shooting_positions": locs,
                "method_points": {k: round(v, 1) for k, v in sorted(robot_method_pts.get(rk, {}).items())},
                "shift_points": {k: round(v, 1) for k, v in sorted(final_shifts.get(rk, {}).items())},
            }

    return {
        "reconciled_with_tba": reconciled_with_tba,
        "used_match13": bool(match13_xp),
        "robots": robots_out,
        "alliance_totals": {
            al: {
                "auto_points": round(sum(robots_out[r]["auto_points"] for r in roster[al]), 1),
                "teleop_points": round(sum(robots_out[r]["teleop_points"] for r in roster[al]), 1),
                "total_points": round(sum(robots_out[r]["total_points"] for r in roster[al]), 1),
                "non_fuel_ignored": round(non_fuel_pts[al], 1),
            }
            for al in ("blue", "red")
        },
        "method_totals": {k: round(v, 1) for k, v in sorted(method_pts.items())},
        "events": attributed_events,
    }


def enrich_volleys_with_balls(
    volleys: Sequence[dict],
    ball_events: Sequence[Any],
    attribution: Optional[Mapping[str, Any]] = None,
) -> list[dict]:
    """Attach high-Hz ball counts, fire rates, and attributed points to each volley dict."""
    events = _normalize_events(ball_events)
    attr_events = list((attribution or {}).get("events") or ())
    out = []
    for v in volleys or ():
        v_copy = dict(v)
        rk = str(v.get("robot") or "")
        act = str(v.get("action") or "")
        t0 = float(v.get("t_start") or 0.0)
        t1 = float(v.get("t_end") or t0)
        dur = max(0.1, float(v.get("duration_s") or (t1 - t0)))
        pad0, pad1 = t0 - 0.35, t1 + 0.35

        balls = 0.0
        clean_balls = 0.0
        for ev in events:
            if str(ev.get("robot") or "") != rk:
                continue
            if not (pad0 <= ev["t_launch"] <= pad1):
                continue
            if act == "shooting" and ev["hub_bound"]:
                balls += ev["mult"]
                if not ev["ambiguous"]:
                    clean_balls += ev["mult"]
            elif act == "passing" and ev["kind"] == "passing":
                balls += ev["mult"]
                if not ev["ambiguous"]:
                    clean_balls += ev["mult"]

        v_copy["balls_counted"] = int(round(balls))
        v_copy["clean_balls_counted"] = int(round(clean_balls))
        v_copy["fire_rate_bps"] = round(balls / dur, 2) if balls > 0 else 0.0

        if act == "shooting" and attr_events:
            v_pts = 0.0
            for ae in attr_events:
                ta = float(ae.get("t") or 0.0)
                if (t0 + 0.2) <= ta <= (t1 + 3.2):
                    v_pts += float((ae.get("splits") or {}).get(rk, 0.0))
            v_copy["attributed_points"] = round(v_pts, 1)
        out.append(v_copy)
    return out


def attribute_live_increment(
    alliance: str,
    t_now: float,
    delta: int,
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
    ball_tracker: Any = None,
    solo_rates: Optional[Mapping[str, float]] = None,
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]] = None,
    period: str = "teleop",
    cfg: Optional[AttributionConfig] = None,
) -> tuple[dict[str, float], str]:
    """Lightweight online version for live OCR score updates in ``web/app.py``.

    Returns ``(weights_by_robot_key, method_name)`` where weights sum to 1.0
    (or empty dict when no shooting/ball evidence exists).
    """
    cfg = cfg or AttributionConfig()
    w0 = float(t_now) - cfg.latency_max_s
    w1 = float(t_now) - cfg.latency_min_s

    active_s: dict[str, float] = defaultdict(float)
    soft_s: dict[str, float] = defaultdict(float)
    # Scan only recent tail of launch_timeline
    recent = []
    for t_s, st_map in reversed(launch_timeline or ()):
        if float(t_s) < w0 - 1.0:
            break
        recent.append((float(t_s), st_map))
    recent.reverse()

    flat, _ = _de_lag_samples(recent)
    for t_eff, rk, ral, act, sc, dt, _hb, _dh, _ax in flat:
        if ral != alliance or t_eff < w0 or t_eff > w1:
            continue
        if act == "shooting" or sc >= cfg.shoot_active_thresh:
            active_s[rk] += dt
        elif sc >= cfg.shoot_soft_thresh:
            soft_s[rk] += dt * max(0.2, sc)

    if ball_tracker is not None:
        ws = ball_tracker.summarize_window(w0, float(t_now), alliance)
        wb = {
            "clean_by_r": ws["per_robot_clean"],
            "all_by_r": ws["per_robot_all"],
            "total_hub_balls": ws["total_hub_balls"],
            "ambiguity_frac": ws["ambiguity_frac"],
            "mean_balls_in_air": ws["mean_balls_in_air"],
            "peak_balls_in_air": ws["peak_balls_in_air"],
        }
    else:
        wb = {
            "clean_by_r": {}, "all_by_r": {}, "total_hub_balls": 0.0,
            "ambiguity_frac": 1.0, "mean_balls_in_air": 0.0, "peak_balls_in_air": 0,
        }

    for rb, cnt in wb["clean_by_r"].items():
        if cnt >= 4.0 and rb not in active_s:
            active_s[rb] = max(active_s[rb], 0.45)

    if len(active_s) == 1:
        return {next(iter(active_s)): 1.0}, "solo"
    if len(active_s) >= 2:
        return _choose_multi_robot_weights(
            sorted(active_s.keys()), active_s, wb, solo_rates or {}, match13_xp, period, cfg,
        )
    if soft_s:
        if len(soft_s) == 1:
            return {next(iter(soft_s)): 1.0}, "soft_solo"
        w, m = _choose_multi_robot_weights(
            sorted(soft_s.keys()), soft_s, wb, solo_rates or {}, match13_xp, period, cfg,
        )
        return w, f"soft_{m}"
    if wb["clean_by_r"]:
        tot = sum(wb["clean_by_r"].values())
        return {r: v / tot for r, v in wb["clean_by_r"].items()}, "balls_only"
    return {}, "none"
