"""Floor-fuel availability, auto clearing & inactive-shift feeding (2026 REBUILT).

Consumes ``MatchData.floor_fuel`` (loaded from ``floor_fuel.json.gz`` in each
replay directory). Matches without floor-fuel data are listed under
``floor_fuel_missing`` and skipped cleanly so partial backfills work.

Outputs:
  * ``shift_maps``: event-wide average floor-fuel density grid per 2026 shift
    (``auto``, ``transition``, ``shift1``..``shift4``, ``endgame``) for
    predictive strategy.
  * ``match_summaries``: per-match auto neutral clearing, zone availability,
    and per-alliance inactive-shift own-zone fuel inflow (feeding/passing).
  * ``teams``: per-team rankings (standard ``ranking.assign_ranks`` contract)
    for inactive-shift feeding inflow attributed by neutral/opponent-zone
    presence, auto neutral clearing, and active-shift own-zone availability.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from web.field.floor_fuel import decode_grid
from web.scouting import field_rules, ranking
from web.scouting.games import rebuilt2026
from web.scouting.registry import Metric, register

SHIFT_NAMES = ("auto", "transition", "shift1", "shift2", "shift3", "shift4", "endgame")


def _frame_shift(fr: dict) -> str:
    period = str(fr.get("period") or "").lower()
    if period == "auto":
        return "auto"
    if period == "teleop" and fr.get("remaining") is not None:
        return rebuilt2026.teleop_shift(float(fr["remaining"]))
    return "unknown"


def _inactive_inflow_m2(frames: list[dict], alliance: str, hub_auto: dict) -> tuple[float, list[tuple[float, float]]]:
    """Positive net floor-fuel mass gain (m^2) in ``alliance``'s own zone
    during its inactive shifts, plus the ``(t0, t1)`` intervals where that
    inflow occurred (for attributing feeding among teammates)."""
    zkey = f"{alliance}_alliance"
    by_shift: dict[str, list[dict]] = defaultdict(list)
    for fr in frames:
        period = str(fr.get("period") or "").lower()
        rem = fr.get("remaining")
        if period != "teleop" or rem is None:
            continue
        if rebuilt2026.bucket(period, float(rem), alliance, hub_auto) == rebuilt2026.INACTIVE:
            by_shift[rebuilt2026.teleop_shift(float(rem))].append(fr)

    total_inflow = 0.0
    intervals: list[tuple[float, float]] = []
    for _sname, sframes in sorted(by_shift.items()):
        sframes = [f for f in sframes if f.get("t_match") is not None and zkey in (f.get("zones") or {})]
        if len(sframes) < 4:
            continue
        sframes.sort(key=lambda f: float(f["t_match"]))
        k = max(1, min(3, len(sframes) // 4))
        start_m = float(np.median([f["zones"][zkey]["mass"] for f in sframes[:k]]))
        end_m = float(np.median([f["zones"][zkey]["mass"] for f in sframes[-k:]]))
        gain = max(0.0, end_m - start_m)
        total_inflow += gain
        intervals.append((float(sframes[0]["t_match"]), float(sframes[-1]["t_match"])))
    return total_inflow, intervals


def _alliance_zone_mean(frames: list[dict], alliance: str, hub_auto: dict,
                        target_bucket: str) -> float | None:
    zkey = f"{alliance}_alliance"
    vals = []
    for fr in frames:
        period = str(fr.get("period") or "").lower()
        rem = fr.get("remaining")
        if not period:
            continue
        b = rebuilt2026.bucket(period, float(rem) if rem is not None else None, alliance, hub_auto)
        if b == target_bucket and zkey in (fr.get("zones") or {}):
            vals.append(float(fr["zones"][zkey]["mass"]))
    return float(np.mean(vals)) if vals else None


@register
class FloorFuelMetric(Metric):
    key = "floor_fuel"
    title = "Floor fuel & feeding"
    version = 1
    years = (2026,)
    description = (
        "Floor-fuel density, auto neutral-zone clearing, shift-by-shift field "
        "availability maps, and inactive-shift feeding/passing inflow."
    )
    default_params = {"min_matches": 1, "min_feed_zone_s": 2.0}
    param_bounds = {"min_matches": (1, 20), "min_feed_zone_s": (0.0, 30.0)}
    honors_exclude_dead = True

    def compute(self, matches: list, params: dict) -> dict:
        min_matches = int(params.get("min_matches", self.default_params["min_matches"]))
        min_feed_s = float(params.get("min_feed_zone_s", self.default_params["min_feed_zone_s"]))
        year = matches[0].year if matches else 2026
        rules = field_rules.auto_rules(year)
        az_x = rules.alliance_zone_x if rules and rules.alliance_zone_x else 4.0

        shift_sums: dict[str, np.ndarray] = {}
        shift_cnts: dict[str, int] = defaultdict(int)
        grid_meta: dict | None = None

        match_summaries: list[dict] = []
        missing: list[str] = []

        team_rows: dict[int, list[dict]] = defaultdict(list)

        for md in matches:
            ff = getattr(md, "floor_fuel", None)
            if not ff or not (ff.get("frames") or []):
                missing.append(md.match_key)
                continue

            frames = ff["frames"]
            g = ff.get("grid") or {}
            nx, ny = int(g.get("nx") or 0), int(g.get("ny") or 0)
            scale = float(g.get("density_scale") or 255.0)
            if grid_meta is None and nx > 0 and ny > 0:
                grid_meta = {"nx": nx, "ny": ny, "cell_m": g.get("cell_m", 0.25)}

            # Accumulate event-wide shift density maps
            if nx > 0 and ny > 0 and grid_meta and nx == grid_meta["nx"] and ny == grid_meta["ny"]:
                for fr in frames:
                    sh = _frame_shift(fr)
                    if sh not in SHIFT_NAMES:
                        continue
                    d, _ = decode_grid(fr, nx, ny, density_scale=scale)
                    if sh not in shift_sums:
                        shift_sums[sh] = np.zeros((ny, nx), np.float64)
                    shift_sums[sh] += d
                    shift_cnts[sh] += 1

            # Auto neutral-zone clearing
            auto_fr = sorted(
                (f for f in frames if str(f.get("period") or "").lower() == "auto"
                 and f.get("t_match") is not None and "neutral" in (f.get("zones") or {})),
                key=lambda f: float(f["t_match"]),
            )
            auto_start = auto_end = auto_cleared = auto_clear_frac = None
            if len(auto_fr) >= 4:
                k = max(1, min(3, len(auto_fr) // 4))
                auto_start = float(np.median([f["zones"]["neutral"]["mass"] for f in auto_fr[:k]]))
                auto_end = float(np.median([f["zones"]["neutral"]["mass"] for f in auto_fr[-k:]]))
                auto_cleared = max(0.0, auto_start - auto_end)
                auto_clear_frac = auto_cleared / auto_start if auto_start > 0.1 else None

            # Inactive-shift feeding inflow & active-shift own-zone availability
            inflows: dict[str, float] = {}
            inflow_intervals: dict[str, list] = {}
            active_own: dict[str, float | None] = {}
            for alliance in ("blue", "red"):
                inf, ivs = _inactive_inflow_m2(frames, alliance, md.hub_auto)
                inflows[alliance] = inf
                inflow_intervals[alliance] = ivs
                active_own[alliance] = _alliance_zone_mean(
                    frames, alliance, md.hub_auto, rebuilt2026.ACTIVE,
                )

            # Mean zone summaries over the match
            mean_zones = {}
            for zn in ("blue_alliance", "neutral", "red_alliance"):
                zlist = [f["zones"][zn] for f in frames if zn in (f.get("zones") or {})]
                if zlist:
                    mean_zones[zn] = {
                        "mean_mass_m2": ranking.r(np.mean([z["mass"] for z in zlist]), 3),
                        "mean_clear_frac": ranking.r(np.mean([z.get("clear_frac", 0.0) for z in zlist]), 3),
                        "mean_sparse_frac": ranking.r(np.mean([z.get("sparse_frac", 0.0) for z in zlist]), 3),
                        "mean_dense_frac": ranking.r(np.mean([z.get("dense_frac", 0.0) for z in zlist]), 3),
                        "mean_piece_count": ranking.r(np.mean([z.get("piece_count", 0) for z in zlist]), 1),
                    }

            match_summaries.append({
                "match_key": md.match_key,
                "comp_level": md.comp_level,
                "set_number": md.set_number,
                "match_number": md.match_number,
                "n_snapshots": len(frames),
                "auto_neutral_start_m2": ranking.r(auto_start, 3),
                "auto_neutral_end_m2": ranking.r(auto_end, 3),
                "auto_neutral_cleared_m2": ranking.r(auto_cleared, 3),
                "auto_neutral_clear_frac": ranking.r(auto_clear_frac, 3),
                "inactive_inflow_m2": {a: ranking.r(inflows[a], 3) for a in ("blue", "red")},
                "active_own_zone_m2": {a: ranking.r(active_own[a], 3) for a in ("blue", "red")},
                "mean_zones": mean_zones,
            })

            # Per-team shooting/passing volley totals (when present in sidecar)
            volleys = ff.get("volleys") or []
            shoot_s_by_team: dict[int, float] = defaultdict(float)
            pass_s_by_team: dict[int, float] = defaultdict(float)
            shot_v_by_team: dict[int, int] = defaultdict(int)
            pass_v_by_team: dict[int, int] = defaultdict(int)
            for v in volleys:
                try:
                    t_id = int(str(v.get("robot", "")).strip())
                except (TypeError, ValueError):
                    continue
                dur = float(v.get("duration_s") or max(0.0, float(v.get("t_end", 0)) - float(v.get("t_start", 0))))
                if v.get("action") == "shooting":
                    shoot_s_by_team[t_id] += dur
                    shot_v_by_team[t_id] += 1
                elif v.get("action") == "passing":
                    pass_s_by_team[t_id] += dur
                    pass_v_by_team[t_id] += 1

            # Per-team point attribution & 60 Hz ball counts (when present in sidecar)
            pa_doc = ff.get("point_attribution") or {}
            pa_robots = pa_doc.get("robots") or {}
            bt_doc = ff.get("ball_tracking") or {}
            bt_shots = bt_doc.get("shots_by_robot") or {}
            bt_passes = bt_doc.get("passes_by_robot") or {}

            # Per-team attribution within each alliance
            for alliance in ("blue", "red"):
                roster_teams = [int(t) for t in (md.alliances.get(alliance) or []) if t is not None]
                if not roster_teams:
                    continue
                ivs = inflow_intervals[alliance]
                feed_s_by_team: dict[int, float] = {}
                auto_neutral_by_team: dict[int, bool] = {}
                for t in roster_teams:
                    tm = md.teams.get(t)
                    samples = tm.samples if tm else ()
                    fs = 0.0
                    if ivs and samples:
                        for s in samples:
                            if s.ax > az_x and any(t0 <= s.t_match <= t1 for t0, t1 in ivs):
                                fs += float(s.dt)
                    feed_s_by_team[t] = fs
                    auto_neutral_by_team[t] = any(
                        s.period == "auto" and s.ax > az_x for s in samples
                    )

                # Prefer visual passing duration when detected; else neutral-zone time
                pass_sum = sum(pass_s_by_team.get(t, 0.0) for t in roster_teams)
                elig_feed_s = sum(v for v in feed_s_by_team.values() if v >= min_feed_s)
                for t in roster_teams:
                    if t in md.excluded_teams:
                        continue    # own row only: its share above still counts for its partners
                    _a, station = md.station_of(t)
                    fs = feed_s_by_team[t]
                    ps = pass_s_by_team.get(t, 0.0)
                    if pass_sum > 0.5 and ps > 0.0:
                        attr_feed = inflows[alliance] * (ps / pass_sum)
                    elif elig_feed_s > 0 and fs >= min_feed_s:
                        attr_feed = inflows[alliance] * (fs / elig_feed_s)
                    elif ivs:
                        attr_feed = 0.0
                    else:
                        attr_feed = None
                    pa_r = pa_robots.get(str(t)) or {}
                    team_rows[t].append({
                        **ranking.match_head(md, alliance, station),
                        "inactive_feed_s": ranking.r(fs, 1),
                        "feeding_inflow_m2": ranking.r(attr_feed, 3),
                        "shooting_s": ranking.r(shoot_s_by_team.get(t, 0.0), 1),
                        "passing_s": ranking.r(ps, 1),
                        "n_shot_volleys": shot_v_by_team.get(t, 0),
                        "n_pass_volleys": pass_v_by_team.get(t, 0),
                        "shots_counted_60hz": pa_r.get("shots_counted_60hz", bt_shots.get(str(t))),
                        "passes_counted_60hz": pa_r.get("passes_counted_60hz", bt_passes.get(str(t))),
                        "estimated_fire_rate_bps": pa_r.get("estimated_fire_rate_bps"),
                        "attributed_auto_points": pa_r.get("auto_points"),
                        "attributed_teleop_points": pa_r.get("teleop_points"),
                        "attributed_total_points": pa_r.get("total_points"),
                        "auto_neutral_entered": auto_neutral_by_team[t],
                        "auto_neutral_cleared_m2": (
                            ranking.r(auto_cleared, 3) if auto_neutral_by_team[t] else None
                        ),
                        "active_own_zone_m2": ranking.r(active_own[alliance], 3),
                    })

        # Build event-wide sparse shift density maps
        shift_maps = {}
        if grid_meta is not None:
            for sh in SHIFT_NAMES:
                cnt = shift_cnts.get(sh, 0)
                if cnt <= 0 or sh not in shift_sums:
                    shift_maps[sh] = {"n_frames": 0, "cells": []}
                    continue
                mean_g = shift_sums[sh] / float(cnt)
                ys, xs = np.nonzero(mean_g >= 0.015)
                cells = [
                    [int(x), int(y), round(float(mean_g[y, x]), 3)]
                    for y, x in zip(ys.tolist(), xs.tolist())
                ]
                shift_maps[sh] = {"n_frames": cnt, "cells": cells}

        # Aggregate team summaries & assign ranks
        teams = {}
        for t, rows in sorted(team_rows.items()):
            rows.sort(key=ranking.match_sort_key)
            feed_vals = [r["feeding_inflow_m2"] for r in rows if r["feeding_inflow_m2"] is not None]
            auto_vals = [r["auto_neutral_cleared_m2"] for r in rows if r["auto_neutral_cleared_m2"] is not None]
            own_vals = [r["active_own_zone_m2"] for r in rows if r["active_own_zone_m2"] is not None]
            shoot_vals = [r["shooting_s"] for r in rows if r.get("shooting_s") is not None]
            pass_vals = [r["passing_s"] for r in rows if r.get("passing_s") is not None]
            auto_pts_vals = [r["attributed_auto_points"] for r in rows if r.get("attributed_auto_points") is not None]
            tele_pts_vals = [r["attributed_teleop_points"] for r in rows if r.get("attributed_teleop_points") is not None]
            tot_pts_vals = [r["attributed_total_points"] for r in rows if r.get("attributed_total_points") is not None]
            rate_vals = [r["estimated_fire_rate_bps"] for r in rows if r.get("estimated_fire_rate_bps") is not None]
            n_counted = len(rows)
            teams[str(t)] = {
                "team_number": int(t),
                "n_matches": len(rows),
                "n_counted": n_counted,
                "low_data": n_counted < min_matches,
                "feeding_inflow_m2_per_match": ranking.r(np.mean(feed_vals), 3) if feed_vals else None,
                "shooting_s_per_match": ranking.r(np.mean(shoot_vals), 1) if shoot_vals else None,
                "passing_s_per_match": ranking.r(np.mean(pass_vals), 1) if pass_vals else None,
                "attributed_auto_points_per_match": ranking.r(np.mean(auto_pts_vals), 1) if auto_pts_vals else None,
                "attributed_teleop_points_per_match": ranking.r(np.mean(tele_pts_vals), 1) if tele_pts_vals else None,
                "attributed_total_points_per_match": ranking.r(np.mean(tot_pts_vals), 1) if tot_pts_vals else None,
                "estimated_fire_rate_bps": ranking.r(np.mean(rate_vals), 2) if rate_vals else None,
                "auto_neutral_clear_m2": ranking.r(np.mean(auto_vals), 3) if auto_vals else None,
                "active_own_zone_m2": ranking.r(np.mean(own_vals), 3) if own_vals else None,
                "matches": rows,
            }

        order = ranking.assign_ranks(
            teams,
            lambda rec: (
                (rec["feeding_inflow_m2_per_match"], rec["auto_neutral_clear_m2"] or 0.0)
                if rec["feeding_inflow_m2_per_match"] is not None else None
            ),
        )
        match_summaries.sort(key=ranking.match_sort_key)
        return {
            "grid": grid_meta,
            "shift_maps": shift_maps,
            "match_summaries": match_summaries,
            "floor_fuel_missing": sorted(missing),
            "order": order,
            "teams": teams,
        }
