"""Shooting, passing, fire-rate & spatial range scouting metric (2026 REBUILT).

Consumes ``MatchData.fuel_attribution`` (loaded from either
``data/fuel_attribution/{event}/matches/{match}.json`` or ``floor_fuel.json.gz``).

Outputs:
  * ``teams`` & ``order``: per-team rankings (standard ``ranking.assign_ranks``
    contract) by attributed points/match, with auto/teleop split, consistency
    stats, peak fire rate (balls/s in a 1 s window, ``web.scouting.fire_rate``) and the
    average scored rate, shooting & passing duration/volleys/ball counts,
    shooting range from the HUB, alliance score share, attribution confidence
    breakdown, spatial shooting/passing heatmaps (alliance perspective), phase
    scoring breakdown, distance-from-HUB histogram, and match-by-match history.
  * ``grid``, ``hub_pos_alliance``, ``zones``, ``dist_bins_m``, ``shifts``:
    spatial & chart metadata for ``web/static/scouting.html``.
  * ``event_summary``: event-wide shooting/passing hotspot heatmaps, average
    phase scoring, median shooting range, and scatter-plot records.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

import numpy as np

from web.scouting import field_rules, ranking
from web.scouting import fire_rate as peak_rate
from web.scouting.geometry import field_dims
from web.scouting.registry import Metric, register

SHIFT_KEYS = ("auto", "transition", "shift1", "shift2", "shift3", "shift4", "endgame")
DIST_EDGES = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 99.0)
DIST_LABELS = ("0–1m", "1–2m", "2–3m", "3–4m", "4–5m", "5–6m", "6–7m", "7m+")
HUB_X_M = 4.62


def _method_bucket(method: str) -> str:
    m = str(method or "").lower()
    if m in ("solo", "soft_solo"):
        return "solo"
    if m in ("fire_rate_direct", "soft_fire_rate_direct", "fire_rate_solo_cal",
             "soft_fire_rate_solo_cal", "balls_only"):
        return "fire_rate"
    if m in ("match13_xp", "soft_match13_xp", "airborne_match13_xp", "residual_match13_xp"):
        return "match13_xp"
    return "other"


def _team_int(v) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _dist_bin(d_m: float) -> int:
    for i in range(len(DIST_EDGES) - 1):
        if d_m < DIST_EDGES[i + 1]:
            return i
    return len(DIST_EDGES) - 2


def _role_profile(total_pts: Optional[float], shoot_s: float, pass_s: float) -> str:
    pts = float(total_pts or 0.0)
    tot_s = shoot_s + pass_s
    if tot_s < 1.5 and pts < 8.0:
        return "support"
    pass_share = pass_s / max(0.1, tot_s)
    if pass_share >= 0.55 and pts < 35.0:
        return "feeder"
    if pass_share >= 0.25 and shoot_s >= 2.5:
        return "hybrid"
    return "scorer"


def _cells_to_list(cell_map: dict[tuple[int, int], float]) -> list[list]:
    return sorted(
        [int(ix), int(iy), round(float(v), 2)]
        for (ix, iy), v in cell_map.items()
        if v > 0
    )


@register
class ShootingPassingMetric(Metric):
    key = "shooting_passing"
    title = "Shooting & passing"
    version = 3             # 3: peak fire rate counts a re-acquired ball once
    years = (2026,)
    description = (
        "Attributed scoring, high-Hz fire rates, shooting & passing spatial "
        "heatmaps, HUB shooting range distributions, and game-phase breakdowns."
    )
    default_params = {"min_matches": 2, "cell_m": 0.5, "peak_min_hits": peak_rate.PEAK_MIN_HITS}
    param_bounds = {"min_matches": (1, 20), "cell_m": (0.1, 2.0), "peak_min_hits": (1, peak_rate.PEAK_KEEP)}
    honors_exclude_dead = True

    def compute(self, matches: list, params: dict) -> dict:
        min_matches = int(params.get("min_matches", self.default_params["min_matches"]))
        cell = float(params.get("cell_m") or self.default_params["cell_m"])
        peak_hits = int(params.get("peak_min_hits") or self.default_params["peak_min_hits"])
        peak_win_s = peak_rate.PEAK_WINDOW_S
        team_peak_windows: dict[int, list[int]] = defaultdict(list)     # every match's best 1 s windows
        year = matches[0].year if matches else 2026
        L, W = field_dims(year)
        nx, ny = max(1, math.ceil(L / cell)), max(1, math.ceil(W / cell))
        rules = field_rules.auto_rules(year)
        own_max = rules.alliance_zone_x if rules and rules.alliance_zone_x else L / 3.0
        hub_ax, hub_ay = HUB_X_M, W * 0.5

        team_rows: dict[int, list[dict]] = defaultdict(list)
        shoot_cells: dict[int, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
        pass_cells: dict[int, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
        shoot_pts_all: dict[int, list[tuple[float, float]]] = defaultdict(list)
        pass_pts_all: dict[int, list[tuple[float, float]]] = defaultdict(list)
        shoot_dists_all: dict[int, list[float]] = defaultdict(list)
        pass_dists_all: dict[int, list[float]] = defaultdict(list)
        shoot_volleys_xy: dict[int, list[list]] = defaultdict(list)
        pass_volleys_xy: dict[int, list[list]] = defaultdict(list)
        team_shift_pts: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        team_method_pts: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        team_dist_hist: dict[int, list[int]] = defaultdict(lambda: [0] * len(DIST_LABELS))

        ev_shoot_cells: dict[tuple[int, int], float] = defaultdict(float)
        ev_pass_cells: dict[tuple[int, int], float] = defaultdict(float)
        ev_dist_hist: list[int] = [0] * len(DIST_LABELS)
        ev_all_dists: list[float] = []
        ev_shift_sums: dict[str, float] = defaultdict(float)
        ev_team_match_count = 0

        missing: list[str] = []
        n_with_data = 0

        def to_cell(ax: float, ay: float) -> tuple[int, int]:
            ix = min(max(int(math.floor(ax / cell)), 0), nx - 1)
            iy = min(max(int(math.floor(ay / cell)), 0), ny - 1)
            return ix, iy

        for md in matches:
            fa = getattr(md, "fuel_attribution", None)
            if fa is None:
                ff = getattr(md, "floor_fuel", None)
                if isinstance(ff, dict) and (ff.get("point_attribution") or ff.get("volleys")):
                    fa = ff
            if not fa:
                missing.append(md.match_key)
                continue

            pa = fa.get("point_attribution") or {}
            pa_robots = pa.get("robots") or {}
            volleys = fa.get("volleys") or []
            bt = fa.get("ball_tracking") or {}
            bt_shots = bt.get("shots_by_robot") or {}
            bt_passes = bt.get("passes_by_robot") or {}
            peak_by_robot = bt.get("peak_windows_by_robot") or {}
            peak_win_s = float(bt.get("peak_window_s") or peak_win_s)
            tba_hub = fa.get("tba_hub_scores") or {}

            if not pa_robots and not volleys:
                missing.append(md.match_key)
                continue
            n_with_data += 1

            # Group volleys per team for this match
            sh_vol_by_t: dict[int, list[dict]] = defaultdict(list)
            pa_vol_by_t: dict[int, list[dict]] = defaultdict(list)
            for v in volleys:
                tid = _team_int(v.get("robot"))
                if tid is None:
                    continue
                act = v.get("action")
                if act == "shooting":
                    sh_vol_by_t[tid].append(v)
                elif act == "passing":
                    pa_vol_by_t[tid].append(v)

            # Per-match shift & method attribution from pa.events
            match_shift_by_t: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            match_method_by_t: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for ae in pa.get("events") or ():
                if ae.get("method") == "non_fuel_ignored":
                    continue
                sh = str(ae.get("shift") or ae.get("period") or "unknown").lower()
                mb = _method_bucket(ae.get("method") or "")
                for rk, val in (ae.get("splits") or {}).items():
                    tid = _team_int(rk)
                    if tid is None:
                        continue
                    fv = float(val or 0.0)
                    if fv <= 0:
                        continue
                    if sh in SHIFT_KEYS:
                        match_shift_by_t[tid][sh] += fv
                    match_method_by_t[tid][mb] += fv

            # Determine alliance totals for score share
            al_totals: dict[str, float] = {}
            for al in ("blue", "red"):
                tb = tba_hub.get(al) or {}
                if tb.get("totalPoints") is not None:
                    al_totals[al] = float(tb["totalPoints"])
                elif (pa.get("alliance_totals") or {}).get(al) is not None:
                    v = pa["alliance_totals"][al]
                    # older live-pipeline sidecars store {auto_points, teleop_points, total_points}
                    al_totals[al] = float(v.get("total_points") or 0.0) if isinstance(v, dict) else float(v)
                else:
                    al_totals[al] = sum(
                        float(r.get("total_points") or 0.0)
                        for r in pa_robots.values()
                        if r.get("alliance") == al
                    )

            # Lineup teams (fallback to pa_robots / volleys keys if lineup missing)
            roster_by_al: dict[str, list[int]] = {"blue": [], "red": []}
            for al in ("blue", "red"):
                ts = [int(t) for t in (md.alliances.get(al) or []) if t is not None]
                if not ts and isinstance(fa.get("alliances"), dict):
                    ts = [t for t in (_team_int(x) for x in (fa["alliances"].get(al) or ())) if t is not None]
                roster_by_al[al] = ts
            seen_lineup = set(roster_by_al["blue"]) | set(roster_by_al["red"])
            for rk, rec in pa_robots.items():
                tid = _team_int(rk)
                if tid is not None and tid not in seen_lineup:
                    al = str(rec.get("alliance") or "blue")
                    if al in roster_by_al:
                        roster_by_al[al].append(tid)
                        seen_lineup.add(tid)

            for al in ("blue", "red"):
                al_tot = al_totals.get(al, 0.0)
                for tid in roster_by_al[al]:
                    # exclude_dead: an excluded (dead) team's OWN numbers for this match go
                    # to key None (dropped below); the ev_* event sums still count it.
                    tk = None if tid in md.excluded_teams else tid
                    _, station = md.station_of(tid)
                    rec = pa_robots.get(str(tid)) or {}
                    svs = sh_vol_by_t.get(tid, [])
                    pvs = pa_vol_by_t.get(tid, [])

                    auto_pts = float(rec["auto_points"]) if rec.get("auto_points") is not None else 0.0
                    tele_pts = float(rec["teleop_points"]) if rec.get("teleop_points") is not None else 0.0
                    tot_pts = (
                        float(rec["total_points"])
                        if rec.get("total_points") is not None
                        else (auto_pts + tele_pts)
                    )
                    shoot_s = (
                        float(rec["shooting_s"])
                        if rec.get("shooting_s") is not None
                        else sum(float(v.get("duration_s") or 0.0) for v in svs)
                    )
                    pass_s = (
                        float(rec["passing_s"])
                        if rec.get("passing_s") is not None
                        else sum(float(v.get("duration_s") or 0.0) for v in pvs)
                    )
                    shots_hz = rec.get("shots_counted_60hz", bt_shots.get(str(tid), 0))
                    clean_shots_hz = rec.get("clean_shots_60hz", 0)
                    passes_hz = rec.get("passes_counted_60hz", bt_passes.get(str(tid), 0))
                    fire_rate = rec.get("estimated_fire_rate_bps")
                    solo_rate = rec.get("solo_fire_rate_bps")
                    peak_wins = [int(c) for c in (peak_by_robot.get(str(tid)) or ())]
                    team_peak_windows[tk].extend(peak_wins)

                    # Shooting spatial points & distances (alliance perspective)
                    m_sh_pts: list[tuple[float, float]] = []
                    m_sh_dists: list[float] = []
                    raw_sh_pos = rec.get("shooting_positions") or []
                    if raw_sh_pos:
                        for sp in raw_sh_pos:
                            if sp.get("ax") is None or sp.get("ay") is None:
                                continue
                            ax, ay = float(sp["ax"]), float(sp["ay"])
                            d_m = (
                                float(sp["dist_to_hub_m"])
                                if sp.get("dist_to_hub_m") is not None
                                else math.hypot(ax - hub_ax, ay - hub_ay)
                            )
                            m_sh_pts.append((ax, ay))
                            m_sh_dists.append(d_m)
                            c = to_cell(ax, ay)
                            shoot_cells[tk][c] += 1.0
                            ev_shoot_cells[c] += 1.0
                            b_idx = _dist_bin(d_m)
                            team_dist_hist[tk][b_idx] += 1
                            ev_dist_hist[b_idx] += 1
                    else:
                        for v in svs:
                            pts = v.get("positions") or []
                            if pts:
                                for p in pts:
                                    if len(p) >= 5:
                                        ax, ay = float(p[3]), float(p[4])
                                        d_m = math.hypot(ax - hub_ax, ay - hub_ay)
                                        m_sh_pts.append((ax, ay))
                                        m_sh_dists.append(d_m)
                                        c = to_cell(ax, ay)
                                        shoot_cells[tk][c] += 1.0
                                        ev_shoot_cells[c] += 1.0
                                        b_idx = _dist_bin(d_m)
                                        team_dist_hist[tk][b_idx] += 1
                                        ev_dist_hist[b_idx] += 1
                            elif v.get("mean_pos_alliance"):
                                ax, ay = float(v["mean_pos_alliance"][0]), float(v["mean_pos_alliance"][1])
                                d_m = float(v.get("mean_dist_to_target_m") or math.hypot(ax - hub_ax, ay - hub_ay))
                                m_sh_pts.append((ax, ay))
                                m_sh_dists.append(d_m)
                                c = to_cell(ax, ay)
                                shoot_cells[tk][c] += 1.0
                                ev_shoot_cells[c] += 1.0
                                b_idx = _dist_bin(d_m)
                                team_dist_hist[tk][b_idx] += 1
                                ev_dist_hist[b_idx] += 1

                    # Record shooting volley centroids for optional dot overlay
                    for v in svs:
                        mpa = v.get("mean_pos_alliance")
                        if mpa and len(mpa) >= 2:
                            shoot_volleys_xy[tk].append([
                                round(float(mpa[0]), 2),
                                round(float(mpa[1]), 2),
                                round(float(v.get("duration_s") or 0.5), 1),
                                round(float(v.get("attributed_points") or 0.0), 1),
                            ])

                    # Passing spatial points & distances
                    m_pa_pts: list[tuple[float, float]] = []
                    m_pa_dists: list[float] = []
                    for v in pvs:
                        pts = v.get("positions") or []
                        if pts:
                            for p in pts:
                                if len(p) >= 5:
                                    ax, ay = float(p[3]), float(p[4])
                                    m_pa_pts.append((ax, ay))
                                    c = to_cell(ax, ay)
                                    pass_cells[tk][c] += 1.0
                                    ev_pass_cells[c] += 1.0
                        elif v.get("mean_pos_alliance"):
                            ax, ay = float(v["mean_pos_alliance"][0]), float(v["mean_pos_alliance"][1])
                            m_pa_pts.append((ax, ay))
                            c = to_cell(ax, ay)
                            pass_cells[tk][c] += 1.0
                            ev_pass_cells[c] += 1.0
                        if v.get("mean_dist_to_target_m") is not None:
                            m_pa_dists.append(float(v["mean_dist_to_target_m"]))
                        mpa = v.get("mean_pos_alliance")
                        if mpa and len(mpa) >= 2:
                            pass_volleys_xy[tk].append([
                                round(float(mpa[0]), 2),
                                round(float(mpa[1]), 2),
                                round(float(v.get("duration_s") or 0.5), 1),
                            ])

                    shoot_pts_all[tk].extend(m_sh_pts)
                    pass_pts_all[tk].extend(m_pa_pts)
                    shoot_dists_all[tk].extend(m_sh_dists)
                    pass_dists_all[tk].extend(m_pa_dists)
                    ev_all_dists.extend(m_sh_dists)

                    # Shift points & method totals (rescale event splits gently if TBA reconciled total differs slightly)
                    ev_sh = match_shift_by_t.get(tid, {})
                    ev_sh_sum = sum(ev_sh.values())
                    if ev_sh_sum > 0.01:
                        scale_sh = tot_pts / ev_sh_sum if tot_pts > 0 else 1.0
                        for sk in SHIFT_KEYS:
                            v_s = ev_sh.get(sk, 0.0) * scale_sh
                            team_shift_pts[tk][sk] += v_s
                            ev_shift_sums[sk] += v_s
                    elif tot_pts > 0:
                        team_shift_pts[tk]["auto"] += auto_pts
                        ev_shift_sums["auto"] += auto_pts

                    for mb, mv in match_method_by_t.get(tid, {}).items():
                        team_method_pts[tk][mb] += mv

                    ev_team_match_count += 1
                    sh_pos_mean = (
                        [round(float(np.mean([p[0] for p in m_sh_pts])), 2),
                         round(float(np.mean([p[1] for p in m_sh_pts])), 2)]
                        if m_sh_pts else rec.get("mean_shooting_pos_alliance")
                    )
                    pa_pos_mean = (
                        [round(float(np.mean([p[0] for p in m_pa_pts])), 2),
                         round(float(np.mean([p[1] for p in m_pa_pts])), 2)]
                        if m_pa_pts else None
                    )
                    sh_dist_mean = (
                        float(np.mean(m_sh_dists))
                        if m_sh_dists
                        else (rec.get("shooting_dist_to_hub_m") or {}).get("mean")
                    )
                    al_share = (tot_pts / al_tot) if al_tot > 0 else None

                    team_rows[tk].append({
                        **ranking.match_head(md, al, station),
                        "auto_points": ranking.r(auto_pts, 1),
                        "teleop_points": ranking.r(tele_pts, 1),
                        "total_points": ranking.r(tot_pts, 1),
                        "alliance_hub_total": ranking.r(al_tot, 1),
                        "alliance_share": ranking.r(al_share, 3),
                        "shooting_s": ranking.r(shoot_s, 1),
                        "passing_s": ranking.r(pass_s, 1),
                        "n_shot_volleys": len(svs),
                        "n_pass_volleys": len(pvs),
                        "shots_counted": int(shots_hz or 0),
                        "clean_shots_counted": int(clean_shots_hz or 0),
                        "passes_counted": int(passes_hz or 0),
                        "fire_rate_bps": ranking.r(fire_rate, 2),
                        "solo_fire_rate_bps": ranking.r(solo_rate, 2),
                        "peak_fire_rate_bps": ranking.r(peak_wins[0] / peak_win_s, 1) if peak_wins else None,
                        "shoot_dist_mean_m": ranking.r(sh_dist_mean, 2),
                        "shoot_pos": sh_pos_mean,
                        "pass_pos": pa_pos_mean,
                        "reconciled_with_tba": bool(pa.get("reconciled_with_tba")),
                    })

        team_rows.pop(None, None)      # the excluded team-matches' rows

        # Aggregate per-team profiles & assign ranks
        teams: dict[str, dict] = {}
        for tid, rows in sorted(team_rows.items()):
            rows.sort(key=ranking.match_sort_key)
            n = len(rows)
            tot_vals = [float(r["total_points"]) for r in rows if r["total_points"] is not None]
            auto_vals = [float(r["auto_points"]) for r in rows if r["auto_points"] is not None]
            tele_vals = [float(r["teleop_points"]) for r in rows if r["teleop_points"] is not None]
            sh_s_vals = [float(r["shooting_s"]) for r in rows if r["shooting_s"] is not None]
            pa_s_vals = [float(r["passing_s"]) for r in rows if r["passing_s"] is not None]
            sh_v_vals = [int(r["n_shot_volleys"]) for r in rows]
            pa_v_vals = [int(r["n_pass_volleys"]) for r in rows]
            sh_b_vals = [int(r["shots_counted"]) for r in rows]
            pa_b_vals = [int(r["passes_counted"]) for r in rows]
            rate_vals = [float(r["fire_rate_bps"]) for r in rows if r["fire_rate_bps"] is not None and r["fire_rate_bps"] > 0]
            solo_vals = [float(r["solo_fire_rate_bps"]) for r in rows if r["solo_fire_rate_bps"] is not None and r["solo_fire_rate_bps"] > 0]
            share_vals = [float(r["alliance_share"]) for r in rows if r["alliance_share"] is not None]

            tot_pm = float(np.mean(tot_vals)) if tot_vals else 0.0
            auto_pm = float(np.mean(auto_vals)) if auto_vals else 0.0
            tele_pm = float(np.mean(tele_vals)) if tele_vals else 0.0
            sh_s_pm = float(np.mean(sh_s_vals)) if sh_s_vals else 0.0
            pa_s_pm = float(np.mean(pa_s_vals)) if pa_s_vals else 0.0
            tot_pts_sum = float(sum(tot_vals))
            tot_sh_s = float(sum(sh_s_vals))
            tot_pa_s = float(sum(pa_s_vals))
            tot_sh_v = sum(sh_v_vals)
            tot_pa_v = sum(pa_v_vals)

            sdists = shoot_dists_all.get(tid, [])
            pdists = pass_dists_all.get(tid, [])
            spts = shoot_pts_all.get(tid, [])
            ppts = pass_pts_all.get(tid, [])

            # Attribution method confidence shares
            mb_raw = team_method_pts.get(tid, {})
            mb_sum = sum(mb_raw.values())
            method_shares = (
                {k: round(float(mb_raw.get(k, 0.0)) / mb_sum, 3)
                 for k in ("solo", "fire_rate", "match13_xp", "other")}
                if mb_sum > 0 else {"solo": 0.0, "fire_rate": 0.0, "match13_xp": 0.0, "other": 0.0}
            )

            shift_pm = {
                sk: ranking.r(team_shift_pts[tid].get(sk, 0.0) / float(n), 2)
                for sk in SHIFT_KEYS
            }

            role = _role_profile(tot_pm, sh_s_pm, pa_s_pm)
            pk_wins = sorted(team_peak_windows.get(tid, ()), reverse=True)
            pk = peak_rate.sustained_peak(pk_wins, peak_hits)

            teams[str(tid)] = {
                "team_number": int(tid),
                "n_matches": n,
                "n_counted": n,
                "low_data": n < min_matches,
                "role_profile": role,
                "total_points_per_match": ranking.r(tot_pm, 1),
                "auto_points_per_match": ranking.r(auto_pm, 1),
                "teleop_points_per_match": ranking.r(tele_pm, 1),
                "total_points_sum": ranking.r(tot_pts_sum, 1),
                "points_std": ranking.r(float(np.std(tot_vals)), 1) if len(tot_vals) > 1 else 0.0,
                "points_min": ranking.r(float(min(tot_vals)), 1) if tot_vals else None,
                "points_max": ranking.r(float(max(tot_vals)), 1) if tot_vals else None,
                "points_median": ranking.r(float(np.median(tot_vals)), 1) if tot_vals else None,
                "auto_share": ranking.r(auto_pm / tot_pm, 3) if tot_pm > 0 else 0.0,
                "alliance_score_share": ranking.r(float(np.mean(share_vals)), 3) if share_vals else None,
                "fire_rate_bps": ranking.r(float(np.median(rate_vals)), 2) if rate_vals else None,
                "solo_fire_rate_bps": ranking.r(float(np.median(solo_vals)), 2) if solo_vals else None,
                # most balls launched in a 1 s window, reached >= peak_min_hits times in the event
                "peak_fire_rate_bps": ranking.r(pk / peak_win_s, 1) if pk is not None else None,
                "peak_fire_rate_best_bps": ranking.r(pk_wins[0] / peak_win_s, 1) if pk_wins else None,
                "peak_fire_rate_windows": pk_wins[:10],
                "shooting_s_per_match": ranking.r(sh_s_pm, 1),
                "passing_s_per_match": ranking.r(pa_s_pm, 1),
                "shot_volleys_per_match": ranking.r(tot_sh_v / float(n), 1),
                "pass_volleys_per_match": ranking.r(tot_pa_v / float(n), 1),
                "mean_shot_volley_s": ranking.r(tot_sh_s / float(tot_sh_v), 2) if tot_sh_v > 0 else None,
                "mean_pass_volley_s": ranking.r(tot_pa_s / float(tot_pa_v), 2) if tot_pa_v > 0 else None,
                "shots_counted_per_match": ranking.r(float(np.mean(sh_b_vals)), 1),
                "passes_counted_per_match": ranking.r(float(np.mean(pa_b_vals)), 1),
                "estimated_balls_fed_per_match": ranking.r(
                    pa_s_pm * (float(np.median(rate_vals)) if rate_vals else 4.5), 1
                ),
                "points_per_shooting_s": ranking.r(tot_pts_sum / tot_sh_s, 2) if tot_sh_s >= 1.0 else None,
                "shoot_dist_mean_m": ranking.r(float(np.mean(sdists)), 2) if sdists else None,
                "shoot_dist_min_m": ranking.r(float(min(sdists)), 2) if sdists else None,
                "shoot_dist_max_m": ranking.r(float(max(sdists)), 2) if sdists else None,
                "shoot_dist_std_m": ranking.r(float(np.std(sdists)), 2) if len(sdists) > 1 else None,
                "pass_dist_mean_m": ranking.r(float(np.mean(pdists)), 2) if pdists else None,
                "mean_shoot_pos": (
                    [round(float(np.mean([p[0] for p in spts])), 2),
                     round(float(np.mean([p[1] for p in spts])), 2)]
                    if spts else None
                ),
                "mean_pass_pos": (
                    [round(float(np.mean([p[0] for p in ppts])), 2),
                     round(float(np.mean([p[1] for p in ppts])), 2)]
                    if ppts else None
                ),
                "method_breakdown": method_shares,
                "shift_points": shift_pm,
                "shoot_dist_hist": list(team_dist_hist[tid]),
                "shoot_cells": _cells_to_list(shoot_cells[tid]),
                "pass_cells": _cells_to_list(pass_cells[tid]),
                "shoot_volleys": shoot_volleys_xy[tid][-120:],
                "pass_volleys": pass_volleys_xy[tid][-120:],
                "matches": rows,
            }

        order = ranking.assign_ranks(
            teams,
            lambda rec: (
                rec["total_points_per_match"],
                rec["teleop_points_per_match"] or 0.0,
                rec["fire_rate_bps"] or 0.0,
            ) if rec["total_points_per_match"] is not None else None,
        )

        # Event-wide averages & scatter points
        all_t_recs = [teams[k] for k in order]
        ev_pts_mean = ranking.r(
            float(np.mean([t["total_points_per_match"] for t in all_t_recs])) if all_t_recs else None, 1
        )
        ev_rate_vals = [t["fire_rate_bps"] for t in all_t_recs if t["fire_rate_bps"] is not None]
        ev_peak_vals = [t["peak_fire_rate_bps"] for t in all_t_recs if t["peak_fire_rate_bps"] is not None]
        ev_shift_avg = {
            sk: ranking.r(ev_shift_sums.get(sk, 0.0) / float(max(1, ev_team_match_count)), 2)
            for sk in SHIFT_KEYS
        }
        scatter = [
            {
                "team": t["team_number"],
                "rank": t["rank"],
                "role": t["role_profile"],
                "n_matches": t["n_matches"],
                "low_data": t["low_data"],
                "total_pts": t["total_points_per_match"],
                "auto_pts": t["auto_points_per_match"],
                "teleop_pts": t["teleop_points_per_match"],
                "fire_rate": t["fire_rate_bps"],
                "peak_rate": t["peak_fire_rate_bps"],
                "shooting_s": t["shooting_s_per_match"],
                "passing_s": t["passing_s_per_match"],
                "shoot_dist": t["shoot_dist_mean_m"],
                "pts_per_s": t["points_per_shooting_s"],
            }
            for t in all_t_recs
        ]

        return {
            "legend": (
                "Ranked by attributed HUB points per match (actual match score "
                "reconciled with official TBA hubScore when available, split across "
                "simultaneous shooters via high-Hz ball fire rates, solo calibration, "
                "or Match13 teleop xP). Spatial maps are in alliance perspective "
                "(own wall at x = 0, HUB at x = 4.62 m)."
            ),
            "grid": {"cell_m": cell, "nx": nx, "ny": ny, "field_m": [L, W]},
            "hub_pos_alliance": [round(hub_ax, 2), round(hub_ay, 2)],
            "zones": {"own_max_x": round(own_max, 3), "opp_min_x": round(L - own_max, 3)},
            "shifts": list(SHIFT_KEYS),
            "dist_bins_m": list(DIST_LABELS),
            "n_matches_with_data": n_with_data,
            "missing_matches": sorted(missing),
            "event_summary": {
                "mean_total_points": ev_pts_mean,
                "median_fire_rate_bps": ranking.r(float(np.median(ev_rate_vals)), 2) if ev_rate_vals else None,
                "median_peak_fire_rate_bps": ranking.r(float(np.median(ev_peak_vals)), 1) if ev_peak_vals else None,
                "peak_window_s": peak_win_s,
                "peak_min_hits": peak_hits,
                "median_shoot_dist_m": ranking.r(float(np.median(ev_all_dists)), 2) if ev_all_dists else None,
                "shift_points_avg": ev_shift_avg,
                "dist_hist": list(ev_dist_hist),
                "shoot_cells": _cells_to_list(ev_shoot_cells),
                "pass_cells": _cells_to_list(ev_pass_cells),
                "scatter": scatter,
            },
            "order": order,
            "teams": teams,
        }
