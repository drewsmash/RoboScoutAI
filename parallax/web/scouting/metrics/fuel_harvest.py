"""Fuel harvesting (2026 REBUILT): how much floor fuel each team intakes, from
where (own / neutral / opponent alliance zone = steals) and how well it goes
for the densest piles on the field.

Attribution lives in ``web/scouting/fuel_harvest_core.py`` (shared with the
playback endpoint); this module aggregates it per team and per event.

Per team per match (``teams[t].matches[]``): intake / auto / teleop / own /
neutral / steal balls, density targeting (intake-weighted percentile of the
local fuel density the robot picked from, vs every fuel-holding cell on the
field at that moment), dense share, path length, balls per 10 m driven, balls
per tracked minute and pickup steps. Team: per-match means (``*_per_match``),
pooled rates (``density_targeting``, ``dense_share``, ``steal_share``,
``balls_per_10m``, ``balls_per_min``) and an alliance-perspective
``pickup_map``. Ranked by intake balls per match, tiebreak density targeting.

Matches without a floor-fuel doc are listed in ``floor_fuel_missing``.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from web.scouting import fuel_harvest_core as core
from web.scouting import ranking
from web.scouting.ranking import r
from web.scouting.registry import Metric, register

_SUM_KEYS = ("intake_balls", "auto_balls", "teleop_balls", "own_balls", "neutral_balls",
             "steal_balls", "n_pickups", "path_m")
_MAP_MIN = 0.05       # balls; event-map cells below this are dropped
_TEAM_MAP_MIN = 0.25  # balls; team pickup_map cells below this are dropped (size)


def _sparse(grid: np.ndarray, scale: float, nd: int = 2, min_balls: float = _MAP_MIN) -> list:
    """(ny, nx) m² grid -> sparse [[ix, iy, balls]] for cells >= ``min_balls``."""
    g = grid / scale
    ys, xs = np.nonzero(g >= min_balls)
    return [[int(x), int(y), round(float(g[y, x]), nd)] for y, x in zip(ys.tolist(), xs.tolist())]


def _tba_fuel_scored(md) -> dict:
    """{alliance: fuel counted by the hub (TBA hubScore totalCount)} when the
    match's fuel_attribution doc carries ``tba_hub_scores``, else {}."""
    fa = getattr(md, "fuel_attribution", None) or {}
    out = {}
    for a in ("red", "blue"):
        try:
            v = (fa.get("tba_hub_scores") or {}).get(a, {}).get("totalCount")
            if v is not None:
                out[a] = int(v)
        except (AttributeError, TypeError, ValueError):
            pass
    return out


@register
class FuelHarvest(Metric):
    key = "fuel_harvest"
    title = "Fuel harvesting"
    version = 1
    years = (2026,)
    description = ("Floor fuel each team intakes per match (from the floor-fuel density "
                   "grid + robot paths), where from (own / neutral / opponent zone = "
                   "steals), and how well it targets the densest piles.")
    default_params = {**core.DEFAULTS, "min_matches": 1}
    param_bounds = {**core.BOUNDS, "min_matches": (1, 20)}
    honors_exclude_dead = True

    def compute(self, matches: list, params: dict) -> dict:
        p = {**self.default_params, **params}
        hp = core.harvest_params(p)
        ball = hp["ball_area_m2"]
        min_matches = int(p["min_matches"])
        year = matches[0].year if matches else 2026

        grid = None
        ev_pick = ev_land = ev_steal = None
        team_rows: dict = defaultdict(list)
        team_map: dict = {}
        summaries, missing, calib = [], [], []
        for md in matches:
            h = core.harvest_match(md, hp)
            if h is None:
                missing.append(md.match_key)
                for team in ranking.lineup_teams(md):
                    if team in md.excluded_teams:
                        continue
                    alliance, station = md.station_of(team)
                    team_rows[team].append({**ranking.match_head(md, alliance, station),
                                            "counted": False, "floor_fuel": False})
                continue
            if grid is None:
                grid = {"nx": h.nx, "ny": h.ny, "cell_m": h.cell_m,
                        "field_m": [round(h.field_m[0], 3), round(h.field_m[1], 3)],
                        "alliance_zone_x": round(h.alliance_zone_x, 4)}
                ev_pick = np.zeros((h.ny, h.nx))
                ev_land = np.zeros((h.ny, h.nx))
                ev_steal = np.zeros((h.ny, h.nx))
            same_grid = (h.ny, h.nx) == ev_pick.shape
            if same_grid:
                ev_pick += h.pickup_map
                ev_land += h.landing_map
                ev_steal += h.steal_map

            rows = core.team_match_rows(md, h)
            idx = {rb.team: i for i, rb in enumerate(h.robots) if rb.team is not None}
            # Own rows only: an excluded (dead) team's robot still took part in the
            # harvest, the event maps and the alliance totals below.
            for team in ranking.lineup_teams(md):
                if team in md.excluded_teams:
                    continue
                la, station = md.station_of(team)
                tm = md.teams.get(team)
                alliance = (tm.alliance if tm else None) or la
                row = {**ranking.match_head(md, alliance, station or (tm.station if tm else None)),
                       "floor_fuel": True}
                s = rows.get(team)
                row["counted"] = s is not None
                if s is not None:
                    row.update({
                        "intake_balls": r(s["intake_balls"], 1), "auto_balls": r(s["auto_balls"], 1),
                        "teleop_balls": r(s["teleop_balls"], 1), "own_balls": r(s["own_balls"], 1),
                        "neutral_balls": r(s["neutral_balls"], 1), "steal_balls": r(s["steal_balls"], 1),
                        "density_targeting": r(s["density_targeting"], 3),
                        "dense_share": r(s["dense_share"], 3), "path_m": r(s["path_m"], 1),
                        "balls_per_10m": r(s["balls_per_10m"], 2),
                        "balls_per_min": r(s["balls_per_min"], 2), "n_pickups": s["n_pickups"],
                        "tracked_s": r(s["tracked_s"], 1)})
                    row["_pool"] = s
                    if same_grid and alliance in ("red", "blue"):
                        m = team_map.setdefault(team, np.zeros((h.ny, h.nx)))
                        rm = h.robot_maps[idx[team]]
                        ys, xs = np.nonzero(rm > 0)
                        for y, x in zip(ys.tolist(), xs.tolist()):
                            ax, ay = core.alliance_cell(x, y, alliance, h, year)
                            m[ay, ax] += rm[y, x]
                team_rows[team].append(row)

            per_al = {"red": [0.0, 0.0, 0.0], "blue": [0.0, 0.0, 0.0]}   # intake, steal, unlabelled
            for i, rb in enumerate(h.robots):
                if rb.alliance not in per_al:
                    continue
                s = core.robot_summary(h, i)
                per_al[rb.alliance][0] += s["intake_balls"]
                per_al[rb.alliance][1] += s["steal_balls"]
                if rb.team is None:
                    per_al[rb.alliance][2] += s["intake_balls"]
            scored = _tba_fuel_scored(md)
            ratio = {a: (r(per_al[a][0] / scored[a], 3) if scored.get(a) else None)
                     for a in ("red", "blue")}
            calib.extend(v for v in ratio.values() if v is not None)
            summaries.append({
                "match_key": md.match_key, "comp_level": md.comp_level,
                "set_number": md.set_number, "match_number": md.match_number,
                "intake_balls": {a: r(v[0], 1) for a, v in per_al.items()},
                "steal_balls": {a: r(v[1], 1) for a, v in per_al.items()},
                "unlabelled_intake_balls": {a: r(v[2], 1) for a, v in per_al.items()},
                "tba_fuel_scored": {a: scored.get(a) for a in ("red", "blue")},
                "intake_vs_scored": ratio,
                "attributed_frac": r(h.attributed_drop_m2 / h.drop_total_m2, 3)
                if h.drop_total_m2 > 0 else None,
                "drop_balls": r(h.drop_total_m2 / ball, 1),
                "unattributed_balls": r(h.unattributed_m2 / ball, 1),
                "zone_mass_start": {k: r(v, 3) for k, v in h.zone_mass_start.items()},
                "zone_mass_end": {k: r(v, 3) for k, v in h.zone_mass_end.items()},
                "n_frames": int(len(h.t)),
            })

        teams = {}
        for team, rows in team_rows.items():
            rows.sort(key=ranking.match_sort_key)
            counted = [x for x in rows if x.get("counted")]
            n = len(counted)
            pools = [x.pop("_pool") for x in counted]
            rec = {"team_number": int(team), "n_matches": len(rows), "n_counted": n,
                   "low_data": n < min_matches}
            for k in _SUM_KEYS:
                rec[f"{k}_per_match"] = r(sum(s[k] for s in pools) / n, 1) if n else None
            for k in ("density_targeting", "dense_share", "balls_per_10m", "balls_per_min"):
                vals = [x[k] for x in counted if x.get(k) is not None]
                rec[f"{k}_per_match"] = r(float(np.mean(vals)), 3) if vals else None
            intake = sum(s["intake_m2"] for s in pools)
            pw = sum(s["pct_weight_m2"] for s in pools)
            path = sum(s["path_m"] for s in pools)
            tracked = sum(s["tracked_s"] for s in pools)
            balls = intake / ball
            rec.update({
                "density_targeting": r(sum(s["pct_sum"] for s in pools) / pw, 3) if pw > 0 else None,
                "dense_share": r(sum(s["dense_m2"] for s in pools) / intake, 3) if intake > 0 else None,
                "steal_share": r(sum(s["steal_balls"] for s in pools) / balls, 3) if balls > 0 else None,
                "balls_per_10m": r(10.0 * balls / path, 2) if path > 1.0 else None,
                "balls_per_min": r(balls / (tracked / 60.0), 2) if tracked > 10.0 else None,
            })
            m = team_map.get(team)
            rec["pickup_map"] = _sparse(m, ball, 1, _TEAM_MAP_MIN) if m is not None else []
            rec["matches"] = rows
            teams[str(team)] = rec

        order = ranking.assign_ranks(
            teams, lambda t: ((t["intake_balls_per_match"], t["density_targeting"] or 0.0)
                              if t["intake_balls_per_match"] is not None else None))
        summaries.sort(key=ranking.match_sort_key)
        return {
            "teams": teams, "ranking": order, "score_key": "intake_balls_per_match",
            "grid": grid,
            "event_maps": {"pickups": _sparse(ev_pick, ball) if ev_pick is not None else [],
                           "landings": _sparse(ev_land, ball) if ev_land is not None else [],
                           "steals": _sparse(ev_steal, ball) if ev_steal is not None else []},
            "match_summaries": summaries,
            "floor_fuel_missing": sorted(missing),
            # Ground-truth check: alliance floor intake (labelled + unlabelled
            # tracks) / fuel the alliance scored (TBA hubScore totalCount). Robots
            # also shoot into an inactive hub, pass and miss, so ~1.0-1.6 is
            # expected; the airborne-ball tracker counts ~1.5x scored launches.
            "calibration": {
                "intake_vs_scored": {"n": len(calib),
                                     "median": r(float(np.median(calib)), 2) if calib else None,
                                     "p25": r(float(np.percentile(calib, 25)), 2) if calib else None,
                                     "p75": r(float(np.percentile(calib, 75)), 2) if calib else None},
                "source": "tba_hub_scores (MatchData.fuel_attribution)"},
            "map_units": ("event_maps + teams[].pickup_map: sparse [[ix, iy, balls]] on "
                          "the grid, summed over the event; event maps in field coords "
                          "(blue wall at ix=0), pickup_map in alliance perspective (own "
                          "zone at ix=0)"),
            "legend": (
                f"Intake = floor fuel that was there before a robot came within "
                f"{hp['pickup_radius_m']:g} m and gone after it left (per 0.25 m cell, "
                f"2 Hz grid, flicker while it was there ignored), minus fuel that "
                f"appeared next to it (bulldozed / spilled), netted per robot per match "
                f"phase; 1 ball = {ball:g} m² of covered carpet. Steals = "
                f"intake from the opponent alliance zone. Density targeting = intake-"
                f"weighted percentile of the local fuel density (within "
                f"{hp['pickup_radius_m']:g} m) the robot picked from, against every "
                f"fuel-holding spot on the field at that moment (1.0 = always the densest "
                f"pile). Dense share = intake from spots >= 0.12 local density. Unlabelled "
                f"tracks take part as anonymous robots (their intake shows only in the "
                f"alliance totals). Noise floor: robots' paths shifted 30 s in time still "
                f"'intake' ~1/6 as much. Landings = fuel that appeared away from robots, "
                f"netted per cell per phase."),
        }
