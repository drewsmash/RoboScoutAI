"""Leave out dead-robot matches (``registry.run_metric(..., exclude_dead=True)``,
``?exclude_dead=1``): a (team, match) the announcer called dead (a matched "dead"
note on a lineup team) drops out of THAT team's own rows and aggregates only.
Every other team's numbers stay byte-identical: the dead robot is still in the
match for its partners and opponents (alliance totals, fuel attribution, defense)."""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_scouting_fuel_harvest import _compact, _doc, _eaten_at
from web import announcer as ann
from web.scouting import api, loader, ranking, registry
from web.scouting.geometry import field_dims
from web.scouting.metrics.announcer import dead_teams
from web.scouting.model import MatchData, Sample, TeamMatch

L, W = field_dims(2026)
DT = 0.2
N = 300                                   # 60 s of teleop from t = 20
EVENT = "2026tst"
RED, BLUE = [101, 102, 103], [201, 202, 203]
DEAD = {"2026tst_qm2": [201], "2026tst_qm10": [102, 103]}
OTHERS = ("101", "202", "203")            # never dead: their numbers must not move
HONORING = ("movement", "cycles", "defense", "defense_types", "shooting_passing",
            "fuel_harvest", "floor_fuel")
NOT_HONORING = ("announcer", "auto_paths", "shift_heatmap", "archetype")


# ----------------------------------------------------------------- synthetic event
def _still(p, n):
    return [p] * n


def _lerp(p0, p1, n):
    return [(p0[0] + (p1[0] - p0[0]) * k / (n - 1), p0[1] + (p1[1] - p0[1]) * k / (n - 1))
            for k in range(n)]


def _circle(c, rad, v, n=N):
    w = v / rad
    return [(c[0] + rad * math.cos(w * i * DT), c[1] + rad * math.sin(w * i * DT)) for i in range(n)]


def _trips(own_x, neu_x, y, n=N):
    pts = []
    while len(pts) < n:
        pts += (_still((own_x, y), 25) + _lerp((own_x, y), (neu_x, y), 6)[1:-1]
                + _still((neu_x, y), 25) + _lerp((neu_x, y), (own_x, y), 6)[1:-1])
    return pts[:n]


def _samples(xy, alliance, seed):
    """Teleop samples every DT from t = 20 at absolute (x, y), jittered a little so a
    still robot is never a bit-identical held run."""
    rng = np.random.default_rng(seed)
    out = []
    for i, (x, y) in enumerate(xy):
        x, y = x + rng.normal(0, 0.03), y + rng.normal(0, 0.03)
        t = round(20.0 + i * DT, 6)
        ax, ay = (L - x, W - y) if alliance == "red" else (x, y)
        out.append(Sample(frame_num=1000 + i, t_match=t, period="teleop", remaining=round(160.0 - t, 6),
                          x=float(x), y=float(y), ax=float(ax), ay=float(ay), dt=DT,
                          slot=("R" if alliance == "red" else "B") + "1", alliance=alliance))
    return out


def _paths(num) -> dict:
    if num == 2:
        # 201 (dead here) sits in its own zone with red 101 on it (zone defense), then
        # drives over the neutral pile at t = 38 beside its partner 202 (shared intake)
        return {
            101: _still((3.0, 4.0), 50) + _lerp((3.0, 4.0), (12.0, 2.0), 25) + _still((12.0, 2.0), 225),
            102: _trips(L - 2.0, L - 8.0, W - 0.6),
            103: _circle((11.0, 6.0), 1.5, 1.0),
            201: (_still((2.0, 4.0), 50) + _lerp((2.0, 4.0), (5.0, 4.0), 10)
                  + _lerp((5.0, 4.0), (15.0, 4.0), 100) + _still((15.0, 4.0), 140)),
            202: _still((6.0, 4.2), 65) + _lerp((6.0, 4.2), (14.0, 4.2), 100) + _still((14.0, 4.2), 135),
            203: _still((3.0, 7.0), N)}
    k = 0.5 if num == 1 else 0.8
    return {101: _circle((12.0, 4.0), 1.5, 1.0 + k), 102: _trips(L - 2.0, L - 8.0, W - 0.6),
            103: _circle((11.0, 6.0), 1.5, 2.0 - k), 201: _trips(2.0, 8.0, 0.6),
            202: _circle((6.0, 6.0), 1.5, 1.5 + k), 203: _still((3.0, 7.0 - k), N)}


def _floor_fuel(num):
    if num == 10:
        return None                                    # no floor-fuel doc for this match
    doc = _doc(_eaten_at(39.0 if num == 2 else 45.0))
    for i, fr in enumerate(doc["frames"]):           # fuel flows into blue's zone (inactive shift1)
        fr["zones"]["blue_alliance"]["mass"] = 0.05 * i
    doc["volleys"] = [{"robot": "201", "action": "passing", "duration_s": 3.0},
                      {"robot": "202", "action": "passing", "duration_s": 1.0},
                      {"robot": "101", "action": "shooting", "duration_s": 2.0}]
    return _compact(doc)


def _fuel_attribution(num):
    robots, volleys, events = {}, [], []
    for i, t in enumerate(RED + BLUE):
        al = "red" if t in RED else "blue"
        pts = 0.0 if (num, t) == (2, 201) else 10.0 * (i + 1) + num
        robots[str(t)] = {
            "alliance": al, "auto_points": pts / 4, "teleop_points": 3 * pts / 4,
            "total_points": pts, "shooting_s": 5.0 + i, "passing_s": 1.0 + num / 10,
            "shots_counted_60hz": 10 + i + num, "estimated_fire_rate_bps": 3.0 + 0.1 * i,
            "shooting_positions": [{"ax": 2.0 + 0.1 * i, "ay": 4.0 + 0.1 * num,
                                    "dist_to_hub_m": 2.5 + 0.1 * i}]}
        volleys.append({"robot": str(t), "action": "shooting", "duration_s": 1.5,
                        "mean_pos_alliance": [2.0, 3.0 + 0.1 * i], "attributed_points": pts / 2})
        volleys.append({"robot": str(t), "action": "passing", "duration_s": 1.0 + i / 10,
                        "mean_pos_alliance": [9.0, 4.0 + 0.1 * i], "mean_dist_to_target_m": 5.0})
        if pts:
            events.append({"shift": "shift1", "method": "solo", "splits": {str(t): pts}})
    return {"tba_hub_scores": {"red": {"totalPoints": 120 + num}, "blue": {"totalPoints": 140 + num}},
            "point_attribution": {"robots": robots, "events": events, "reconciled_with_tba": True},
            "volleys": volleys,
            "ball_tracking": {"peak_windows_by_robot": {str(t): [5, 4, 4, 3, 3, 2] for t in RED + BLUE},
                              "peak_window_s": 1.0}}


def _note(team, etype, quote, t0, matched=True):
    return {"t0": t0, "t1": t0 + 2.0, "team": str(team), "alliance": "red", "type": etype,
            "quote": quote, "matched": matched}


NOTES = {
    1: [_note(203, "dead", "203 might be dead", 40.0, matched=False),   # loose quote: not counted
        _note(202, "stuck", "202 is stuck on the bump", 50.0)],            # not dead
    2: [_note(201, "dead", "still no lights on 201", 70.0),
        _note(201, "dead", "201 is dead on the field", 50.0),
        _note(9999, "dead", "9999 is dead", 60.0),                          # not in this match
        _note(101, "defense_played", "101 is all over 201", 30.0)],
    10: [_note(103, "dead", "103 has lost comms", 80.0), _note(102, "dead", "102 is disabled", 90.0)],
}


def _match(num) -> MatchData:
    key = f"{EVENT}_qm{num}"
    md = MatchData(event_key=EVENT, match_key=key, comp_level="qm", match_number=num,
                   set_number=1, year=2026, replay_id=f"r{num}", replay_created_at=None,
                   legacy_labels=False, alliances={"red": list(RED), "blue": list(BLUE)},
                   hub_auto={"red": 1, "blue": 2}, frame_period_s=DT,
                   fuel_attribution=_fuel_attribution(num))
    for t, xy in _paths(num).items():
        alliance, station = md.station_of(t)
        md.teams[t] = TeamMatch(team=t, alliance=alliance, station=station,
                                samples=_samples(xy, alliance, seed=num * 1000 + t))
    md.floor_fuel = _floor_fuel(num)
    roster = {str(t): {"alliance": "red" if t in RED else "blue", "nickname": None, "aliases": []}
              for t in RED + BLUE}
    md.announcer = {"version": ann.SCHEMA_VERSION, "event_key": EVENT, "match_key": key,
                    "time_base": "video_s", "roster": roster, "words": [], "events": NOTES[num]}
    return md


def _event() -> list:
    return [_match(1), _match(2), _match(10)]


@pytest.fixture
def event(monkeypatch):
    matches = _event()
    monkeypatch.setattr(loader, "load_event", lambda ek, db=None: (matches, []))
    monkeypatch.setattr(loader, "source_fingerprint", lambda ek, db=None: ("fp", ek))
    registry._CACHE.clear()
    registry._LOAD_CACHE.clear()
    yield matches
    registry._CACHE.clear()
    registry._LOAD_CACHE.clear()


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _no_rank(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "rank"}


def _keys(row) -> list:
    return [m["match_key"] for m in row["matches"]]


# ----------------------------------------------------------------- dead pairs
def test_dead_needs_a_matched_dead_note_about_a_team_in_that_match():
    m1, m2, m10 = _event()
    assert dead_teams(m1) == {}                       # unmatched dead + a matched "stuck"
    # both quotes, in the order they were said; 9999 is not in this match
    assert dead_teams(m2) == {201: ["201 is dead on the field", "still no lights on 201"]}
    assert dead_teams(m10) == {102: ["102 is disabled"], 103: ["103 has lost comms"]}
    m2.announcer = None
    assert dead_teams(m2) == {}
    m10.announcer = {"events": [{"team": "x", "type": "dead", "matched": True}, "junk",
                                {"team": 103, "type": "dead", "matched": True}]}
    assert dead_teams(m10) == {103: [""]}


def test_team_tracks_skips_only_that_teams_own_match():
    m1, m2, _ = _event()
    cp = copy.copy(m2)
    cp.excluded_teams = frozenset({201})
    got = [(md.match_key, t) for md, t, *_ in ranking.team_tracks([m1, cp], ranking.COMMON_DEFAULTS)]
    assert (f"{EVENT}_qm2", 201) not in got and (f"{EVENT}_qm1", 201) in got
    assert len(got) == 11
    assert ranking.lineup_teams(cp) == RED + BLUE     # the match still has all six robots
    assert m2.excluded_teams == frozenset()


def test_which_metrics_honor_the_flag():
    flags = {m.key: m.info()["honors_exclude_dead"] for m in registry.all_metrics()}
    assert {k for k in HONORING} <= set(flags) and {k for k in NOT_HONORING} <= set(flags)
    assert all(flags[k] for k in HONORING)
    assert not any(flags[k] for k in NOT_HONORING)


# ----------------------------------------------------------------- per metric
@pytest.mark.parametrize("key", HONORING)
def test_only_the_dead_teams_own_numbers_change(event, key):
    off = registry.run_metric(EVENT, key)
    on = registry.run_metric(EVENT, key, exclude_dead=True)
    assert off["exclude_dead"] is False and "excluded" not in off
    assert on["exclude_dead"] is True
    # every other team: byte-identical apart from its rank among the others
    for t in OTHERS:
        assert _same(_no_rank(on["teams"][t]), _no_rank(off["teams"][t])), (key, t)
    # the dead team-matches are gone from those teams' own rows, nothing else is
    for mk, teams in DEAD.items():
        for team in teams:
            o = off["teams"][str(team)]
            if mk not in _keys(o):
                continue                       # the metric never had a row for it
            n = on["teams"][str(team)]
            assert _keys(n) == [k for k in _keys(o) if k != mk], (key, team)
            assert n["n_matches"] == o["n_matches"] - 1
            kept = [m for m in o["matches"] if m["match_key"] != mk]
            assert _same(n["matches"], kept)
    # ranks still form a proper ranking over the new numbers
    ranks = sorted(t["rank"] for t in on["teams"].values() if t["rank"] is not None)
    assert ranks == list(range(1, len(ranks) + 1))


def test_defense_keeps_what_the_dead_robot_received_and_gave_in_others_rows(event):
    off = registry.run_metric(EVENT, "defense_types")
    on = registry.run_metric(EVENT, "defense_types", exclude_dead=True)
    row = next(m for m in off["teams"]["101"]["matches"] if m["match_key"] == f"{EVENT}_qm2")
    assert row["targets"].get("201", 0) > 5          # 101 played zone defense on dead 201
    assert _same(on["teams"]["101"], {**off["teams"]["101"], "rank": on["teams"]["101"]["rank"]})


def test_fuel_shared_with_the_dead_partner_is_not_reassigned(event):
    for key, field in (("fuel_harvest", "intake_balls"), ("floor_fuel", "feeding_inflow_m2")):
        off = registry.run_metric(EVENT, key)
        on = registry.run_metric(EVENT, key, exclude_dead=True)
        row = lambda env, t: next(m for m in env["teams"][t]["matches"]
                                  if m["match_key"] == f"{EVENT}_qm2")
        assert row(off, "201")[field] > 0 and row(off, "202")[field] > 0, key
        assert row(on, "202")[field] == row(off, "202")[field], key
        assert _same(on["match_summaries"], off["match_summaries"]), key
    ff_off = registry.run_metric(EVENT, "floor_fuel")
    # 202 passed 1 s of the alliance's 4 s: a quarter of the inflow, dead partner or not
    total = ff_off["match_summaries"][1]["inactive_inflow_m2"]["blue"]
    assert row(ff_off, "202")["feeding_inflow_m2"] == pytest.approx(total / 4, abs=2e-3)
    fh_on, fh_off = (registry.run_metric(EVENT, "fuel_harvest", exclude_dead=d) for d in (True, False))
    assert _same(fh_on["event_maps"], fh_off["event_maps"])
    ff_on = registry.run_metric(EVENT, "floor_fuel", exclude_dead=True)
    assert _same(ff_on["shift_maps"], ff_off["shift_maps"])


def test_shooting_event_maps_stay_and_the_dead_teams_average_rises(event):
    off = registry.run_metric(EVENT, "shooting_passing")
    on = registry.run_metric(EVENT, "shooting_passing", exclude_dead=True)
    for k in ("shoot_cells", "pass_cells", "dist_hist", "shift_points_avg", "median_shoot_dist_m"):
        assert _same(on["event_summary"][k], off["event_summary"][k]), k
    assert on["n_matches_with_data"] == off["n_matches_with_data"] == 3
    a, b = off["teams"]["201"], on["teams"]["201"]
    assert b["total_points_per_match"] > a["total_points_per_match"]
    assert (a["n_matches"], b["n_matches"]) == (3, 2)
    assert on["order"] == sorted(on["teams"], key=lambda t: on["teams"][t]["rank"])


# ----------------------------------------------------------------- registry
def test_envelope_lists_the_left_out_pairs_in_match_order(event):
    env = registry.run_metric(EVENT, "cycles", exclude_dead=True)
    head = lambda n: {"match_key": f"{EVENT}_qm{n}", "comp_level": "qm", "set_number": 1,
                      "match_number": n}
    assert env["excluded"] == [
        {"team": 201, **head(2), "quotes": ["201 is dead on the field", "still no lights on 201"]},
        {"team": 102, **head(10), "quotes": ["102 is disabled"]},
        {"team": 103, **head(10), "quotes": ["103 has lost comms"]}]
    # the envelope still describes the whole event
    assert [s["match_key"] for s in env["sources"]] == [f"{EVENT}_qm{n}" for n in (1, 2, 10)]


def test_cache_keeps_the_flag_apart_and_never_touches_the_cached_matches(event):
    on = registry.run_metric(EVENT, "movement", exclude_dead=True)
    off = registry.run_metric(EVENT, "movement")
    assert on is not off
    assert registry.run_metric(EVENT, "movement", exclude_dead=True) is on
    assert registry.run_metric(EVENT, "movement") is off
    assert _keys(on["teams"]["201"]) == [f"{EVENT}_qm1", f"{EVENT}_qm10"]
    assert _keys(off["teams"]["201"]) == [f"{EVENT}_qm1", f"{EVENT}_qm2", f"{EVENT}_qm10"]
    (cached,) = registry._LOAD_CACHE.values()
    assert all(a is b for a, b in zip(cached[0], event))
    assert all(md.excluded_teams == frozenset() for md in event)


def test_a_metric_that_does_not_honor_the_flag_ignores_it(event):
    off = registry.run_metric(EVENT, "announcer")
    on = registry.run_metric(EVENT, "announcer", exclude_dead=True)
    assert on["exclude_dead"] is False and "excluded" not in on
    assert _same(on["teams"], off["teams"])
    assert on["teams"]["201"]["dead"] == 2         # its own notes are all still there


# ----------------------------------------------------------------- API
def test_api_exclude_dead_query(event):
    app = FastAPI()
    app.include_router(api.router)
    c = TestClient(app)
    base = f"/api/scouting/{EVENT}/metric/cycles"
    for q, want in (("", False), ("?exclude_dead=1", True), ("?exclude_dead=true", True),
                    ("?exclude_dead=YES", True), ("?exclude_dead=on", True),
                    ("?exclude_dead=0", False), ("?exclude_dead=maybe", False),
                    ("?exclude_dead=", False)):
        r = c.get(base + q)
        assert r.status_code == 200, q
        env = r.json()
        assert env["exclude_dead"] is want, q
        assert (f"{EVENT}_qm2" in _keys(env["teams"]["201"])) is not want, q
    one = c.get(base + "?team=201&exclude_dead=1&min_matches=1").json()
    assert list(one["teams"]) == ["201"] and one["exclude_dead"] is True
    assert one["params"]["min_matches"] == 1 and "exclude_dead" not in one["params"]
    assert _keys(one["teams"]["201"]) == [f"{EVENT}_qm1", f"{EVENT}_qm10"]
    an = c.get(f"/api/scouting/{EVENT}/metric/announcer?exclude_dead=1").json()
    assert an["exclude_dead"] is False and "excluded" not in an
