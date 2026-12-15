"""Fuel harvesting: attribution core, metric, playback, and the compact floor-fuel
loader path (floor_fuel_store + decode_grid fast path) on synthetic grids."""
import base64
import gzip
import json
import os

import numpy as np
import pytest

from web.field.floor_fuel import decode_grid
from web.scouting import floor_fuel_store, fuel_harvest_core as core, fuel_playback
from web.scouting.geometry import field_dims, to_alliance
from web.scouting.metrics.floor_fuel import FloorFuelMetric
from web.scouting.metrics.fuel_harvest import FuelHarvest
from web.scouting.model import MatchData, Sample, TeamMatch

L, W = field_dims(2026)
NX, NY, CELL = 67, 33, 0.25
BALL = core.DEFAULTS["ball_area_m2"]
T0, T1 = 32.0, 52.0          # all inside teleop shift1 (remaining 128 .. 108)


def _times():
    return [round(T0 + 0.5 * i, 3) for i in range(int((T1 - T0) / 0.5) + 1)]


def _doc(grid_at):
    """Full floor-fuel doc: ``grid_at(t) -> (ny, nx) float density`` at 2 Hz.
    Cells are stored like FloorFuelTracker.snapshot (>= 4/255, conf 255)."""
    frames = []
    for i, t in enumerate(_times()):
        d = np.clip(np.rint(grid_at(t) * 255), 0, 255).astype(int)
        ys, xs = np.nonzero(d >= 4)
        frames.append({
            "frame_num": 1000 + 15 * i, "t_match": t, "period": "teleop",
            "remaining": round(160.0 - t, 2),
            "zones": {"blue_alliance": {"mass": 0.0}, "neutral": {"mass": float(d.sum()) / 255 * CELL * CELL},
                      "red_alliance": {"mass": 0.0}},
            "clusters": [{"id": 1, "tier": "dense", "cx": 8.0, "cy": 4.0, "mass": 0.5,
                          "zone": "neutral", "contour_m": [[7.5, 3.5], [8.5, 3.5], [8.5, 4.5]]}],
            "pieces": [{"id": 1, "x": 8.0, "y": 4.0}],
            "cells": [[int(x), int(y), int(d[y, x]), 255] for y, x in zip(ys.tolist(), xs.tolist())],
            "launches": [],
        })
    return {"version": 1, "field_m": [L, W], "sample_hz": 2.0,
            "grid": {"cell_m": CELL, "nx": NX, "ny": NY, "origin": "wpilib_blue_right",
                     "density_scale": 255, "encoding": "sparse_u8"},
            "volleys": [], "frames": frames}


def _compact(doc):
    light, arr = floor_fuel_store.compact_doc(doc)
    return floor_fuel_store.attach_grids(light, arr)


def _pile(ix0, ix1, iy0, iy1, d=0.6):
    g = np.zeros((NY, NX))
    g[iy0:iy1 + 1, ix0:ix1 + 1] = d
    return g


def _drive(x0, x1, y, alliance="blue", slot="B1", t0=T0, t1=T1):
    """Samples every 0.2 s driving x0 -> x1 at height y between t0 and t1."""
    out = []
    n = int(round((t1 - t0) / 0.2)) + 1
    for i in range(n):
        t = t0 + 0.2 * i
        x = x0 + (x1 - x0) * i / (n - 1)
        ax, ay = to_alliance(x, y, alliance, 2026)
        out.append(Sample(frame_num=1000 + 6 * i, t_match=round(t, 3), period="teleop",
                          remaining=round(160 - t, 3), x=x, y=y, ax=ax, ay=ay, dt=0.2,
                          slot=slot, alliance=alliance))
    return out


def _md(doc, robots, key="2026tst_qm1", unidentified=None, compact=True):
    red, blue = [101, 102, 103], [201, 202, 203]
    md = MatchData(event_key="2026tst", match_key=key, comp_level="qm",
                   match_number=int(key.split("qm")[1]), set_number=1, year=2026,
                   replay_id=f"r-{key}", replay_created_at=None, legacy_labels=False,
                   alliances={"red": red, "blue": blue}, hub_auto={"red": 1, "blue": 2},
                   frame_period_s=0.2)
    for team, samples in robots.items():
        alliance, station = md.station_of(team)
        md.teams[team] = TeamMatch(team=team, alliance=alliance, station=station,
                                   samples=list(samples))
    md.unidentified = dict(unidentified or {})
    md.floor_fuel = (_compact(doc) if compact else doc) if doc else None
    return md


def _summary(h, team):
    r = next(i for i, rb in enumerate(h.robots) if rb.team == team)
    return core.robot_summary(h, r)


# pile in the neutral zone: x 7.5..8.5, y 3.5..4.5 -> 16 cells x 0.6 = 0.6 m^2
PILE = (30, 33, 14, 17)
PILE_BALLS = 16 * 0.6 * CELL * CELL / BALL


def _eaten_at(t_gone, pile=PILE):
    return lambda t: _pile(*pile) if t < t_gone else np.zeros((NY, NX))


# ----------------------------------------------------------------- attribution core
@pytest.mark.parametrize("compact", [True, False])
def test_robot_driving_over_a_pile_gets_the_intake(compact):
    # robot crosses x=8 at t=38; the pile reads empty from t=39 (it drove off)
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, compact=compact)
    h = core.harvest_match(md)
    s = _summary(h, 201)
    assert s["intake_balls"] == pytest.approx(PILE_BALLS, rel=0.02)
    assert s["neutral_balls"] == pytest.approx(PILE_BALLS, rel=0.02)
    assert s["steal_balls"] == 0 and s["own_balls"] == 0
    assert s["teleop_balls"] == pytest.approx(s["intake_balls"])
    assert s["n_pickups"] >= 1
    assert h.attributed_drop_m2 == pytest.approx(h.drop_total_m2)
    # the pile was the only fuel: it is the densest spot there was
    assert s["density_targeting"] >= 0.9
    assert s["dense_share"] == pytest.approx(1.0)
    ev = core.pickup_events(h)
    assert sum(e["balls"] for e in ev) == pytest.approx(PILE_BALLS, rel=0.02)
    assert all(e["team"] == 201 and e["zone"] == "neutral" for e in ev)
    assert 7.4 < ev[0]["x"] < 8.6 and 3.4 < ev[0]["y"] < 4.6


def test_far_robot_gets_nothing_and_drop_is_unattributed():
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 7.5)})
    h = core.harvest_match(md)
    assert _summary(h, 201)["intake_balls"] == 0
    assert h.unattributed_m2 == pytest.approx(h.drop_total_m2)


def test_bulldozing_nets_to_about_zero():
    # the pile's left half vanishes and the same mass appears 1 m further on,
    # both next to the robot: pushed, not intaken
    def grid(t):
        if t < 39.0:
            return _pile(30, 31, 14, 17)
        return _pile(34, 35, 14, 17)
    md = _md(_doc(grid), {201: _drive(5.0, 15.0, 4.0)})
    h = core.harvest_match(md)
    s = _summary(h, 201)
    assert s["intake_balls"] == pytest.approx(0.0, abs=0.05 * 8 * 0.6 * CELL * CELL / BALL)
    assert h.landing_map.sum() == pytest.approx(0.0)


def test_opponent_zone_pickup_is_a_steal():
    # pile in the RED alliance zone (x >= L - 4.03), eaten by a BLUE robot
    pile = (55, 58, 14, 17)
    md = _md(_doc(_eaten_at(47.0, pile)), {201: _drive(10.0, 16.0, 4.0, t0=T0, t1=T1)})
    h = core.harvest_match(md)
    s = _summary(h, 201)
    assert s["intake_balls"] > 0.9 * PILE_BALLS
    assert s["steal_balls"] == pytest.approx(s["intake_balls"])
    assert h.steal_map.sum() == pytest.approx(h.pickup_map.sum())
    assert {e["zone"] for e in core.pickup_events(h)} == {"opponent"}
    # the same pickup by a RED robot is own-zone fuel, not a steal
    md2 = _md(_doc(_eaten_at(47.0, pile)), {101: _drive(10.0, 16.0, 4.0, "red", "R1")})
    s2 = _summary(core.harvest_match(md2), 101)
    assert s2["own_balls"] == pytest.approx(s2["intake_balls"]) and s2["steal_balls"] == 0


def test_unlabelled_track_absorbs_fuel_next_to_it():
    anon = {"B2": _drive(5.0, 15.0, 4.0, slot="B2")}
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 7.5)}, unidentified=anon)
    h = core.harvest_match(md)
    assert _summary(h, 201)["intake_balls"] == 0
    r_anon = next(i for i, rb in enumerate(h.robots) if rb.team is None)
    assert h.robots[r_anon].alliance == "blue"
    assert core.robot_summary(h, r_anon)["intake_balls"] == pytest.approx(PILE_BALLS, rel=0.02)


def test_unlabelled_duplicate_of_a_labelled_robot_is_ignored():
    anon = {"B1": _drive(5.0, 15.0, 4.1, slot="B1")}     # same robot, briefly unlabelled
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, unidentified=anon)
    h = core.harvest_match(md)
    assert _summary(h, 201)["intake_balls"] == pytest.approx(PILE_BALLS, rel=0.02)


def test_one_frame_flicker_is_filtered():
    # a cell that blinks empty for one sample next to the robot is not a pickup
    def grid(t):
        g = _pile(*PILE)
        if t == 38.5:
            g[14:18, 30:34] = 0.0
        return g
    md = _md(_doc(grid), {201: _drive(5.0, 15.0, 4.0)})
    assert _summary(core.harvest_match(md), 201)["intake_balls"] == pytest.approx(0.0)


def test_temporal_median_keeps_steps_and_drops_blips():
    d = np.array([0, 0, 1, 0, 0, 1, 1, 1], np.float32)[:, None, None]
    m = core.temporal_median(d, 3)[:, 0, 0]
    assert m.tolist() == [0, 0, 0, 0, 0, 1, 1, 1]


def test_alliance_cell_mirrors_red_rotationally():
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)})
    h = core.harvest_match(md)
    assert core.alliance_cell(10, 3, "blue", h) == (10, 3)
    ax, ay = core.alliance_cell(55, 4, "red", h)       # x=13.875, y=1.125
    assert (ax, ay) == (int((L - 13.875) // CELL), int((W - 1.125) // CELL))


# ----------------------------------------------------------------- metric
def _event():
    pile_red_zone = (55, 58, 4, 5)        # x 13.75..14.75, y 1.0..1.5 (red zone, low y)
    m1 = _md(_doc(_eaten_at(47.0, pile_red_zone)),
             {101: _drive(10.0, 16.0, 1.25, "red", "R1"), 201: _drive(5.0, 6.0, 7.0)},
             key="2026tst_qm1")
    m2 = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0), 101: _drive(15.0, 16.0, 7.0, "red", "R1")},
             key="2026tst_qm2")
    m3 = _md(None, {201: _drive(5.0, 15.0, 4.0)}, key="2026tst_qm3")
    return [m1, m2, m3]


def test_metric_structure_ranks_and_missing():
    metric = FuelHarvest()
    res = metric.compute(_event(), dict(metric.default_params))
    assert res["floor_fuel_missing"] == ["2026tst_qm3"]
    assert res["grid"] == {"nx": NX, "ny": NY, "cell_m": CELL, "field_m": [round(L, 3), round(W, 3)],
                           "alliance_zone_x": pytest.approx(4.0286, abs=1e-3)}
    assert set(res["event_maps"]) == {"pickups", "landings", "steals"}
    t201, t101 = res["teams"]["201"], res["teams"]["101"]
    assert t201["n_matches"] == 3 and t201["n_counted"] == 2
    assert t201["intake_balls_per_match"] == pytest.approx(PILE_BALLS / 2, rel=0.05)
    rows = {m["match_key"]: m for m in t201["matches"]}
    assert rows["2026tst_qm3"]["counted"] is False and rows["2026tst_qm3"]["floor_fuel"] is False
    for k in ("intake_balls", "auto_balls", "teleop_balls", "own_balls", "neutral_balls",
              "steal_balls", "density_targeting", "dense_share", "path_m", "balls_per_10m",
              "balls_per_min", "n_pickups", "alliance", "station", "match_key"):
        assert k in rows["2026tst_qm2"]
    assert rows["2026tst_qm2"]["path_m"] == pytest.approx(10.0, rel=0.1)
    for k in ("steal_share", "density_targeting", "dense_share", "balls_per_10m", "balls_per_min",
              "pickup_map", "rank", "low_data"):
        assert k in t201
    # 201: 16-cell pile in qm2 only (qm3 not counted); 101: 8-cell pile in qm1, 0 in qm2
    assert t101["intake_balls_per_match"] == pytest.approx(PILE_BALLS / 4, rel=0.05)
    assert res["ranking"] == ["201", "101"] + res["ranking"][2:] and t101["rank"] == 2
    assert t101["steal_balls_per_match"] == 0 and t101["own_balls_per_match"] > 0
    ms = {m["match_key"]: m for m in res["match_summaries"]}
    assert set(ms) == {"2026tst_qm1", "2026tst_qm2"}
    assert ms["2026tst_qm2"]["intake_balls"]["blue"] == pytest.approx(PILE_BALLS, rel=0.05)
    assert ms["2026tst_qm2"]["attributed_frac"] == pytest.approx(1.0)
    assert set(ms["2026tst_qm1"]["zone_mass_start"]) == set(core.ZONES)
    json.dumps(res)


def test_metric_pickup_map_is_alliance_perspective():
    metric = FuelHarvest()
    res = metric.compute(_event()[:1], dict(metric.default_params))
    cells = res["teams"]["101"]["pickup_map"]
    assert cells
    # red ate fuel at field x 13.75..14.75, y 1.0..1.5: own zone LEFT, mirrored in y
    xs = {c[0] for c in cells}
    ys = {c[1] for c in cells}
    assert max(xs) * CELL < 4.0 and min(ys) * CELL > W / 2
    assert sum(c[2] for c in cells) == pytest.approx(8 * 0.6 * CELL * CELL / BALL, rel=0.05)
    # the event map stays in field coordinates
    ev = res["event_maps"]["pickups"]
    assert min(c[0] for c in ev) * CELL > 12.0


def test_floor_fuel_metric_same_on_compact_and_full_docs():
    metric = FloorFuelMetric()
    full = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, compact=False)
    comp = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, compact=True)
    a = metric.compute([full], dict(metric.default_params))
    b = metric.compute([comp], dict(metric.default_params))
    assert a["shift_maps"] == b["shift_maps"] and a["match_summaries"] == b["match_summaries"]


# ----------------------------------------------------------------- playback
def test_playback_payload(tmp_path):
    doc = _doc(_eaten_at(39.0))
    src = tmp_path / "2026tst_qm2.json.gz"
    with gzip.open(src, "wt") as fh:
        json.dump(doc, fh)
    md = _md(None, {201: _drive(5.0, 15.0, 4.0)}, key="2026tst_qm2")
    md.floor_fuel_path = str(src)
    md.floor_fuel = floor_fuel_store.load_compact(src)
    body, gz = fuel_playback.playback(md, dict(FuelHarvest.default_params))
    assert gzip.decompress(gz) == body
    pb = json.loads(body)
    assert pb["match_key"] == "2026tst_qm2" and pb["ball_area_m2"] == BALL
    assert pb["grid"]["nx"] == NX and pb["alliances"]["blue"] == [201, 202, 203]
    assert [p["name"] for p in pb["phases"]] == ["shift1"]
    assert len(pb["frames"]) == len(doc["frames"])
    f0 = pb["frames"][0]
    d = np.frombuffer(base64.b64decode(f0["d"]), np.uint8).reshape(NY, NX)
    assert d[15, 31] == 153 and d.sum() == 16 * 153
    assert f0["clusters"][0]["contour_m"] and f0["pieces"] == [[8.0, 4.0]]
    assert f0["robots"][0]["team"] == 201 and f0["robots"][0]["alliance"] == "blue"
    assert set(f0["zones"]) == set(core.ZONES)
    assert sum(p["balls"] for p in pb["pickups"]) == pytest.approx(PILE_BALLS, rel=0.02)
    tot = pb["team_totals"]["201"]
    row = next(m for m in FuelHarvest().compute([md], dict(FuelHarvest.default_params))
               ["teams"]["201"]["matches"])
    for k in ("intake_balls", "steal_balls", "density_targeting", "n_pickups", "path_m"):
        assert tot[k] == row[k]


# ----------------------------------------------------------------- loader / compact store
def _write(path, doc):
    with gzip.open(path, "wt") as fh:
        json.dump(doc, fh)
    return path


def test_resolve_prefers_sidecar_then_backfill(tmp_path, monkeypatch):
    rd, bf = tmp_path / "replay", tmp_path / "bf"
    (bf / "2026tst").mkdir(parents=True)
    rd.mkdir()
    monkeypatch.setenv("FLOOR_FUEL_BACKFILL_DIR", str(bf))
    assert floor_fuel_store.resolve(rd, "2026tst", "2026tst_qm1") is None
    b = _write(bf / "2026tst" / "2026tst_qm1.json.gz", {"frames": []})
    assert floor_fuel_store.resolve(rd, "2026tst", "2026tst_qm1") == b
    assert floor_fuel_store.resolve(None, "2026tst", "2026tst_qm1") == b
    s = _write(rd / "floor_fuel.json.gz", {"frames": []})
    assert floor_fuel_store.resolve(rd, "2026tst", "2026tst_qm1") == s
    monkeypatch.delenv("FLOOR_FUEL_BACKFILL_DIR")
    assert floor_fuel_store.backfill_dir() == floor_fuel_store.DEFAULT_BACKFILL_DIR


def test_compact_cache_build_reuse_and_invalidate(tmp_path):
    doc = _doc(_eaten_at(39.0))
    src = _write(tmp_path / "2026tst_qm1.json.gz", doc)
    a = floor_fuel_store.load_compact(src)
    jp, npy = floor_fuel_store.cache_paths(src)
    assert jp.name == "2026tst_qm1.compact.json" and jp.is_file() and npy.is_file()
    fr = a["frames"][0]
    assert "cells" not in fr and "pieces" not in fr and "clusters" not in fr
    assert fr["n_pieces"] == 1 and fr["n_clusters"] == 1 and fr["n_dense"] == 1
    assert set(a) >= {"grid", "field_m", "sample_hz", "volleys", "frames"}
    for i in (0, 20):
        d0, c0 = decode_grid(doc["frames"][i], NX, NY)
        d1, c1 = decode_grid(a["frames"][i], NX, NY)
        assert np.array_equal(d0, d1) and np.array_equal(c0, c1)
    # second load: served from the memory-mapped cache, not rebuilt
    mtime = npy.stat().st_mtime_ns
    b = floor_fuel_store.load_compact(src)
    assert npy.stat().st_mtime_ns == mtime
    assert isinstance(b["frames"][0]["_d_u8"].base, np.memmap) or isinstance(
        b["frames"][0]["_d_u8"], np.memmap)
    assert floor_fuel_store.prebuild([src]) == 0
    # source rewritten -> cache stale -> rebuilt with the new content
    doc2 = _doc(lambda t: np.zeros((NY, NX)))
    _write(src, doc2)
    os.utime(src, ns=(mtime + 10**9, mtime + 10**9))
    c = floor_fuel_store.load_compact(src)
    assert c["frames"][0]["_d_u8"].sum() == 0
    assert floor_fuel_store.load_compact(tmp_path / "missing.json.gz") is None
    assert floor_fuel_store.load_compact(None) is None


def test_compact_load_without_writable_cache_dir(tmp_path, monkeypatch):
    src = _write(tmp_path / "x.json.gz", _doc(_eaten_at(39.0)))
    monkeypatch.setattr(floor_fuel_store, "_write_cache", lambda *a, **k: False)
    a = floor_fuel_store.load_compact(src)
    assert len(a["frames"]) == len(_times()) and a["frames"][0]["_d_u8"].shape == (NY, NX)
    assert not floor_fuel_store.cache_paths(src)[0].exists()


def test_prebuild_builds_missing_caches(tmp_path):
    srcs = [_write(tmp_path / f"m{i}.json.gz", _doc(_eaten_at(39.0))) for i in range(2)]
    assert floor_fuel_store.prebuild(srcs + [None], workers=1) == 2
    assert all(floor_fuel_store._cache_valid(s) for s in srcs)
    assert floor_fuel_store.prebuild(srcs) == 0


def test_export_drops_compact_grids():
    from web.scouting import export
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)})
    row = export.match_row(md, {}, paths=False)
    json.dumps(row["floor_fuel"])
    assert all(not k.startswith("_") for fr in row["floor_fuel"]["frames"] for k in fr)
    fr = export._ff_frame_cells(md.floor_fuel["frames"][0])
    assert "_d_u8" not in fr and "_c_u8" not in fr
    json.dumps(fr)


def test_flicker_while_robot_is_there_cancels():
    # the pile reads empty for 3 samples while the robot sits next to it,
    # then reads full again: nothing was intaken
    def grid(t):
        g = _pile(*PILE)
        if 38.0 <= t <= 39.0:
            g[14:18, 30:34] = 0.0
        return g
    md = _md(_doc(grid), {201: _drive(7.0, 9.0, 4.0, t0=36.0, t1=41.0) + _drive(9.0, 9.0, 7.0, t0=41.2, t1=T1)})
    h = core.harvest_match(md)
    assert _summary(h, 201)["intake_balls"] == pytest.approx(0.0, abs=0.01)


def test_landings_are_persistent_gains_away_from_robots():
    land = (8, 9, 28, 29)            # x 2.0..2.5, y 7.0..7.5: nowhere near the robot
    blink = (50, 51, 28, 29)

    def grid(t):
        g = np.zeros((NY, NX))
        if t >= 40.0:
            g[28:30, 8:10] = 0.5     # fuel landed and stayed
        if 42.0 <= t <= 43.0:
            g[28:30, 50:52] = 0.5    # appeared for 3 samples, then gone again
        return g
    md = _md(_doc(grid), {201: _drive(5.0, 15.0, 2.0)})
    h = core.harvest_match(md)
    b = h.landing_map / BALL
    assert b[land[2]:land[3] + 1, land[0]:land[1] + 1].sum() == pytest.approx(4 * 0.5 * CELL * CELL / BALL, rel=0.02)
    assert b[blink[2]:blink[3] + 1, blink[0]:blink[1] + 1].sum() == pytest.approx(0.0)
    assert _summary(h, 201)["intake_balls"] == 0


def test_metric_ground_truth_check_against_tba():
    md = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, key="2026tst_qm2")
    md.fuel_attribution = {"tba_hub_scores": {"blue": {"totalCount": 20}, "red": {"totalCount": 0}}}
    res = FuelHarvest().compute([md], dict(FuelHarvest.default_params))
    ms = res["match_summaries"][0]
    assert ms["tba_fuel_scored"] == {"red": 0, "blue": 20}
    assert ms["intake_vs_scored"]["blue"] == pytest.approx(PILE_BALLS / 20, rel=0.05)
    assert ms["intake_vs_scored"]["red"] is None
    cal = res["calibration"]["intake_vs_scored"]
    assert cal["n"] == 1 and cal["median"] == pytest.approx(PILE_BALLS / 20, rel=0.05)
    # without a fuel_attribution doc the check is empty, not an error
    md2 = _md(_doc(_eaten_at(39.0)), {201: _drive(5.0, 15.0, 4.0)}, key="2026tst_qm3")
    res2 = FuelHarvest().compute([md2], dict(FuelHarvest.default_params))
    assert res2["calibration"]["intake_vs_scored"]["n"] == 0
    assert res2["match_summaries"][0]["tba_fuel_scored"] == {"red": None, "blue": None}


def test_loader_attaches_backfill_when_no_sidecar(tmp_path, monkeypatch):
    from web.scouting import loader
    bf = tmp_path / "bf"
    (bf / "2026tst").mkdir(parents=True)
    monkeypatch.setenv("FLOOR_FUEL_BACKFILL_DIR", str(bf))
    _write(bf / "2026tst" / "2026tst_qm1.json.gz", _doc(_eaten_at(39.0)))
    rd = tmp_path / "replay"
    rd.mkdir()
    _write(rd / "floor_fuel.json.gz", _doc(lambda t: np.zeros((NY, NX))))
    a = _md(None, {}, key="2026tst_qm1")
    b = _md(None, {}, key="2026tst_qm2")
    c = _md(None, {}, key="2026tst_qm1")
    c.replay_dir = str(rd)
    c.floor_fuel = loader._load_floor_fuel_sidecar(rd)          # what load_event does
    loader.attach_floor_fuel("2026tst", [a, b, c])
    assert a.floor_fuel_path.endswith("2026tst_qm1.json.gz") and a.floor_fuel["frames"]
    assert b.floor_fuel is None and b.floor_fuel_path is None
    assert c.floor_fuel_path == str(rd / "floor_fuel.json.gz")
    assert int(c.floor_fuel["frames"][0]["_d_u8"].sum()) == 0
    fp = floor_fuel_store.backfill_fingerprint("2026tst")
    assert [n for n, _, _ in fp] == ["2026tst_qm1.json.gz"]
