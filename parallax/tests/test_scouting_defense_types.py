"""Defense by type (defense_core + the defense_types metric) on synthetic 2026 matches."""
import numpy as np
import pytest

from web.scouting import defense_core, field_rules, registry
from web.scouting.geometry import field_dims
from web.scouting.metrics import defense_types
from web.scouting.metrics.defense_types import DefenseTypes
from web.scouting.model import MatchData, Sample, TeamMatch

L, W = field_dims(2026)
DT = 0.2
RULES = field_rules.auto_rules(2026)
AZ, BF = RULES.alliance_zone_x, RULES.barrier_far_x
RED, BLUE = (1, 2, 3), (4, 5, 6)


def _samples(xy, alliance, t0=20.0, seed=0, sigma=0.03):
    """Samples every DT from t0 at absolute (x, y) points (None = not seen), with
    a little jitter so a still robot is never a bit-identical held run."""
    rng = np.random.default_rng(seed)
    out = []
    for i, pt in enumerate(xy):
        if pt is None:
            continue
        x, y = pt[0] + rng.normal(0, sigma), pt[1] + rng.normal(0, sigma)
        t = round(t0 + i * DT, 6)
        period = "auto" if t < 20.0 else "teleop"
        rem = (20.0 - t) if period == "auto" else (160.0 - t)
        ax, ay = (L - x, W - y) if alliance == "red" else (x, y)
        out.append(Sample(frame_num=i, t_match=t, period=period, remaining=round(rem, 6),
                          x=float(x), y=float(y), ax=float(ax), ay=float(ay), dt=DT,
                          slot="S1", alliance=alliance))
    return out


def _still(n, x, y):
    return [(x, y)] * n


def _match(num, paths, volleys=None):
    """paths: {team: [absolute (x, y) | None per DT step from t=20]}; teams 1-3 red, 4-6 blue."""
    md = MatchData(event_key="2026tst", match_key=f"2026tst_qm{num}", comp_level="qm",
                   match_number=num, set_number=1, year=2026, replay_id=f"r{num}",
                   replay_created_at=None, legacy_labels=False,
                   alliances={"red": list(RED), "blue": list(BLUE)},
                   hub_auto={"red": 3, "blue": 9}, frame_period_s=DT,
                   fuel_attribution={"volleys": volleys or []})
    for team, xy in paths.items():
        alliance = "red" if team in RED else "blue"
        md.teams[team] = TeamMatch(team=team, alliance=alliance, station=(team - 1) % 3 + 1,
                                   samples=_samples(xy, alliance, seed=num * 10 + team))
    return md


def _gave(res, d, kind=None):
    return [e for e in res.episodes.get(d, []) if kind is None or e["type"] == kind]


# ----------------------------------------------------------------- (a) zone
def test_zone_contact_labels_the_settled_robot_and_not_a_far_one():
    n = 300                                    # 60 s
    md = _match(1, {4: _still(n, 2.0, 4.0),    # blue robot settled in its own zone
                    5: _still(n, 2.0, 0.8),    # blue robot in its zone, 3.3 m from the defender
                    1: _still(n, 3.0, 4.0)})   # red defender 1 m from team 4
    res = defense_core.analyze_match(md)
    eps = _gave(res, 1)
    assert eps and all(e["type"] == "zone" and e["target"] == 4 for e in eps)
    assert sum(e["s"] for e in eps) == pytest.approx(n * DT, abs=1.0)
    assert not any(e["target"] == 5 for e in eps)
    assert res.side_s[1] == pytest.approx(n * DT, abs=1.0)
    assert not _gave(res, 4) and not _gave(res, 5)


# ----------------------------------------------------------------- (b) crossing
def _approach(wait_s):
    """Blue robot: neutral zone x=9 -> home at 2 m/s, stopping wait_s at x=6.3."""
    v = 2.0 * DT
    xs = list(np.arange(9.0, 6.3, -v)) + [6.3] * int(wait_s / DT) + list(np.arange(6.3, 2.0, -v))
    xs += [2.0] * 50
    return [(x, 2.5) for x in xs]


def test_defender_in_the_lane_blocks_the_crossing_and_no_defender_is_clean():
    path = _approach(3.0)
    md = _match(2, {4: path, 1: _still(len(path), 5.6, 3.0)})   # red, in the lane ahead
    res = defense_core.analyze_match(md)
    cross = _gave(res, 1, "crossing")
    assert cross and all(e["target"] == 4 for e in cross)
    assert sum(e["s"] for e in cross) >= 3.0
    ats = res.attempts[4]
    assert len(ats) == 1
    a = ats[0]
    assert a["outcome"] == "success" and a["blocked"] and a["blockers"] == [1]
    assert a["defender_present"] and a["contested_s"] >= 3.0
    assert a["lane"] == "bump"

    clean = _approach(0.0)
    res2 = defense_core.analyze_match(_match(3, {4: clean}))
    (c,) = res2.attempts[4]
    assert c["outcome"] == "success" and not c["blocked"] and c["blockers"] == []
    assert c["contested_s"] == 0 and not c["defender_present"]
    assert c["dur"] < a["dur"] - 2.0


# ----------------------------------------------------------------- (c) hidden hold
def _hidden_target():
    # sits at its barrier for 5 s, vanishes for 10 s, reappears in its own zone
    return _still(25, 5.5, 2.5) + [None] * 50 + _still(100, 3.0, 2.5)


def test_target_hidden_at_its_barrier_with_an_opponent_at_the_exit_is_a_hidden_hold():
    tgt = _hidden_target()
    res = defense_core.analyze_match(_match(4, {4: tgt, 1: _still(len(tgt), 6.0, 2.5)}))
    eps = _gave(res, 1)
    assert len(eps) == 1
    e = eps[0]
    assert e["type"] == "crossing" and e["target"] == 4 and e["hidden"] is True
    assert e["s"] == pytest.approx(10.0, abs=0.5)
    assert res.hold_given[1] == pytest.approx(e["s"])
    assert res.hold_received[4] == pytest.approx(e["s"])

    far = defense_core.analyze_match(_match(5, {4: tgt, 1: _still(len(tgt), 12.0, 2.5)}))
    assert not _gave(far, 1)
    assert far.hold_given.get(1, 0.0) == 0.0 and 4 not in far.hold_received


# ----------------------------------------------------------------- (d) neutral
def test_intruder_on_the_home_side_in_the_neutral_zone_and_never_a_teammate():
    n = 200
    res = defense_core.analyze_match(_match(6, {4: _still(n, 7.5, 4.0), 1: _still(n, 6.8, 4.0)}))
    eps = _gave(res, 1)
    assert eps and all(e["type"] == "neutral" and e["target"] == 4 for e in eps)
    assert sum(e["s"] for e in eps) == pytest.approx(n * DT, abs=1.0)

    same = defense_core.analyze_match(_match(7, {4: _still(n, 7.5, 4.0), 5: _still(n, 6.8, 4.0),
                                                 6: _still(n, 3.0, 4.0)}))
    assert all(not v for v in same.episodes.values())
    assert all(not a["blocked"] for ats in same.attempts.values() for a in ats)


# ----------------------------------------------------------------- (e) the metric
TEAM_KEYS = {
    "team_number", "n_matches", "n_counted", "low_data", "rank", "teleop_tracked_s_per_match",
    "coverage", "def_s_per_match", "crossing_s_per_match", "zone_s_per_match",
    "neutral_s_per_match", "hold_s_per_match", "def_share", "matches_defending", "main_type",
    "blocks", "block_delay_s", "block_stall_rate", "defended_s_per_match",
    "defended_crossing_s_per_match", "defended_zone_s_per_match",
    "defended_neutral_s_per_match", "held_s_per_match", "cross_clean_n", "cross_blocked_n",
    "cross_clean_s", "cross_blocked_s", "cross_delay_s", "matches"}
MATCH_KEYS = {"match_key", "comp_level", "set_number", "match_number", "alliance", "station",
              "teleop_tracked_s", "coverage", "counted", "def_s", "crossing_s", "zone_s",
              "neutral_s", "hold_s", "defended_s", "held_s", "targets", "defended_by",
              "episodes"}


def _event():
    n = 300
    out = []
    for num in (1, 2, 3):
        out.append(_match(10 + num, {
            4: _still(n, 2.0, 4.0), 5: _still(n, 2.0, 0.8),
            1: _still(n, 3.0, 4.0),             # zone defender on 4 for 60 s
            2: _still(n, 7.5, 4.0),             # red, own neutral half, 4.5 m from anyone
            6: _still(n, 8.6, 6.5)}))           # blue, far from everyone; team 3 never seen
    return out


def test_metric_contract_ranking_and_low_data():
    m = DefenseTypes()
    assert registry.get_metric("defense_types") is not None
    out = m.compute(_event(), {**m.default_params})
    assert out["score_key"] == "def_s_per_match"
    assert set(out["teams"]) == {"1", "2", "3", "4", "5", "6"}
    for t in out["teams"].values():
        assert TEAM_KEYS <= set(t)
        for row in t["matches"]:
            assert MATCH_KEYS <= set(row)
    d = out["teams"]["1"]
    assert out["ranking"][0] == "1" and d["rank"] == 1
    assert d["def_s_per_match"] == pytest.approx(60.0, abs=1.5)
    assert d["zone_s_per_match"] == d["def_s_per_match"]
    assert d["main_type"] == "zone" and d["matches_defending"] == 3 and not d["low_data"]
    assert d["def_share"] == pytest.approx(60.0 / d["teleop_tracked_s_per_match"], abs=0.02)
    row = d["matches"][0]
    assert set(row["targets"]) == {"4"}
    assert {e["role"] for e in row["episodes"]} == {"gave"} and row["episodes"][0]["team"] == 4
    t4 = out["teams"]["4"]
    assert t4["defended_zone_s_per_match"] == pytest.approx(60.0, abs=1.5)
    assert set(t4["matches"][0]["defended_by"]) == {"1"}
    assert t4["matches"][0]["episodes"][0]["role"] == "got"
    assert out["teams"]["2"]["main_type"] is None and out["teams"]["2"]["def_s_per_match"] == 0
    # a lineup team with no samples: present, uncounted, unranked
    t3 = out["teams"]["3"]
    assert t3["n_counted"] == 0 and t3["low_data"] and t3["rank"] is None
    assert t3["def_s_per_match"] is None and out["ranking"][-1] == "3"
    es = out["event_summary"]
    assert es["robot_matches"] == 15 and es["defending_robot_matches"] == 3
    assert set(es["seconds_by_type"]) == {"crossing", "zone", "neutral", "hold"}
    assert set(es["crossing"]) == {"clean_n", "blocked_n", "clean_median_s", "blocked_median_s",
                                   "stuck_clean", "stuck_blocked", "paired_delay_s", "paired_teams"}
    for word in ("crossing", "zone", "neutral", "lower bound", "provisional", "Resource"):
        assert word.lower() in out["legend"].lower()
    # low_data honoured
    out2 = m.compute(_event(), {**m.default_params, "min_matches": 4})
    assert out2["teams"]["1"]["low_data"] and out2["teams"]["1"]["rank"] == 1


def test_metric_on_no_matches_and_a_team_without_samples():
    m = DefenseTypes()
    out = m.compute([], {**m.default_params})
    assert out["teams"] == {} and out["ranking"] == []
    md = _match(20, {4: _still(10, 2.0, 4.0)})
    md.teams[5] = TeamMatch(team=5, alliance="blue", station=2, samples=[])
    out = m.compute([md], {**m.default_params})
    assert out["teams"]["5"]["n_counted"] == 0 and out["teams"]["5"]["rank"] is None


# ----------------------------------------------------------------- (f) positions, crossings, where
def test_episodes_carry_mean_absolute_positions_and_none_for_an_unseen_target():
    n = 300
    res = defense_core.analyze_match(_match(30, {4: _still(n, 2.2, 4.2), 1: _still(n, 3.2, 4.2)}))
    (e,) = _gave(res, 1)
    assert e["dxy"] == pytest.approx([3.2, 4.2], abs=0.05)
    assert e["txy"] == pytest.approx([2.2, 4.2], abs=0.05)
    tgt = _hidden_target()
    held = defense_core.analyze_match(_match(31, {4: tgt, 1: _still(len(tgt), 6.0, 2.5)}))
    (h,) = _gave(held, 1)
    assert h["hidden"] and h["txy"] is None
    assert h["dxy"] == pytest.approx([6.0, 2.5], abs=0.05)


def _row(out, team, num=0):
    return out["teams"][str(team)]["matches"][num]


def test_row_episode_positions_are_in_the_row_teams_own_frame():
    n = 300
    md = _match(32, {4: _still(n, 2.2, 4.2), 1: _still(n, 3.2, 4.2)})
    m = DefenseTypes()
    out = m.compute([md], {**m.default_params})
    (blue,) = _row(out, 4)["episodes"]               # blue target: frame = absolute
    assert blue["role"] == "got" and blue["team"] == 1
    assert (blue["x"], blue["y"]) == pytest.approx((2.2, 4.2), abs=0.05)
    assert (blue["ox"], blue["oy"]) == pytest.approx((3.2, 4.2), abs=0.05)
    (red,) = _row(out, 1)["episodes"]                # red defender: rotated into red's frame
    assert red["role"] == "gave" and red["team"] == 4
    assert (red["x"], red["y"]) == pytest.approx((L - 3.2, W - 4.2), abs=0.05)
    assert (red["ox"], red["oy"]) == pytest.approx((L - 2.2, W - 4.2), abs=0.05)
    for v in (red["x"], red["y"], red["ox"], red["oy"]):
        assert v == round(v, 2)

    tgt = _hidden_target()                           # hidden hold: the target's spot is unknown
    out2 = m.compute([_match(33, {4: tgt, 1: _still(len(tgt), 6.0, 2.5)})], {**m.default_params})
    (g,) = _row(out2, 1)["episodes"]
    assert g["hidden"] and g["ox"] is None and g["oy"] is None
    assert (g["x"], g["y"]) == pytest.approx((L - 6.0, W - 2.5), abs=0.05)
    (h,) = _row(out2, 4)["episodes"]
    assert h["x"] is None and h["y"] is None and h["ox"] == pytest.approx(6.0, abs=0.05)


def test_row_crossings_list_the_teams_crossings_home():
    path = _approach(3.0)
    m = DefenseTypes()
    out = m.compute([_match(34, {4: path, 1: _still(len(path), 5.6, 3.0)}),
                     _match(35, {4: _approach(0.0)})], {**m.default_params})
    by_key = {x["match_key"]: x for x in out["teams"]["4"]["matches"]}
    (b,) = by_key["2026tst_qm34"]["crossings"]
    assert set(b) == {"t0", "dur", "outcome", "lane", "blocked", "clean", "stuck", "blockers"}
    assert b["outcome"] == "success" and b["lane"] == "bump"
    assert b["blocked"] is True and b["clean"] is False and b["blockers"] == [1]
    (a,) = defense_core.analyze_match(_match(34, {4: path, 1: _still(len(path), 5.6, 3.0)})
                                      ).attempts[4]
    assert b["t0"] == round(a["t0"], 1) and b["dur"] == round(a["dur"], 1) > 3.0
    assert b["stuck"] == round(a["stuck"], 1)
    (c,) = by_key["2026tst_qm35"]["crossings"]
    assert c["blocked"] is False and c["clean"] is True and c["blockers"] == []
    assert c["dur"] < b["dur"] - 2.0
    assert _row(out, 1)["crossings"] == []          # the defender made no crossing home


def _grid(es, who, kind):
    return {(ix, iy): s for ix, iy, s in es["where"][who][kind]}


def test_where_grids_land_in_the_targets_frame_and_only_count_counted_defenders():
    n = 300
    blue_t = _match(36, {4: _still(n, 2.2, 4.2), 1: _still(n, 3.2, 4.2)})
    red_t = _match(37, {1: _still(n, L - 2.2, W - 4.2), 4: _still(n, L - 3.2, W - 4.2)})
    path = _approach(3.0)
    cross = _match(38, {4: path, 1: _still(len(path), 5.6, 3.3)})
    m = DefenseTypes()
    out = m.compute([blue_t, red_t, cross], {**m.default_params, "min_tracked_s": 10.0})
    es = out["event_summary"]
    w = es["where"]
    assert w["cell_m"] == 0.5 and w["field_m"] == [pytest.approx(L), pytest.approx(W)]
    assert set(w["defender"]) == set(w["target"]) == {"crossing", "zone", "neutral"}
    dz, tz = _grid(es, "defender", "zone"), _grid(es, "target", "zone")
    # both zone matches (blue and red target) land on the same target-frame cells
    assert set(dz) == {(6, 8)} and set(tz) == {(4, 8)}
    assert dz[(6, 8)] == pytest.approx(2 * n * DT, abs=2.0) == es["seconds_by_type"]["zone"]
    dc, tc = _grid(es, "defender", "crossing"), _grid(es, "target", "crossing")
    assert set(dc) == {(11, 6)}
    assert dc[(11, 6)] == pytest.approx(es["seconds_by_type"]["crossing"], abs=0.11)
    top = max(tc, key=tc.get)
    assert top[0] == 12 and AZ <= top[0] * 0.5 <= BF + 1.5
    assert not w["defender"]["neutral"] and not w["target"]["neutral"]
    assert all(s > 0 for g in w.values() if isinstance(g, dict)
               for cells in g.values() for _, _, s in cells)
    assert es["zones"] == {"alliance_zone_x": pytest.approx(AZ), "barrier_far_x": pytest.approx(BF)}
    assert es["clock"] == {"auto_s": 20.0, "teleop_s": 140.0}
    assert m.version == 3

    # an uncounted defender (too little tracking) adds nothing to the grids
    out2 = m.compute([blue_t], {**m.default_params, "min_tracked_s": 100.0})
    assert all(not cells for g in ("defender", "target")
               for cells in out2["event_summary"]["where"][g].values())


def test_an_excluded_team_is_never_a_defender_but_still_stands_on_that_side():
    n = 300
    md = _match(1, {4: _still(n, 2.0, 4.0), 1: _still(n, 3.0, 4.0)})
    assert _gave(defense_core.analyze_match(md), 1)
    res = defense_core.analyze_match(md, exclude={1})
    assert not _gave(res, 1) and res.hold_given[1] == 0.0
    assert res.where[1] == {"defender": {}, "target": {}}
    assert res.side_s[1] == pytest.approx(n * DT, abs=1.0)      # it is still an opponent on that side


def test_metric_leaves_out_a_hand_excluded_robot_match(tmp_path, monkeypatch):
    f = tmp_path / "excl.json"
    f.write_text('{"_about": "note", "2026tst_qm11": {"1": "died on the field"}, "bad": 3}')
    monkeypatch.setattr(defense_types, "EXCLUSIONS_PATH", f)
    assert defense_types.exclusions() == {"2026tst_qm11": {1: "died on the field"}}
    m = DefenseTypes()
    out = m.compute(_event(), {**m.default_params})
    d = out["teams"]["1"]
    assert d["n_counted"] == 2 and d["matches_defending"] == 2
    assert d["def_s_per_match"] == pytest.approx(60.0, abs=1.5)   # the two matches that still count
    row = next(r_ for r_ in d["matches"] if r_["match_key"] == "2026tst_qm11")
    assert row["counted"] is False and row["excluded"] == "died on the field" and not row["episodes"]
    assert all("excluded" not in r_ for r_ in d["matches"] if r_["match_key"] != "2026tst_qm11")
    # the robot it seemed to defend received nothing in that match
    t4 = out["teams"]["4"]
    row4 = next(r_ for r_ in t4["matches"] if r_["match_key"] == "2026tst_qm11")
    assert row4["defended_s"] == 0 and not row4["defended_by"]
    assert t4["defended_zone_s_per_match"] == pytest.approx(40.0, abs=1.5)
    es = out["event_summary"]
    assert es["excluded"] == [{"match_key": "2026tst_qm11", "team": 1, "reason": "died on the field"}]
    assert es["defending_robot_matches"] == 2 and "left out by hand" in out["legend"]
    # no file: nothing is left out
    monkeypatch.setattr(defense_types, "EXCLUSIONS_PATH", tmp_path / "missing.json")
    out = m.compute(_event(), {**m.default_params})
    assert out["event_summary"]["excluded"] == [] and out["teams"]["1"]["n_counted"] == 3
