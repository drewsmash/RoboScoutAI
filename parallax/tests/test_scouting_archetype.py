"""Robot archetypes metric (web/scouting/metrics/archetype.py) on synthetic matches."""
from __future__ import annotations

import json

import pytest

from web.scouting import registry
from web.scouting.metrics import archetype
from web.scouting.metrics.archetype import (Archetype, combine, image_class, known_shooters, shooter_type,
                                            trench_class)
from web.scouting.model import MatchData, Sample, TeamMatch

TRENCH, BUMP, CONFLICT, IMAGE_ONLY, TRENCH_ONLY, NOTHING = 101, 102, 103, 104, 105, 106
P = {**Archetype.default_params, "height_reference_stretch": True}   # the stretch is off by default; these tests exercise it


@pytest.fixture(autouse=True)
def _no_scout_labels(tmp_path, monkeypatch):
    """Synthetic events run without the real scout labels unless a test sets its own."""
    monkeypatch.setattr(archetype, "KNOWN_SHOOTERS_PATH", tmp_path / "no_labels.json")
    monkeypatch.setattr(archetype, "KNOWN_HEIGHTS_PATH", tmp_path / "no_heights.json")


def _labels(tmp_path, monkeypatch, drum=(), turret=()):
    f = tmp_path / "known_shooters.json"
    f.write_text(json.dumps({"2026": {"drum": list(drum), "turret": list(turret), "source": "test"}}))
    monkeypatch.setattr(archetype, "KNOWN_SHOOTERS_PATH", f)


def _sample(t, x, y):
    return Sample(frame_num=int(t * 30), t_match=t, period="teleop", remaining=0.0,
                  x=x, y=y, ax=x, ay=y, dt=0.2)


def _laps(y, n, t0=30.0):
    """``n`` crossings of the blue barrier at lateral position ``y`` (back and forth)."""
    out, t = [], t0
    for i in range(n):
        xs = [2.5 + 0.4 * k for k in range(12)]
        for x in (xs if i % 2 == 0 else xs[::-1]):
            out.append(_sample(t, x, y))
            t += 0.2
        t += 1.0
    return out


def _match(n: int, samples: dict, heights: dict, bt: dict) -> MatchData:
    md = MatchData(event_key="2026tst", match_key=f"2026tst_qm{n}", comp_level="qm", match_number=n,
                   set_number=1, year=2026, replay_id=f"r{n}", replay_created_at=None,
                   legacy_labels=False,
                   alliances={"blue": [TRENCH, BUMP, CONFLICT], "red": [IMAGE_ONLY, TRENCH_ONLY, NOTHING]},
                   hub_auto={"blue": 0, "red": 0}, frame_period_s=0.2,
                   fuel_attribution={"point_attribution": {"robots": {}}, "ball_tracking": bt},
                   robot_height=heights)
    for team, s in samples.items():
        md.teams[team] = TeamMatch(team=team, alliance="blue", station=1, samples=s)
    return md


def _event(n_matches=3):
    out = []
    for n in range(1, n_matches + 1):
        samples = {TRENCH: _laps(0.6, 2) + _laps(2.5, 2, t0=60.0),       # 2 trench + 2 bump per match
                   BUMP: _laps(2.5, 3) + _laps(5.5, 3, t0=60.0),         # 6 bump per match
                   CONFLICT: _laps(0.6, 2),
                   TRENCH_ONLY: _laps(7.5, 2)}               # y 7.5: the far trench
        heights = {TRENCH: [0.54] * 60, BUMP: [0.68] * 60, CONFLICT: [0.70] * 60,
                   IMAGE_ONLY: [0.50] * 60}
        bt = {"peak_windows_by_robot": {str(TRENCH): [25, 24], str(BUMP): [15, 15],
                                        str(CONFLICT): [12, 12], str(IMAGE_ONLY): [15, 15],
                                        str(TRENCH_ONLY): [30, 30]},
              "burst_windows_by_robot": {str(TRENCH): [6, 5], "R2": [9]},
              "stream_width_by_robot": {str(BUMP): [[0.9, 6]] * 5, str(CONFLICT): [[0.5, 5]] * 5,
                                        str(IMAGE_ONLY): [[0.68, 5]] * 5, str(TRENCH_ONLY): [[0.4, 4]] * 3}}
        out.append(_match(n, samples, heights, bt))
    return out


def test_rules():
    assert trench_class(20, 0, 0, P) == "bump" and trench_class(20, 1, 1, P) == "bump"
    assert trench_class(14, 0, 0, P) == "unknown"
    assert trench_class(10, 4, 3, P) == "trench" and trench_class(10, 4, 2, P) == "unknown"
    assert trench_class(50, 4, 3, P) == "unknown"          # share 0.08: neither
    c = 0.56515
    assert image_class(0.58, c, P) == "fits" and image_class(0.64, c, P) == "tall"
    assert image_class(0.59, c, P) == "unknown"            # 23 in robots are not called on image alone
    assert image_class(0.61, c, P) == "unknown" and image_class(None, c, P) == "unknown"
    assert combine("trench", "fits") == ("trench", "both", True)
    assert combine("bump", "tall") == ("bump", "both", True)
    assert combine("trench", "tall") == ("trench", "trench", False)     # trench use proves it fits
    assert combine("bump", "fits") == ("bump", "trench", False)         # short, but plays over the bump
    assert combine("unknown", "tall") == ("bump", "image", None)
    assert combine("unknown", "fits") == ("trench", "image", None)
    assert combine("bump", "unknown") == ("bump", "trench", None)
    assert combine("unknown", "unknown") == ("unknown", None, None)
    # shooter: (computed_type, lean) from side_by_side_rel and peak_rel
    assert shooter_type(1.20, 1.0, P) == ("drum", "drum")              # side by side AND fast enough
    assert shooter_type(2.0, 1.5, P) == ("drum", "drum")
    assert shooter_type(2.0, 0.9, P) == (None, "drum")                 # slow: verify
    assert shooter_type(2.0, None, P) == (None, "drum")                # no peak reference: verify
    assert shooter_type(0.65, None, P) == ("turret", "turret")
    assert shooter_type(0.3, 2.0, P) == ("turret", "turret")
    assert shooter_type(0.70, 1.0, P) == (None, "turret")
    assert shooter_type(1.0, 1.0, P) == (None, "drum") and shooter_type(1.19, 3.0, P) == (None, "drum")
    assert shooter_type(None, 2.0, P) == (None, None)


def test_metric_end_to_end():
    res = Archetype().compute(_event(), dict(P))
    T = res["teams"]
    assert set(T) == {str(t) for t in (TRENCH, BUMP, CONFLICT, IMAGE_ONLY, TRENCH_ONLY, NOTHING)}
    a = T[str(TRENCH)]
    assert a["matches"] == 3 and a["n_counted"] == 3 and a["team_number"] == TRENCH
    assert a["rank"] is None and a["low_data"] is False
    tr = a["height"]["trench"]
    assert (tr["class"], tr["crossings"], tr["trench_crossings"], tr["bump_crossings"],
            tr["other_crossings"], tr["matches_with_trench"]) == ("trench", 12, 6, 6, 0, 3)
    assert tr["trench_share"] == 0.5
    im = a["height"]["image"]
    assert im["class"] == "fits" and im["height_m"] == 0.54 and im["n"] == 180 and im["matches"] == 3
    assert im["height_in"] == pytest.approx(0.54 / 0.0254, abs=0.05)
    assert (a["height"]["class"], a["height"]["source"], a["height"]["agree"]) == ("trench", "both", True)
    # no side-by-side share -> verify, whatever the rate (only 5 teams with a peak: no peak_rel)
    assert a["shooter"] == {"type": None, "basis": None, "computed_type": None, "lean": None,
                            "confidence": "verify", "needs_verification": True, "peak_rel": None,
                            "scout_label": None, "scout_agrees": None,
                            "provisional": True, "side_by_side_share": None, "side_by_side_rel": None,
                            "side_by_side_n": 0, "peak_fire_rate_bps": 24,
                            "burst_balls_025s": 5, "stream_width_bd": None, "stream_width_rel": None,
                            "stream_chunks": 0}

    b = T[str(BUMP)]
    assert b["height"]["trench"]["class"] == "bump" and b["height"]["trench"]["crossings"] == 18
    assert b["height"]["image"]["class"] == "tall"
    assert (b["height"]["class"], b["height"]["source"]) == ("bump", "both")
    # only 3 teams have a width (< 8): no relative width
    assert b["shooter"]["type"] is None and b["shooter"]["stream_width_bd"] == 0.9
    assert b["shooter"]["basis"] is None and b["shooter"]["stream_width_rel"] is None
    assert b["shooter"]["stream_chunks"] == 15 and b["shooter"]["burst_balls_025s"] is None

    c = T[str(CONFLICT)]
    assert c["height"]["trench"]["class"] == "trench" and c["height"]["image"]["class"] == "tall"
    assert (c["height"]["class"], c["height"]["source"], c["height"]["agree"]) == ("trench", "trench", False)
    assert c["low_data"] is False
    assert (c["shooter"]["type"], c["shooter"]["basis"]) == (None, None)

    i = T[str(IMAGE_ONLY)]
    assert (i["height"]["class"], i["height"]["source"], i["height"]["agree"]) == ("trench", "image", None)
    assert i["height"]["trench"]["crossings"] == 0 and i["height"]["trench"]["trench_share"] is None
    assert (i["shooter"]["type"], i["shooter"]["basis"]) == (None, None)   # peak 15, width 0.68
    assert i["shooter"]["stream_width_bd"] == 0.68

    o = T[str(TRENCH_ONLY)]
    assert (o["height"]["class"], o["height"]["source"], o["height"]["agree"]) == ("trench", "trench", None)
    assert o["height"]["image"]["height_m"] is None and o["height"]["image"]["n"] == 0
    assert o["shooter"]["type"] is None and o["shooter"]["stream_width_bd"] is None   # 9 chunks < 15
    assert o["shooter"]["peak_fire_rate_bps"] == 30

    z = T[str(NOTHING)]
    assert z["low_data"] is True and z["matches"] == 3
    assert (z["height"]["class"], z["height"]["source"], z["height"]["agree"]) == ("unknown", None, None)
    assert z["shooter"]["type"] is None and z["shooter"]["peak_fire_rate_bps"] is None
    assert z["shooter"]["basis"] is None and z["shooter"]["provisional"] is True

    es = res["event_summary"]
    assert es["height_class"] == {"trench": 4, "bump": 1, "unknown": 1}
    assert es["shooter_type"] == {"drum": 0, "turret": 0, "unknown": 6}
    assert es["shooter_basis"] == {"side_by_side": 0, "none": 6}
    assert es["shooter_label_disagreements"] == []
    assert es["shooter_confidence"] == {"confident": 0, "verify": 6}
    assert es["shooter_verify_teams"] == sorted([TRENCH, BUMP, CONFLICT, IMAGE_ONLY, TRENCH_ONLY, NOTHING])
    assert res["stream_calibration"] == {"relative": False, "median_bd": 0.68, "teams": 3}
    assert res["side_calibration"] == {"relative": False, "median_share": None, "teams": 0,
                                       "peak_reference_bps": None, "peak_reference_teams": 5}
    assert es["height_conflicts"] == [CONFLICT]
    assert res["trench_clearance_m"] == pytest.approx(0.5652, abs=1e-4)
    assert res["params"]["height_quantile"] == 25
    assert "side by side" in res["legend"] and "TRENCH" in res["legend"]
    assert "verify = not clear enough" in res["legend"]
    # 3 trench-use teams with an image height < 8: raw heights, unanchored
    assert res["height_calibration"] == {"anchored": False, "offset_m": 0.0, "reference_teams": 2,
                                         "reference_median_raw_m": 0.62, "stretch": 1.0,
                                         "stretch_source": "off", "stretch_references": [],
                                         "estimate_stretch": None, "estimate_references": []}
    assert im["anchored_height_m"] == 0.54
    assert a["height"]["image"]["raw_height_m"] == 0.54 and "unanchored" in res["legend"]


def test_image_needs_enough_obs_and_matches():
    res = Archetype().compute(_event(1), dict(P))            # 60 obs in one match
    im = res["teams"][str(TRENCH)]["height"]["image"]
    assert im["class"] == "unknown" and im["height_m"] is None and im["n"] == 60 and im["matches"] == 1
    res = Archetype().compute(_event(2), {**P, "height_min_obs": 100})
    assert res["teams"][str(TRENCH)]["height"]["image"]["class"] == "fits"


def test_missing_inputs_never_raise():
    md = _match(1, {}, None, {})
    md.fuel_attribution = None
    res = Archetype().compute([md], dict(P))
    t = res["teams"][str(TRENCH)]
    assert t["height"]["class"] == "unknown" and t["shooter"]["type"] is None and t["low_data"]
    assert Archetype().compute([], dict(P))["teams"] == {}


def test_registry_and_years():
    m = registry.get_metric("archetype")
    assert isinstance(m, Archetype) and m.title == "Robot archetypes"
    assert m.applies_to(2026) and not m.applies_to(2025)
    assert m in registry.available_metrics(2026) and m not in registry.available_metrics(2025)
    assert set(m.param_bounds) == {k for k, v in m.default_params.items() if not isinstance(v, bool)}
    assert registry.merged_params(m, {"height_quantile": "30"})["height_quantile"] == 30
    with pytest.raises(ValueError):
        registry.merged_params(m, {"height_quantile": 150})


def _anchor_event(bias=0.08, n_trench=8):
    """``n_trench`` trench-use teams (true 0.50-0.57 m) + one tall team (true 0.69 m),
    every raw image height biased by ``bias``."""
    trench_teams = list(range(201, 201 + n_trench))
    tall = 299
    out = []
    for n in range(1, 4):
        md = _match(n, {}, {}, {})
        md.alliances = {"blue": trench_teams[:3], "red": trench_teams[3:6]}
        for i, t in enumerate(trench_teams):
            md.teams[t] = TeamMatch(team=t, alliance="blue", station=1,
                                    samples=_laps(0.6, 2) + _laps(2.5, 2, t0=60.0))
            md.robot_height[t] = [0.50 + 0.01 * i + bias] * 60
        md.robot_height[tall] = [0.69 + bias] * 60
        md.teams[tall] = TeamMatch(team=tall, alliance="red", station=1, samples=[])
        out.append(md)
    return out, trench_teams, tall


def test_heights_anchored_to_the_events_trench_bots():
    ms, trench_teams, tall = _anchor_event()
    res = Archetype().compute(ms, dict(P))
    hc = res["height_calibration"]
    ref_raw = 0.50 + 0.035 + 0.08                      # median of 0.58..0.65
    assert hc["anchored"] is True and hc["reference_teams"] == 8
    assert hc["reference_median_raw_m"] == pytest.approx(ref_raw, abs=1e-4)
    clearance = res["trench_clearance_m"]
    assert hc["offset_m"] == pytest.approx(clearance - 0.025 - ref_raw, abs=1e-4)
    assert hc["offset_m"] == pytest.approx(-0.075, abs=0.002)
    T = res["teams"]
    im = T[str(tall)]["height"]["image"]
    assert im["raw_height_m"] == pytest.approx(0.77)
    assert im["anchored_height_m"] == pytest.approx(0.69 + 0.005, abs=0.003) and im["class"] == "tall"
    # displayed height: the part above the nominal trench robot stretched by the default 1.5
    nominal = clearance - 0.025
    assert hc["stretch"] == 1.5 and hc["stretch_source"] == "default" and hc["stretch_references"] == []
    assert im["height_m"] == pytest.approx(nominal + 1.5 * (im["anchored_height_m"] - nominal), abs=2e-3)
    assert im["p50_m"] == im["anchored_height_m"]
    assert im["height_in"] == pytest.approx(im["height_m"] / 0.0254, abs=0.05)
    assert (T[str(tall)]["height"]["class"], T[str(tall)]["height"]["source"]) == ("bump", "image")
    assert T[str(tall)]["height"]["agree"] is None and res["event_summary"]["height_conflicts"] == []
    for t in trench_teams:
        h = T[str(t)]["height"]
        assert h["image"]["class"] == "fits" and (h["class"], h["source"], h["agree"]) == ("trench", "both", True)
        assert h["image"]["anchored_height_m"] == pytest.approx(h["image"]["raw_height_m"] + hc["offset_m"],
                                                                abs=1e-3)
    assert "shifted per event" in res["legend"]
    # unanchored, the same raw heights (0.58..0.65) push most trench users out of "fits"
    raw = Archetype().compute(ms, {**P, "height_event_anchor": False})
    assert raw["height_calibration"]["anchored"] is False and raw["height_calibration"]["offset_m"] == 0.0
    assert raw["height_calibration"]["reference_teams"] == 8
    assert raw["teams"][str(tall)]["height"]["image"]["height_m"] == pytest.approx(0.77)    # not anchored: no stretch
    assert raw["height_calibration"]["stretch_source"] == "off"
    classes = [raw["teams"][str(t)]["height"]["image"]["class"] for t in trench_teams]
    assert classes == ["fits", "unknown", "unknown", "unknown", "unknown", "unknown", "tall", "tall"]
    assert raw["event_summary"]["height_conflicts"] == trench_teams[-2:]
    for t in trench_teams[-2:]:                 # measured tall, but trench use decides
        h = raw["teams"][str(t)]["height"]
        assert (h["class"], h["source"], h["agree"]) == ("trench", "trench", False)
    assert raw["event_summary"]["height_class"]["trench"] == 8
    assert "turned off" in raw["legend"]


def test_too_few_reference_teams_leaves_heights_raw():
    ms, trench_teams, tall = _anchor_event(n_trench=7)
    res = Archetype().compute(ms, dict(P))
    hc = res["height_calibration"]
    assert hc["anchored"] is False and hc["offset_m"] == 0.0 and hc["reference_teams"] == 7
    assert res["teams"][str(tall)]["height"]["image"]["height_m"] == pytest.approx(0.77)
    assert "unanchored" in res["legend"]
    assert Archetype().compute(ms, {**P, "height_ref_min_teams": 7})["height_calibration"]["anchored"]


def _stream_event(scale=1.0, n_ref=8):
    """``n_ref`` filler teams with widths around 0.65 and three teams of wide /
    narrow / typical width, every width multiplied by ``scale``."""
    fill = {300 + i: 0.55 + 0.03 * i for i in range(n_ref)}         # median 0.655 for 8
    band = {401: 0.80, 402: 0.55, 403: 0.66}
    widths = {**fill, **band}
    out = []
    for n in range(1, 4):
        bt = {"stream_width_by_robot": {str(t): [[round(w * scale, 4), 5]] * 5 for t, w in widths.items()}}
        md = _match(n, {}, {}, bt)
        md.alliances = {"blue": list(fill)[:3], "red": list(band)}
        for t in widths:
            md.teams[t] = TeamMatch(team=t, alliance="blue", station=1, samples=[])
        out.append(md)
    return out


def test_stream_width_is_descriptive_and_relative():
    res = Archetype().compute(_stream_event(), dict(P))
    sc = res["stream_calibration"]
    assert sc["relative"] is True and sc["teams"] == 11
    T = res["teams"]
    assert T["401"]["shooter"]["stream_width_rel"] == pytest.approx(0.80 / sc["median_bd"], abs=1e-3)
    assert all(t["shooter"]["type"] is None for t in T.values())          # widths never decide
    b = Archetype().compute(_stream_event(1.3), dict(P))
    assert {k: t["shooter"]["stream_width_rel"] for k, t in b["teams"].items()} == \
        {k: t["shooter"]["stream_width_rel"] for k, t in T.items()}
    small = Archetype().compute(_stream_event(n_ref=4), dict(P))
    assert small["stream_calibration"]["relative"] is False
    assert all(t["shooter"]["stream_width_rel"] is None for t in small["teams"].values())


FAST_DRUM, SLOW_DRUM, TURRETY, LEAN_T, MIDDLE, NO_SIDE = 501, 502, 503, 504, 505, 506


def _side_event(n_ref=8, n_per_match=60, peaks=True):
    """``n_ref`` filler teams (side-by-side shares 0.20..0.27, peak 12) plus a
    fast and a slow side-by-side team, a clear single-file team, a mildly
    single-file team, a middling team and one with a peak but no side data."""
    share = {**{600 + i: 0.20 + 0.01 * i for i in range(n_ref)},
             FAST_DRUM: 0.40, SLOW_DRUM: 0.40, TURRETY: 0.10, LEAN_T: 0.16, MIDDLE: 0.22}
    peak = {**{t: 12 for t in share}, FAST_DRUM: 20, SLOW_DRUM: 8, NO_SIDE: 15}
    out = []
    for n in range(1, 4):
        bt = {"side_by_side_by_robot": {str(t): {"beside": round(s * n_per_match), "n": n_per_match,
                                                 "share": s} for t, s in share.items()}}
        if peaks:
            bt["peak_windows_by_robot"] = {str(t): [v, v] for t, v in peak.items()}
        md = _match(n, {}, {}, bt)
        md.alliances = {"blue": [], "red": []}
        for t in peak:
            md.teams[t] = TeamMatch(team=t, alliance="blue", station=1, samples=[])
        out.append(md)
    return out


def test_shooter_confidence_tiers():
    res = Archetype().compute(_side_event(), dict(P))
    sc = res["side_calibration"]
    assert sc["relative"] is True and sc["teams"] == 13
    assert sc["peak_reference_bps"] == 12 and sc["peak_reference_teams"] == 14
    T = res["teams"]
    f, sl, tu, lt, m, ns = (T[str(k)]["shooter"] for k in (FAST_DRUM, SLOW_DRUM, TURRETY, LEAN_T, MIDDLE, NO_SIDE))
    assert f["side_by_side_n"] == 180 and f["side_by_side_share"] == pytest.approx(0.4, abs=0.01)
    assert f["side_by_side_rel"] == pytest.approx(f["side_by_side_share"] / sc["median_share"], abs=1e-3)
    assert f["peak_rel"] == pytest.approx(20 / 12, abs=1e-3) and sl["peak_rel"] == pytest.approx(8 / 12, abs=1e-3)
    assert (f["type"], f["basis"], f["computed_type"], f["lean"], f["confidence"], f["needs_verification"]) == \
        ("drum", "side_by_side", "drum", "drum", "confident", False)
    assert (sl["type"], sl["basis"], sl["computed_type"], sl["lean"], sl["confidence"], sl["needs_verification"]) == \
        (None, None, None, "drum", "verify", True)                          # slow side-by-side: verify
    assert tu["side_by_side_rel"] <= 0.65
    assert (tu["type"], tu["computed_type"], tu["lean"], tu["confidence"]) == ("turret", "turret", "turret", "confident")
    assert 0.65 < lt["side_by_side_rel"] < 1.0
    assert (lt["computed_type"], lt["lean"], lt["confidence"]) == (None, "turret", "verify")
    assert (m["computed_type"], m["confidence"]) == (None, "verify")
    assert (ns["side_by_side_rel"], ns["computed_type"], ns["lean"], ns["confidence"]) == (None, None, None, "verify")
    es = res["event_summary"]
    conf = es["shooter_confidence"]
    assert conf == {"confident": 2, "verify": len(T) - 2}
    assert sum(conf.values()) == len(T) and len(es["shooter_verify_teams"]) == conf["verify"]
    assert SLOW_DRUM in es["shooter_verify_teams"] and FAST_DRUM not in es["shooter_verify_teams"]
    assert es["shooter_basis"]["side_by_side"] == 2 and es["shooter_type"] == {"drum": 1, "turret": 1,
                                                                             "unknown": len(T) - 2}


def test_side_by_side_needs_enough_balls_and_teams():
    res = Archetype().compute(_side_event(n_per_match=40), dict(P))    # 120 balls < 150
    assert res["side_calibration"]["teams"] == 0
    assert all(t["shooter"]["side_by_side_share"] is None and t["shooter"]["confidence"] == "verify"
               for t in res["teams"].values())
    res = Archetype().compute(_side_event(n_ref=2), dict(P))           # 7 teams with a share < 8
    sc = res["side_calibration"]
    assert sc["relative"] is False and sc["teams"] == 7 and sc["median_share"] is not None
    d = res["teams"][str(FAST_DRUM)]["shooter"]
    assert d["side_by_side_share"] is not None and d["side_by_side_rel"] is None and d["type"] is None
    assert Archetype().compute(_side_event(n_ref=2), {**P, "side_ref_min_teams": 7})["side_calibration"]["relative"]


def test_too_few_peaks_means_no_confident_drum():
    ms = _side_event()
    for md in ms:                                    # only 3 teams keep a peak (< 8): no peak_rel
        pw = md.fuel_attribution["ball_tracking"]["peak_windows_by_robot"]
        for k in list(pw):
            if k not in (str(FAST_DRUM), str(SLOW_DRUM), str(NO_SIDE)):
                del pw[k]
    res = Archetype().compute(ms, dict(P))
    sc = res["side_calibration"]
    assert sc["peak_reference_bps"] is None and sc["peak_reference_teams"] == 3
    f = res["teams"][str(FAST_DRUM)]["shooter"]
    assert f["peak_rel"] is None and (f["computed_type"], f["lean"], f["confidence"]) == (None, "drum", "verify")
    assert res["teams"][str(TURRETY)]["shooter"]["confidence"] == "confident"    # turrets need no peak
    assert Archetype().compute(_side_event(peaks=False), dict(P))["side_calibration"]["peak_reference_teams"] == 0


def test_scout_labels_are_ground_truth_only(tmp_path, monkeypatch):
    plain = Archetype().compute(_side_event(), dict(P))
    _labels(tmp_path, monkeypatch, drum=[TURRETY, MIDDLE, FAST_DRUM], turret=[600])
    res = Archetype().compute(_side_event(), dict(P))
    T = res["teams"]
    for k, tm in T.items():                      # a label never changes the call
        a, b = tm["shooter"], plain["teams"][k]["shooter"]
        assert (a["type"], a["computed_type"], a["confidence"], a["basis"]) == \
            (b["type"], b["computed_type"], b["confidence"], b["basis"])
    t = T[str(TURRETY)]["shooter"]               # rule says turret, scout says drum
    assert (t["type"], t["basis"], t["confidence"], t["scout_label"], t["scout_agrees"]) == \
        ("turret", "side_by_side", "confident", "drum", False)
    m = T[str(MIDDLE)]["shooter"]                # rule undecided: stays verify, not a disagreement
    assert (m["type"], m["confidence"], m["needs_verification"], m["scout_label"], m["scout_agrees"]) == \
        (None, "verify", True, "drum", None)
    d = T[str(FAST_DRUM)]["shooter"]             # rule and scout agree
    assert (d["type"], d["confidence"], d["scout_label"], d["scout_agrees"]) == ("drum", "confident", "drum", True)
    f = T["600"]["shooter"]                      # a middling reference team the scout calls a turret
    assert (f["type"], f["confidence"], f["scout_label"], f["scout_agrees"]) == (None, "verify", "turret", None)
    es = res["event_summary"]
    assert es["shooter_label_disagreements"] == [TURRETY]
    assert es["shooter_scout_check"] == {"labelled": 4, "right": 1, "wrong": 1, "verify": 2}
    assert es["shooter_confidence"] == plain["event_summary"]["shooter_confidence"]
    assert set(es["shooter_confidence"]) == {"confident", "verify"}
    assert MIDDLE in es["shooter_verify_teams"]
    assert plain["event_summary"]["shooter_scout_check"] == {"labelled": 0, "right": 0, "wrong": 0, "verify": 0}


def test_labels_file_missing_or_invalid(tmp_path):
    assert known_shooters(2026, tmp_path / "absent.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert known_shooters(2026, bad) == {}
    lst = tmp_path / "list.json"
    lst.write_text("[1, 2]")
    assert known_shooters(2026, lst) == {}
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"2026": {"drum": [254, "3128"], "turret": [987], "source": "x"}}))
    assert known_shooters(2026, ok) == {254: "drum", 3128: "drum", 987: "turret"}
    assert known_shooters(2025, ok) == {}


def test_shipped_labels_file():
    labels = known_shooters(2026, archetype.Path(archetype.__file__).resolve().parents[1] / "known_shooters.json")
    assert {t for t, k in labels.items() if k == "drum"} == {254, 3128, 166, 1024, 1477, 1714, 8613}
    assert {t for t, k in labels.items() if k == "turret"} == {987, 1987, 59, 125, 294, 302}


# ------------------------------------------------------- reference-robot stretch
def _heights(tmp_path, monkeypatch, doc):
    """Each call gets its own file: the metric reads a labels file once per path."""
    f = tmp_path / f"known_heights_{len(list(tmp_path.glob('known_heights_*')))}.json"
    f.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    monkeypatch.setattr(archetype, "KNOWN_HEIGHTS_PATH", f)


def _ref_event(ref_raw=0.69, ref_team=299):
    ms, trench_teams, tall = _anchor_event(bias=0.0)
    for md in ms:
        md.robot_height[tall] = [ref_raw] * 60
    return ms, trench_teams, tall


def test_stretch_from_a_reference_robot(tmp_path, monkeypatch):
    ms, trench_teams, tall = _ref_event()
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 30.0}, "source": "t"}})
    res = Archetype().compute(ms, dict(P))
    hc = res["height_calibration"]
    nominal = res["trench_clearance_m"] - 0.025
    im = res["teams"][str(tall)]["height"]["image"]
    a = im["anchored_height_m"]
    g = (30 * 0.0254 - nominal) / (a - nominal)
    assert hc["stretch_source"] == "reference" and hc["stretch"] == pytest.approx(g, abs=2e-3)
    (r,) = hc["stretch_references"]
    assert r["team"] == tall and r["true_in"] == 30.0 and r["stretch"] == pytest.approx(g, abs=2e-3)
    assert im["height_in"] == pytest.approx(30.0, abs=0.1)          # the reference reads its true height
    T = res["teams"]
    shown = [(T[str(t)]["height"]["image"]["anchored_height_m"], T[str(t)]["height"]["image"]["height_m"])
             for t in trench_teams + [tall]]
    for anch, disp in shown[:-1]:
        assert disp == anch                                           # trench users: never stretched
    assert im["stretched"] is True
    assert all(T[str(t)]["height"]["image"]["stretched"] is False for t in trench_teams)
    order = sorted(shown)
    assert [d for _, d in order] == sorted(d for _, d in order)        # ordering preserved


def test_stretch_default_clip_and_off(tmp_path, monkeypatch):
    ms, trench_teams, tall = _ref_event()
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {"9999": 30.0}}})     # not at this event
    hc = Archetype().compute(ms, dict(P))["height_calibration"]
    assert (hc["stretch"], hc["stretch_source"]) == (1.5, "default")
    assert Archetype().compute(ms, {**P, "height_stretch_default": 1.2})["height_calibration"]["stretch"] == 1.2
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 60.0}}})  # absurd: clipped
    hc = Archetype().compute(ms, dict(P))["height_calibration"]
    assert hc["stretch"] == 2.5 and hc["stretch_references"][0]["stretch"] > 2.5
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 23.0}}})  # would shrink: clipped to 1
    assert Archetype().compute(ms, dict(P))["height_calibration"]["stretch"] == 1.0
    # a reference that reads barely above the nominal is not used
    ms2, _, tall2 = _ref_event(ref_raw=0.575)
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall2): 30.0}}})
    assert Archetype().compute(ms2, dict(P))["height_calibration"]["stretch_source"] == "default"
    # knob off / not anchored
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 30.0}}})
    off = Archetype().compute(ms, {**P, "height_reference_stretch": False})
    assert (off["height_calibration"]["stretch"], off["height_calibration"]["stretch_source"]) == (1.0, "off")
    im = off["teams"][str(tall)]["height"]["image"]
    assert im["height_m"] == im["anchored_height_m"]
    few = Archetype().compute(ms, {**P, "height_ref_min_teams": 50})
    assert few["height_calibration"]["stretch_source"] == "off"


def test_estimated_reference_gives_a_range_not_a_shift(tmp_path, monkeypatch):
    ms, _, tall = _ref_event()
    base = {**P, "height_reference_stretch": False}
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {}}})
    plain = Archetype().compute(ms, dict(base))
    assert plain["height_calibration"]["estimate_stretch"] is None
    assert all(t["height"]["image"]["height_range_in"] is None for t in plain["teams"].values())
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {}, "estimates_in": {str(tall): 29.0}}})
    res = Archetype().compute(ms, dict(base))
    hc = res["height_calibration"]
    assert hc["stretch_source"] == "off" and hc["estimate_stretch"] > 1.0
    assert hc["estimate_references"][0]["team"] == tall
    for k, tm in res["teams"].items():           # no figure or class moves
        a, b = tm["height"], plain["teams"][k]["height"]
        assert (a["class"], a["image"]["height_m"], a["image"]["height_in"]) == \
            (b["class"], b["image"]["height_m"], b["image"]["height_in"])
    im = res["teams"][str(tall)]["height"]["image"]
    lo, hi = im["height_range_in"]
    assert lo == im["height_in"] and hi == pytest.approx(29.0, abs=0.06)
    for tm in res["teams"].values():             # trench users and short robots keep one figure
        rg = tm["height"]["image"]["height_range_in"]
        if tm["height"]["trench"]["class"] == "trench":
            assert rg is None
        if rg is not None:
            assert rg[1] - rg[0] >= 0.5
    # a measured reference wins: the figure itself is stretched and there is no range
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 29.0}, "estimates_in": {str(tall): 29.0}}})
    meas = Archetype().compute(ms, {**base, "height_reference_stretch": True})
    im = meas["teams"][str(tall)]["height"]["image"]
    assert im["height_range_in"] is None and im["height_in"] == pytest.approx(29.0, abs=0.06)
    off = Archetype().compute(ms, {**base, "height_estimate_range": False})
    assert off["height_calibration"]["estimate_stretch"] is None


def test_stretch_never_changes_the_classes(tmp_path, monkeypatch):
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {"299": 30.0}}})
    for ms in (_ref_event()[0], _anchor_event()[0], _event()):
        on = Archetype().compute(ms, dict(P))
        off = Archetype().compute(ms, {**P, "height_reference_stretch": False})
        key = lambda r: {k: (t["height"]["class"], t["height"]["source"], t["height"]["agree"],
                             t["height"]["image"]["class"], t["height"]["image"]["anchored_height_m"])
                         for k, t in r["teams"].items()}
        assert key(on) == key(off)
        assert on["event_summary"]["height_class"] == off["event_summary"]["height_class"]
        assert on["event_summary"]["height_conflicts"] == off["event_summary"]["height_conflicts"]


def test_known_heights_file(tmp_path):
    assert archetype.known_heights(2026, tmp_path / "absent.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("nope")
    assert archetype.known_heights(2026, bad) == {}
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"2026": {"heights_in": {"3128": 30, "x": 20, "7": "tall"}}}))
    assert archetype.known_heights(2026, ok) == {3128: pytest.approx(0.762)}
    assert archetype.known_heights(2025, ok) == {}
    shipped = archetype.known_heights(2026, archetype.Path(archetype.__file__).resolve().parents[1]
                                      / "known_heights.json")
    assert shipped == {}            # measured heights only; none yet
    est = archetype.known_heights(2026, archetype.Path(archetype.__file__).resolve().parents[1]
                                  / "known_heights.json", key="estimates_in")
    assert est == {3128: pytest.approx(29 * 0.0254)}


def test_trench_users_are_not_stretched(tmp_path, monkeypatch):
    """Same anchored height: the trench user keeps it, the bump robot is stretched."""
    ms, trench_teams, tall = _ref_event()
    USER, BUMPER = 297, 298
    for md in ms:
        md.teams[USER] = TeamMatch(team=USER, alliance="red", station=2,
                                   samples=_laps(0.6, 2) + _laps(2.5, 2, t0=60.0))
        md.teams[BUMPER] = TeamMatch(team=BUMPER, alliance="red", station=3,
                                     samples=_laps(2.5, 3) + _laps(5.5, 3, t0=60.0))
        md.robot_height[USER] = [0.62] * 60
        md.robot_height[BUMPER] = [0.62] * 60
    _heights(tmp_path, monkeypatch, {"2026": {"heights_in": {str(tall): 30.0}}})
    on = Archetype().compute(ms, dict(P))
    off = Archetype().compute(ms, {**P, "height_reference_stretch": False})
    assert on["height_calibration"]["stretch_source"] == "reference"
    u, b = (on["teams"][str(t)]["height"] for t in (USER, BUMPER))
    assert u["trench"]["class"] == "trench" and b["trench"]["class"] == "bump"
    assert u["image"]["anchored_height_m"] == b["image"]["anchored_height_m"]
    nominal = on["trench_clearance_m"] - 0.025
    assert u["image"]["anchored_height_m"] > nominal
    assert u["image"]["height_m"] == u["image"]["anchored_height_m"] and u["image"]["stretched"] is False
    assert b["image"]["height_m"] > b["image"]["anchored_height_m"] and b["image"]["stretched"] is True
    assert off["teams"][str(BUMPER)]["height"]["image"]["stretched"] is False
    for k, t in on["teams"].items():
        o = off["teams"][k]["height"]
        assert (t["height"]["class"], t["height"]["source"], t["height"]["agree"], t["height"]["image"]["class"]) \
            == (o["class"], o["source"], o["agree"], o["image"]["class"])
    assert on["event_summary"]["height_conflicts"] == off["event_summary"]["height_conflicts"]
