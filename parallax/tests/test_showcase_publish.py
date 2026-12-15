"""scripts/publish_showcase.py pure parts: builders on synthetic envelopes, video
sync runs, clock inverse, shots, partner guard, index merge, skip-unchanged writer."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import publish_showcase as P
from showcase.storage import LocalStorage
from web.scouting.clock import MatchClock

PERIODS = [
    {"label": "auto", "start_frame": 420, "end_frame": 1650, "start_seconds": 20,
     "end_seconds": 0, "true_start_frame": 373},
    {"label": "teleop", "start_frame": 1890, "end_frame": 10350, "start_seconds": 140,
     "end_seconds": 0},
]


# ----------------------------------------------------------------- partner guard
@pytest.mark.parametrize("key", ["2026mantasim", "2026mantatru", "2026sonartru", "2026MANTAmix"])
def test_partner_guard_refuses_sim_events(key):
    assert P.partner_blocked(key)
    assert not P.partner_blocked(key, allow_partner_sim=True)


@pytest.mark.parametrize("key", ["2026cur", "2026cabl", "2025hop", "2026man"])
def test_partner_guard_allows_real_events(key):
    assert not P.partner_blocked(key)


def test_main_refuses_partner_event_before_touching_storage(capsys):
    assert P.main(["2026mantasim", "--dest", "local", "--dry-run"]) == 2
    assert "partner" in capsys.readouterr().err
    assert P.main(["--unpublish", "2026sonartru", "--yes"]) == 2


# ----------------------------------------------------------------- sync runs
def test_sync_runs_rle_and_inverse():
    frames = [270, 276, 282, 288, 300, 306, 312, 330, 336]
    step, sync = P.sync_runs(frames)
    assert step == 6
    assert sync == [[0, 270], [4, 300], [7, 330]]
    assert [P.source_frame_at(sync, step, i) for i in range(len(frames))] == frames


def test_sync_runs_single_run_and_empty():
    assert P.sync_runs(list(range(100, 160, 6))) == (6, [[0, 100]])
    assert P.sync_runs([]) == (None, [])
    assert P.sync_runs([42]) == (1, [[0, 42]])


# ----------------------------------------------------------------- clock inverse
def test_match_t_to_frame_inverts_match_clock():
    clock = MatchClock(PERIODS)
    for fn in list(range(373, 1600, 37)) + list(range(1900, 10300, 211)):
        at = clock.at(fn)
        assert at is not None
        assert abs(P.match_t_to_frame(PERIODS, at[1]) - fn) <= 1, fn


def test_match_t_to_frame_auto_and_teleop_anchors():
    assert P.match_t_to_frame(PERIODS, 0.0) == 373                 # true start
    # teleop has no true start: start_frame - 1 s lead
    fps = (10350 - 1890) / 140
    assert P.match_t_to_frame(PERIODS, 20.0) == 373 + round(20 * (1650 - 420) / 20)
    assert P.match_t_to_frame(PERIODS, 20.5) == round(1890 + (0.5 - 1.0) * fps)
    assert P.match_t_to_frame([], 5.0) is None


# ----------------------------------------------------------------- shots
def test_build_shots_maps_slots_and_teams():
    f_r2 = P.match_t_to_frame(PERIODS, 5.0)
    labels = {f_r2 + 6: (("R2", 254), ("B1", 3128)), f_r2 + 12: (("R2", 254),),
              f_r2 + 600: (("R3", 1678),)}
    volleys = [
        {"robot": "R2", "alliance": "red", "action": "shooting", "t_start": 5.0, "t_end": 6.0,
         "mean_pos": [13.471, 6.7712], "target": [12.0, 4.03], "balls_counted": 14},
        {"robot": "3128", "alliance": "blue", "action": "passing", "t_start": 30.0, "t_end": 31.0,
         "mean_pos": [8.0, 2.0], "target": [3.0, 2.0], "balls_counted": 2},
        {"robot": "B3", "alliance": "blue", "action": "shooting", "t_start": 40.0, "t_end": 41.0},
        {"robot": "R1", "alliance": "red", "action": "intake", "t_start": 2.0, "t_end": 3.0},
    ]
    shots = P.build_shots(volleys, PERIODS, labels, 60.0)
    assert len(shots) == 3
    s0 = shots[0]
    assert s0 == {"team_number": 254, "alliance": "red", "kind": "shot",
                  "start_frame": f_r2, "end_frame": P.match_t_to_frame(PERIODS, 6.0),
                  "balls": 14, "pos": [13.47, 6.77], "target": [12.0, 4.03]}
    assert shots[1]["team_number"] == 3128 and shots[1]["kind"] == "pass"
    assert shots[2]["team_number"] is None and shots[2]["balls"] is None    # unlabelled slot
    assert P.build_shots(None, PERIODS, {}, 60.0) is None
    assert P.build_shots([], PERIODS, {}, 60.0) == []


def test_slot_team_nearest_within_window():
    labels = {100: (("R1", 1),), 400: (("R1", 2),)}
    assert P.slot_team(labels, "R1", 200, 210, 120) == 1          # 90 frames before
    assert P.slot_team(labels, "R1", 200, 210, 60) is None
    assert P.slot_team(labels, "R1", 390, 410, 60) == 2           # inside the volley


# ----------------------------------------------------------------- helpers
def test_labels_and_selection():
    assert P.match_label("qm", 1, 8, 2026) == "Qual 8"
    assert P.match_label("sf", 11, 1, 2026) == "Playoff 11"
    assert P.match_label("f", 1, 2, 2026) == "Final 2"
    assert P.match_label("sf", 2, 1, 2019) == "Semifinal 2-1"
    keys = ["2026cur_qm8", "2026cur_f1m1", "2026cur_qm9"]
    assert P.resolve_video_selection("none", "2026cur", keys) == set()
    assert P.resolve_video_selection("all", "2026cur", keys) == set(keys)
    assert P.resolve_video_selection("qm8, 2026cur_f1m1", "2026cur", keys) == {
        "2026cur_qm8", "2026cur_f1m1"}
    with pytest.raises(ValueError):
        P.resolve_video_selection("qm99", "2026cur", keys)


def test_norm_cells_and_bins():
    assert P.norm_cells([[0, 0, 2.0], [1, 1, 8.0], [2, 2, 0.0]]) == [[0, 0, 0.25], [1, 1, 1.0]]
    assert P.norm_cells([]) == [] and P.norm_cells(None) == []
    assert P.dist_bin_edges(["0–1m", "1–2m", "7m+"]) == [0, 1, 7]
    assert P.r(float("nan")) is None and P.r(None) is None and P.r(1.23456) == 1.23


# ----------------------------------------------------------------- event / team bundles
def _envs():
    def team(n, **kw):
        return {"team_number": n, "low_data": kw.pop("low", False), **kw}
    return {
        "movement": {"teams": {
            "254": team(254, coverage=0.74, avg_speed_mps=1.2111, max_sustained_mps=3.3,
                        moving_frac=0.58, matches=[{"match_key": "e_qm1", "tracked_s": 126.14,
                                                    "avg_speed_mps": 1.3}]),
            "1678": team(1678, coverage=0.6, avg_speed_mps=1.5, moving_frac=0.6,
                         max_sustained_mps=3.0, matches=[]),
            "9999": team(9999, low=True, avg_speed_mps=9.0, matches=[])}},
        "cycles": {"teams": {"254": team(254, cycles_per_min=2.3, matches=[
            {"match_key": "e_qm1", "cycles_teleop": 4, "cycles_auto": 1}])}},
        "shooting_passing": {
            "grid": {"cell_m": 0.5, "nx": 34, "ny": 17, "field_m": [16.5, 8.0]},
            "hub_pos_alliance": [4.62, 4.03], "dist_bins_m": ["0–1m", "1–2m"],
            "event_summary": {"shoot_cells": [[1, 1, 4.0], [2, 2, 2.0]], "pass_cells": []},
            "teams": {"254": team(254, total_points_per_match=266.0, peak_fire_rate_bps=37.0,
                                  shots_counted_per_match=210.5, role_profile="scorer",
                                  shoot_cells=[[1, 1, 3.0]], pass_cells=[],
                                  shoot_dist_hist=[1, 2],
                                  matches=[{"match_key": "e_qm1", "total_points": 135.14,
                                            "shots_counted": 128}]),
                      "1678": team(1678, total_points_per_match=100.0, peak_fire_rate_bps=12.0,
                                   matches=[{"match_key": "e_qm1", "shots_counted": 40}])}},
        "auto_paths": {"teams": {"254": {"matches": [
            {"match_key": "e_qm1", "cluster": 0, "points": [[0.0, 1.234, 2.345]]},
            {"match_key": "e_qm2", "cluster": None, "points": []}],
            "clusters": [{"id": 1, "count": 1}, {"id": 0, "count": 4}]}}},
        "shift_heatmap": {"grid": {"cell_m": 0.5, "nx": 34, "ny": 17},
                          "teams": {"254": {"by_station": {"all": {
                              "auto": {"cells": [[1, 2, 0.5]]}, "active": {"cells": []}}}}}},
    }


def _md(key, level, s, n, red, blue):
    return SimpleNamespace(match_key=key, comp_level=level, set_number=s, match_number=n,
                           alliances={"red": red, "blue": blue}, youtube_key="yt" + key,
                           labelled_s={"auto": 30.0, "teleop": 60.0},
                           tracked_s={"auto": 40.0, "teleop": 80.0})


def _event(envs=None):
    envs = envs or _envs()
    mds = [_md("e_f1m1", "f", 1, 1, [254, 2, 3], [1678, 5, 6]),
           _md("e_qm1", "qm", 1, 1, [254, 9999, 3], [1678, 5, 6])]
    docs = {"e_qm1": {"video": {"url": "e/e_qm1/hud.mp4", "thumb": "e/e_qm1/thumb.jpg"}}}
    info = {"name": "Test Event", "city": "Here", "start_date": "2026-04-01", "end_date": None}
    return P.build_event("e", 2026, info, mds, envs, docs), envs


def test_build_event_shape():
    ev, _ = _event()
    assert ev["schema"] == "parallax.showcase.event" and ev["version"] == 1
    assert [m["match_key"] for m in ev["matches"]] == ["e_qm1", "e_f1m1"]     # play order
    qm1 = ev["matches"][0]
    assert qm1["label"] == "Qual 1" and qm1["video"] == "e/e_qm1/hud.mp4"
    assert qm1["labelled_frac"] == 0.75 and ev["matches"][1]["video"] is None
    assert ev["stats"]["n_matches"] == 2 and ev["stats"]["n_videos"] == 1
    assert ev["stats"]["shots_counted"] == 168
    assert ev["stats"]["robot_hours_tracked"] == round(240 / 3600, 1)
    t254 = next(t for t in ev["teams"] if t["team_number"] == 254)
    assert t254["n_matches"] == 2 and t254["avg_speed_mps"] == 1.211
    assert t254["opp_side_frac"] is None                     # no defense metric -> null, not 0
    assert t254["intake_balls_per_match"] is None and t254["low_data"] is False
    assert [t["team_number"] for t in ev["teams"]] == sorted(t["team_number"] for t in ev["teams"])
    boards = [b["key"] for b in ev["leaders"]]
    assert boards == ["points_per_match", "peak_fire_rate_bps", "avg_speed_mps", "cycles_per_min"]
    speed = next(b for b in ev["leaders"] if b["key"] == "avg_speed_mps")
    assert [x["team_number"] for x in speed["top"]] == [1678, 254]            # low_data out
    assert ev["maps"]["shoot_cells"] == [[1, 1, 1.0], [2, 2, 0.5]]
    assert ev["maps"]["grid"] == {"cell_m": 0.5, "nx": 34, "ny": 17}


def test_build_team_shape():
    ev, envs = _event()
    ranks, n_ranked = P.build_ranks(ev["teams"], envs)
    assert ranks[254]["points_per_match"] == 1 and ranks[1678]["avg_speed_mps"] == 1
    assert ranks[9999]["avg_speed_mps"] is None and n_ranked == 2
    t = P.build_team("e", 2026, 254, ev, envs, ranks, n_ranked)
    assert t["schema"] == "parallax.showcase.team" and t["summary"]["team_number"] == 254
    m = t["matches"]
    assert [x["match_key"] for x in m] == ["e_qm1", "e_f1m1"]
    assert m[0] == {"match_key": "e_qm1", "label": "Qual 1", "alliance": "red", "station": 1,
                    "tracked_s": 126.1, "avg_speed_mps": 1.3, "cycles": 5, "opp_side_s": None,
                    "points": 135.1, "shots": 128, "has_video": True}
    assert m[1]["cycles"] is None and m[1]["has_video"] is False
    assert t["auto"]["clusters"] == [{"id": 0, "n": 4}, {"id": 1, "n": 1}]
    assert t["auto"]["paths"] == [{"match_key": "e_qm1", "label": "Qual 1", "cluster": 0,
                                   "points": [[0.0, 1.23, 2.35]]}]
    assert t["heat"]["buckets"]["auto"] == [[1, 2, 0.5]] and t["heat"]["buckets"]["endgame"] == []
    sh = t["shooting"]
    assert sh["hub_pos"] == [4.62, 4.03] and sh["dist_bins_m"] == [0, 1]
    assert sh["shoot_cells"] == [[1, 1, 1.0]] and sh["shoot_dist_hist"] == [1, 2]
    t2 = P.build_team("e", 2026, 1678, ev, envs, ranks, n_ranked)
    assert t2["auto"] is None and t2["heat"] is None and t2["matches"][0]["alliance"] == "blue"


def test_pre_2026_event_has_no_maps():
    envs = {"auto_paths": _envs()["auto_paths"]}
    mds = [_md("e_qm1", "qm", 1, 1, [254, 2, 3], [4, 5, 6])]
    ev = P.build_event("e", 2025, {}, mds, envs, {})
    assert ev["maps"] is None and ev["leaders"] == [] and ev["stats"]["shots_counted"] is None
    assert ev["name"] == "e" and ev["city"] is None


def test_robots_block_and_phases():
    rows = [{"team_number": 254, "alliance": "red", "alliance_position": 1,
             "path": {"seen_s": {"auto": 12.9, "teleop": 113.2}, "confirmed_share": 0.6971,
                      "frame": [750, 756], "x": [13.521, 13.5], "y": [6.781, 6.78],
                      "segments": [[0, 1]]}},
            {"team_number": 5, "alliance": "blue", "alliance_position": 2,
             "path": {"seen_s": {"auto": 0.0, "teleop": 0.0}, "confirmed_share": None,
                      "frame": [], "x": [], "y": [], "segments": []}}]
    out = P.robots_block(rows)
    assert out[0] == {"team_number": 254, "alliance": "red", "station": 1, "seen_s": 126.1,
                      "confirmed_share": 0.697, "frame": [750, 756], "x": [13.52, 13.5],
                      "y": [6.78, 6.78], "segments": [[0, 1]]}
    assert out[1]["confirmed_share"] is None and out[1]["frame"] == []
    tl = {"phases": [{"phase": "auto", "start_frame": 373, "end_frame": 1575, "start_s": 6.2},
                     {"phase": "shift1", "start_frame": 2415, "end_frame": 3945,
                      "within": "teleop"}]}
    assert P.phases_block(tl) == [{"phase": "auto", "start_frame": 373, "end_frame": 1575},
                                  {"phase": "shift1", "start_frame": 2415, "end_frame": 3945,
                                   "within": "teleop"}]


def test_video_block():
    frames = [270, 276, 282, 300]
    v = P.video_block("e", "e_qm8", "rid", frames, {"fps": 10.0, "width": 1292, "height": 720})
    assert v["url"] == "e/e_qm8/hud.mp4" and v["n_frames"] == 4 and v["duration_s"] == 0.4
    assert v["step"] == 6 and v["sync"] == [[0, 270], [3, 300]] and v["replay_id"] == "rid"


# ----------------------------------------------------------------- index
def _doc(key, teams, hours, shots):
    return {"event_key": key, "teams": [{"team_number": t} for t in teams],
            "stats": {"robot_hours_tracked": hours, "shots_counted": shots}}


def test_merge_index_replaces_only_named_events():
    old = {"reel_youtube_key": "OLD", "events": [
        {"event_key": "a", "start_date": "2026-03-01", "n_matches": 10, "n_videos": 1,
         "published_at": "t0"},
        {"event_key": "b", "start_date": "2026-04-01", "n_matches": 20, "n_videos": 0,
         "published_at": "t0"}]}
    new_b = {"event_key": "b", "start_date": "2026-04-01", "n_matches": 25, "n_videos": 2,
             "published_at": "t1"}
    new_c = {"event_key": "c", "start_date": None, "n_matches": 5, "n_videos": 0,
             "published_at": "t1"}
    docs = {"a": _doc("a", [1, 2], 1.5, 100), "b": _doc("b", [2, 3], 2.0, None),
            "c": _doc("c", [4], 0.25, 7)}
    idx = P.merge_index(old, [new_b, new_c], docs)
    assert [e["event_key"] for e in idx["events"]] == ["b", "a", "c"]   # newest start first
    assert next(e for e in idx["events"] if e["event_key"] == "b")["n_matches"] == 25
    assert idx["totals"] == {"events": 3, "matches": 40, "teams": 4, "videos": 3,
                             "robot_hours_tracked": 3.8, "shots_counted": 107}
    assert idx["reel_youtube_key"] == "OLD"
    assert P.merge_index(old, [], docs, "NEW")["reel_youtube_key"] == "NEW"
    assert P.merge_index(old, [], docs, "")["reel_youtube_key"] is None
    gone = P.merge_index(old, [], docs, removed=("a",))
    assert [e["event_key"] for e in gone["events"]] == ["b"]
    assert gone["totals"]["shots_counted"] is None


def _mdoc(key, matches):
    return {"event_key": key, "teams": [], "stats": {},
            "matches": [{"match_key": k, "video": v} for k, v in matches]}


def _home_fixture():
    old = {"home_match": {"event_key": "a", "match_key": "a_qm1"}, "events": [
        {"event_key": "a", "start_date": "2026-03-01", "n_matches": 2, "n_videos": 1},
        {"event_key": "b", "start_date": "2026-04-01", "n_matches": 2, "n_videos": 1}]}
    docs = {"a": _mdoc("a", [("a_qm1", "v"), ("a_qm2", None)]),
            "b": _mdoc("b", [("b_qm1", {"url": "x"}), ("b_qm2", None)])}
    return old, docs


def test_merge_index_home_match_kept_set_cleared():
    old, docs = _home_fixture()
    assert P.merge_index(old, [], docs)["home_match"] == {"event_key": "a", "match_key": "a_qm1"}
    assert P.merge_index({"events": old["events"]}, [], docs)["home_match"] is None
    assert P.merge_index(None, [], {})["home_match"] is None
    pinned = P.merge_index(old, [], docs, home_match="b_qm1")["home_match"]
    assert pinned == {"event_key": "b", "match_key": "b_qm1"}
    assert P.merge_index(old, [], docs, home_match="")["home_match"] is None
    assert P.merge_index(old, [], docs, home_match=None)["home_match"] is None


def test_merge_index_home_match_rejects_unknown_and_videoless():
    old, docs = _home_fixture()
    with pytest.raises(ValueError, match="not found"):
        P.merge_index(old, [], docs, home_match="zz_qm1")
    with pytest.raises(ValueError, match="no published video"):
        P.merge_index(old, [], docs, home_match="b_qm2")


def test_merge_index_home_match_dropped_with_its_event():
    old, docs = _home_fixture()
    assert P.merge_index(old, [], docs, removed=("a",))["home_match"] is None
    assert P.merge_index(old, [], docs, removed=("b",))["home_match"]["event_key"] == "a"


def test_main_home_match_alone(tmp_path, monkeypatch, capsys):
    st = LocalStorage(tmp_path)
    old, docs = _home_fixture()
    st.put_bytes("site/index.json", json.dumps(old).encode(), "application/json")
    for ek, d in docs.items():
        st.put_bytes(f"site/events/{ek}/event.json", json.dumps(d).encode(), "application/json")
    monkeypatch.setattr(P, "from_settings", lambda settings, dest: st)
    monkeypatch.setattr(P, "load_env", lambda: None)
    assert P.main(["--home-match", "b_qm1"]) == 0
    assert json.loads(st.get_bytes("site/index.json"))["home_match"]["event_key"] == "b"
    assert P.main(["--home-match", "b_qm2"]) == 2
    assert json.loads(st.get_bytes("site/index.json"))["home_match"]["match_key"] == "b_qm1"
    assert P.main(["--home-match", ""]) == 0
    assert json.loads(st.get_bytes("site/index.json"))["home_match"] is None


def test_featured_match_prefers_finals_with_video():
    ev = {"matches": [
        {"match_key": "q1", "comp_level": "qm", "set_number": 1, "match_number": 1, "video": "v"},
        {"match_key": "f1", "comp_level": "f", "set_number": 1, "match_number": 1, "video": "v"},
        {"match_key": "f2", "comp_level": "f", "set_number": 1, "match_number": 2, "video": None}]}
    assert P.featured_match(ev) == "f1"
    assert P.featured_match({"matches": []}) is None


# ----------------------------------------------------------------- writer + kept video
def test_writer_skips_unchanged(tmp_path):
    st = LocalStorage(tmp_path)
    w = P.Writer(st)
    assert w.put_json("site/a.json", {"x": 1, "generated_at": "t0"}, "json")
    assert not w.put_json("site/a.json", {"x": 1, "generated_at": "t1"}, "json")
    assert w.put_json("site/a.json", {"x": 2, "generated_at": "t1"}, "json")
    f = tmp_path / "v.bin"
    f.write_bytes(b"abc")
    assert w.put_file("media/v.mp4", f, "video/mp4", "mp4")
    assert not w.put_file("media/v.mp4", f, "video/mp4", "mp4")
    assert w.stats["json"]["written"] == 2 and w.stats["json"]["skipped"] == 1
    dry = P.Writer(st, dry_run=True)
    assert dry.put_json("site/b.json", {"y": 1}, "json") and st.get_bytes("site/b.json") is None


def _state(rendered_at="2026-12-06T10:00:00", stale=()):
    return {"rendered_at": rendered_at, "stale": list(stale)}


def test_refresh_reason_and_keep_rules():
    old = {"url": "e/e_qm8/hud.mp4", "replay_id": "r1", "rendered_at": "2026-12-06T10:00:00"}
    assert P.refresh_reason(old, "r1", _state(), True) is None
    assert "re-analysed" in P.refresh_reason(old, "r2", _state(), True)
    assert "missing" in P.refresh_reason(old, "r1", _state(), False)
    assert "current render is 2026-12-07" in P.refresh_reason(old, "r1", _state("2026-12-07T09:00:00"), True)
    both = P.refresh_reason(old, "r1", _state("2026-12-07T09:00:00", ["meta.json"]), True)
    assert "current render" in both and "meta.json" in both
    assert "floor_fuel" in P.refresh_reason(old, "r1", _state(stale=["floor_fuel.json.gz"]), True)
    # published before rendered_at existed: out of date
    assert P.refresh_reason({"url": "u", "replay_id": "r1"}, "r1", _state(), True)
    assert P.can_keep_stale(old, True, "r1")
    assert not P.can_keep_stale(old, False, "r1") and not P.can_keep_stale(old, True, "r2")
    assert not P.can_keep_stale(None, True, "r1")


# ----------------------------------------------------------------- since: selection
def test_video_selection_since():
    keys = ["e_qm1", "e_qm2", "e_f1m1", "e_qm3"]
    created = {"e_qm1": "2026-11-16T02:00:00", "e_qm2": "2026-12-01T00:00:01",
               "e_f1m1": "2026-12-05T22:47:24", "e_qm3": None}
    assert P.resolve_video_selection("since:2026-12-01", "e", keys, created) == {"e_qm2", "e_f1m1"}
    assert P.resolve_video_selection("since:2027-01-01", "e", keys, created) == set()
    with pytest.raises(ValueError):
        P.resolve_video_selection("since:12/01/2026", "e", keys, created)


# ----------------------------------------------------------------- freshness
def test_iso_to_epoch_local_vs_utc():
    import datetime as dt
    local = P.iso_to_epoch("2026-12-06T10:00:00")
    assert local == dt.datetime(2026, 12, 6, 10).timestamp()
    assert P.iso_to_epoch("2026-12-06 10:00:00", utc=True) == dt.datetime(
        2026, 12, 6, 10, tzinfo=dt.timezone.utc).timestamp()
    assert P.iso_to_epoch(None) is None and P.iso_to_epoch("garbage") is None


def test_stale_inputs():
    inputs = {"meta.json": 100.0, "floor_fuel.json.gz": 300.0, "draw.jsonl.gz": 50.0,
              "slot corrections": None, "web/hud_draw.py": 250.0}
    assert P.stale_inputs(200.0, inputs) == ["floor_fuel.json.gz", "web/hud_draw.py"]
    assert P.stale_inputs(300.0, inputs) == []
    assert P.stale_inputs(299.5, inputs) == []                         # within tolerance
    assert P.stale_inputs(None, inputs) == ["no render"]


def test_hud_state_from_replay_dir(tmp_path, monkeypatch):
    import json as _json
    import os
    monkeypatch.setattr(P, "correction_time", lambda rid, db=None: None)
    monkeypatch.setattr(P, "code_time", lambda rel: 0.0)
    d = tmp_path / "rid"
    d.mkdir()
    for name in ("draw.jsonl.gz", "meta.json", "hud.mp4"):
        (d / name).write_bytes(b"x")
    t_render = P.iso_to_epoch("2026-12-05T08:33:45")
    for name in ("draw.jsonl.gz", "meta.json"):
        os.utime(d / name, (t_render - 60, t_render - 60))
    (d / "render.json").write_text(_json.dumps({"rendered_at": "2026-12-05T08:33:45"}))
    st = P.hud_state(d, "rid")
    assert st["rendered_at"] == "2026-12-05T08:33:45" and st["stale"] == []
    (d / "floor_fuel.json.gz").write_bytes(b"f")
    os.utime(d / "floor_fuel.json.gz", (t_render + 3600, t_render + 3600))
    assert P.hud_state(d, "rid")["stale"] == ["floor_fuel.json.gz"]
    monkeypatch.setattr(P, "correction_time", lambda rid, db=None: t_render + 7200)
    assert P.hud_state(d, "rid")["stale"] == ["slot corrections", "floor_fuel.json.gz"]
    # no render.json: hud.mp4's mtime is the render time
    (d / "render.json").unlink()
    os.utime(d / "hud.mp4", (t_render, t_render))
    assert P.render_time(d)[1] == t_render


def test_cache_key_changes_with_render():
    a = P.cache_paths("rid", 720, P.render_tag("2026-12-05T08:33:45", 1, 1))
    b = P.cache_paths("rid", 720, P.render_tag("2026-12-06T15:00:00", 1, 1))
    assert a != b and a[0].name == "rid_720p_20261205T083345.mp4"
    assert P.render_tag(None, 123, 456.7) == "s123m456"
    assert P.cache_paths("rid", 480, "t")[0] != P.cache_paths("rid", 720, "t")[0]


def test_prune_keys():
    keys = ["media/e/e_qm8/hud.mp4", "media/e/e_qm8/thumb.jpg", "media/e/e_qm98/hud.mp4",
            "media/e/e_qm98/thumb.jpg", "media/other/e_qm98/hud.mp4", "site/x.json"]
    assert P.prune_keys(keys, "e", {"e_qm8"}) == ["media/e/e_qm98/hud.mp4",
                                                 "media/e/e_qm98/thumb.jpg"]
    assert P.prune_keys(keys, "e", {"e_qm8", "e_qm98"}) == []


# ----------------------------------------------------------------- publish_video flow
def _pv(monkeypatch, tmp_path, states, render=(True, 61.0, "1707 frames (draw_list)"),
        rerender_stale=True, dry=False, render_frames=3):
    calls = {"render": 0}
    seq = iter(states)
    monkeypatch.setattr(P, "hud_state", lambda d, rid, db=None: next(seq))

    def fake_render(rid):
        calls["render"] += 1
        return render
    monkeypatch.setattr(P, "rerender", fake_render)
    mp4 = tmp_path / "web.mp4"
    mp4.write_bytes(b"mp4")
    monkeypatch.setattr(P, "prepare_video", lambda *a, **k: (mp4, None, {"fps": 10.0,
                                                                         "width": 1292,
                                                                         "height": 720}))
    (tmp_path / "render.json").write_text('{"frames": %d}' % render_frames)
    md = SimpleNamespace(match_key="e_qm8", replay_id="rid")
    out = {"video_rows": [], "video_failures": [], "render_failures": []}
    st = LocalStorage(tmp_path / "store")
    v = P.publish_video("e", md, tmp_path, [270, 276, 282], 720, st, P.Writer(st, dry),
                        rerender_stale, out, lambda *_: None)
    return v, out, calls, st


def test_publish_video_fresh(monkeypatch, tmp_path):
    v, out, calls, st = _pv(monkeypatch, tmp_path, [_state()])
    assert calls["render"] == 0 and v["rendered_at"] == "2026-12-06T10:00:00"
    assert out["video_rows"][0]["status"] == "fresh" and st.exists("media/e/e_qm8/hud.mp4")


def test_publish_video_stale_rerenders(monkeypatch, tmp_path):
    old = _state("2026-12-05T08:33:45", ["floor_fuel.json.gz"])
    v, out, calls, _ = _pv(monkeypatch, tmp_path, [old, _state("2026-12-07T01:00:00")])
    row = out["video_rows"][0]
    assert calls["render"] == 1 and row["status"] == "re-rendered" and row["seconds"] == 61.0
    assert row["old"] == "2026-12-05T08:33:45" and row["new"] == "2026-12-07T01:00:00"
    assert v["rendered_at"] == "2026-12-07T01:00:00"


def test_publish_video_no_rerender_skips_stale(monkeypatch, tmp_path):
    v, out, calls, st = _pv(monkeypatch, tmp_path, [_state(stale=["meta.json"])],
                            rerender_stale=False)
    assert v is None and calls["render"] == 0 and not st.exists("media/e/e_qm8/hud.mp4")
    assert out["video_rows"][0]["status"] == "skipped-stale" and not out["render_failures"]


def test_publish_video_render_failure(monkeypatch, tmp_path):
    v, out, _, st = _pv(monkeypatch, tmp_path, [_state(stale=["meta.json"])],
                        render=(False, 3.0, "render failed: source video missing"))
    assert v is None and out["render_failures"] and not st.exists("media/e/e_qm8/hud.mp4")
    assert out["video_rows"][0]["status"] == "render-failed"
    # a render whose frame count disagrees with the draw log also fails
    (tmp_path / "x").mkdir()
    v, out, _, _ = _pv(monkeypatch, tmp_path / "x", [_state(stale=["meta.json"]), _state()],
                       render_frames=1707)
    assert v is None and "frames" in out["render_failures"][0]


def test_publish_video_dry_run_renders_nothing(monkeypatch, tmp_path):
    v, out, calls, st = _pv(monkeypatch, tmp_path, [_state(stale=["meta.json"])], dry=True)
    assert v is None and calls["render"] == 0 and out["video_rows"][0]["status"] == "would re-render"


# ----------------------------------------------------------------- video_for_match
OLD_VIDEO = {"url": "e/e_qm8/hud.mp4", "thumb": None, "replay_id": "rid",
             "rendered_at": "2026-12-05T08:33:45", "n_frames": 3}


def _is_old(v):
    """The published OLD_VIDEO, now referenced with the stored mp4's version."""
    from showcase.storage import md5_bytes
    return (v is not None and v["url"] == f"e/e_qm8/hud.mp4?v={md5_bytes(b'old mp4')[:10]}"
            and {k: x for k, x in v.items() if k != "url"} ==
            {k: x for k, x in OLD_VIDEO.items() if k != "url"})


def _vfm(monkeypatch, tmp_path, states, selected=False, prune=False, rerender_stale=True,
         published=True, media=True, replay_id="rid", dry=False):
    calls = {"render": 0}
    seq = iter(states)
    monkeypatch.setattr(P, "hud_state", lambda d, rid, db=None: next(seq))

    def fake_render(rid):
        calls["render"] += 1
        return True, 60.0, "3 frames (draw_list)"
    monkeypatch.setattr(P, "rerender", fake_render)
    mp4 = tmp_path / "web.mp4"
    mp4.write_bytes(b"new mp4")
    monkeypatch.setattr(P, "prepare_video", lambda *a, **k: (mp4, None, {"fps": 10.0,
                                                                         "width": 1292,
                                                                         "height": 720}))
    (tmp_path / "render.json").write_text('{"frames": 3}')
    st = LocalStorage(tmp_path / "store")
    if published:
        st.put_bytes("site/events/e/matches/e_qm8.json", P.dumps({"video": OLD_VIDEO}))
    if media:
        st.put_bytes("media/e/e_qm8/hud.mp4", b"old mp4")
    md = SimpleNamespace(match_key="e_qm8", replay_id=replay_id)
    out = {"video_rows": [], "video_failures": [], "render_failures": [], "dropped_refs": [],
           "kept_stale": [], "pruned": []}
    v = P.video_for_match("e", md, tmp_path, [270, 276, 282], 720, st, P.Writer(st, dry),
                          selected, prune, rerender_stale, out, lambda *_: None)
    return v, out, calls, st


def test_unselected_current_video_kept_untouched(monkeypatch, tmp_path):
    v, out, calls, st = _vfm(monkeypatch, tmp_path, [_state("2026-12-05T08:33:45")])
    assert _is_old(v) and calls["render"] == 0
    assert st.get_bytes("media/e/e_qm8/hud.mp4") == b"old mp4"
    assert [r["status"] for r in out["video_rows"]] == ["fresh"]


def test_unselected_stale_video_is_refreshed(monkeypatch, tmp_path):
    stale = _state("2026-12-05T08:33:45", ["web/hud_draw.py"])
    v, out, calls, st = _vfm(monkeypatch, tmp_path, [stale, stale, _state("2026-12-07T01:00:00")])
    assert calls["render"] == 1 and v["rendered_at"] == "2026-12-07T01:00:00"
    assert st.get_bytes("media/e/e_qm8/hud.mp4") == b"new mp4"
    assert [r["status"] for r in out["video_rows"]] == ["re-rendered"]


def test_unselected_rerendered_elsewhere_is_retranscoded_without_render(monkeypatch, tmp_path):
    cur = _state("2026-12-07T01:00:00")             # someone re-rendered; fresh now
    v, out, calls, _ = _vfm(monkeypatch, tmp_path, [cur, cur], rerender_stale=False)
    assert calls["render"] == 0 and v["rendered_at"] == "2026-12-07T01:00:00"


def test_no_rerender_keeps_stale_published_video_with_warning(monkeypatch, tmp_path):
    stale = _state("2026-12-05T08:33:45", ["web/hud_draw.py"])
    v, out, calls, st = _vfm(monkeypatch, tmp_path, [stale], rerender_stale=False)
    assert _is_old(v) and calls["render"] == 0
    assert st.get_bytes("media/e/e_qm8/hud.mp4") == b"old mp4"
    assert out["kept_stale"][0]["match"] == "qm8"
    assert "--videos qm8" in out["kept_stale"][0]["command"]
    assert "hud_draw" in out["kept_stale"][0]["why"] and not out["dropped_refs"]


def test_no_rerender_drops_when_replay_changed_or_mp4_missing(monkeypatch, tmp_path):
    stale = _state("2026-12-05T08:33:45", ["meta.json"])
    v, out, _, _ = _vfm(monkeypatch, tmp_path, [stale], rerender_stale=False, replay_id="new")
    assert v is None and "re-analysed" in out["dropped_refs"][0]
    (tmp_path / "b").mkdir()
    v, out, _, _ = _vfm(monkeypatch, tmp_path / "b", [stale], rerender_stale=False, media=False)
    assert v is None and "missing" in out["dropped_refs"][0]


def test_selected_no_rerender_keeps_older_published_video(monkeypatch, tmp_path):
    stale = _state("2026-12-05T08:33:45", ["meta.json"])
    v, out, calls, _ = _vfm(monkeypatch, tmp_path, [stale], selected=True, rerender_stale=False)
    assert _is_old(v) and calls["render"] == 0
    assert [r["status"] for r in out["video_rows"]] == ["kept-stale"] and out["kept_stale"]
    (tmp_path / "n").mkdir()                        # nothing published before: no video
    v, out, _, _ = _vfm(monkeypatch, tmp_path / "n", [stale], selected=True,
                        rerender_stale=False, published=False, media=False)
    assert v is None and [r["status"] for r in out["video_rows"]] == ["skipped-stale"]


def test_prune_wins_over_refresh(monkeypatch, tmp_path):
    v, out, calls, _ = _vfm(monkeypatch, tmp_path, [], prune=True)
    assert v is None and calls["render"] == 0 and out["video_rows"] == []


def test_unpublished_unselected_match_has_no_video(monkeypatch, tmp_path):
    v, out, _, _ = _vfm(monkeypatch, tmp_path, [], published=False, media=False)
    assert v is None and out["video_rows"] == []


def test_dry_run_refresh_keeps_reference(monkeypatch, tmp_path):
    stale = _state("2026-12-05T08:33:45", ["meta.json"])
    v, out, calls, _ = _vfm(monkeypatch, tmp_path, [stale, stale], dry=True)
    assert _is_old(v) and calls["render"] == 0
    assert [r["status"] for r in out["video_rows"]] == ["would re-render"]


def test_video_totals():
    res = {"video_rows": [{"status": s} for s in
                          ("fresh", "re-rendered", "re-rendered", "kept-stale", "render-failed")],
           "dropped_refs": ["qm1: x"],
           "pruned": ["media/e/e_qm98/hud.mp4", "media/e/e_qm98/thumb.jpg",
                      "media/e/e_qm117/hud.mp4"]}
    assert P.video_totals(res) == ("1 fresh, 2 re-rendered, 1 kept-stale, 1 dropped, 2 pruned, "
                                   "1 failed")


# ----------------------------------------------------------------- versioned media URLs
def test_versioned_and_unversioned():
    from showcase.storage import unversioned, versioned
    md5 = "0123456789abcdef0123456789abcdef"
    assert versioned("2026cur/2026cur_qm8/hud.mp4", md5) == "2026cur/2026cur_qm8/hud.mp4?v=0123456789"
    assert versioned("a/b.jpg?v=old", md5) == "a/b.jpg?v=0123456789"      # re-versioned
    assert versioned("a/b.jpg", None) == "a/b.jpg"
    assert unversioned("a/b.mp4?v=0123456789") == "a/b.mp4" == unversioned("a/b.mp4")
    assert unversioned(None) is None
    assert P.versioned is versioned and P.unversioned is unversioned


def test_video_block_versions_urls():
    v = P.video_block("e", "e_qm8", "rid", [1, 7], {"fps": 10.0}, "t",
                      ("aaaaaaaaaaXX", "bbbbbbbbbbYY"))
    assert v["url"] == "e/e_qm8/hud.mp4?v=aaaaaaaaaa"
    assert v["thumb"] == "e/e_qm8/thumb.jpg?v=bbbbbbbbbb"


def test_published_video_reads_versioned_reference(tmp_path):
    from showcase.storage import md5_bytes
    st = LocalStorage(tmp_path)
    video = dict(OLD_VIDEO, url="e/e_qm8/hud.mp4?v=stale00000", thumb="e/e_qm8/thumb.jpg")
    st.put_bytes("site/events/e/matches/e_qm8.json", P.dumps({"video": video}))
    assert P.published_video(st, "e", "e_qm8") == (video, False)        # no media: as written
    st.put_bytes("media/e/e_qm8/hud.mp4", b"mp4 bytes")
    st.put_bytes("media/e/e_qm8/thumb.jpg", b"jpg bytes")
    v, ok = P.published_video(st, "e", "e_qm8")
    assert ok and v["url"] == "e/e_qm8/hud.mp4?v=" + md5_bytes(b"mp4 bytes")[:10]
    assert v["thumb"] == "e/e_qm8/thumb.jpg?v=" + md5_bytes(b"jpg bytes")[:10]


def test_refreshed_video_has_versioned_urls(monkeypatch, tmp_path):
    from showcase.storage import md5_bytes
    stale = _state("2026-12-05T08:33:45", ["web/hud_draw.py"])
    v, _, _, st = _vfm(monkeypatch, tmp_path, [stale, stale, _state("2026-12-07T01:00:00")])
    assert v["url"] == "e/e_qm8/hud.mp4?v=" + md5_bytes(b"new mp4")[:10]
    assert st.get_bytes("media/e/e_qm8/hud.mp4") == b"new mp4"


def test_event_rows_carry_versioned_urls():
    ev, _ = _event()
    # build_event copies the match doc's (versioned) references as they are
    docs = {"e_qm1": {"video": {"url": "e/e_qm1/hud.mp4?v=1234567890",
                                "thumb": "e/e_qm1/thumb.jpg?v=abcdefabcd"}}}
    mds = [_md("e_qm1", "qm", 1, 1, [254, 9999, 3], [1678, 5, 6])]
    ev = P.build_event("e", 2026, {}, mds, _envs(), docs)
    assert ev["matches"][0]["video"] == "e/e_qm1/hud.mp4?v=1234567890"
    assert ev["matches"][0]["thumb"] == "e/e_qm1/thumb.jpg?v=abcdefabcd"
    assert ev["stats"]["n_videos"] == 1 and P.featured_match(ev) == "e_qm1"


def test_media_uploads_are_immutable(tmp_path):
    calls = []

    class Rec(LocalStorage):
        def put_file(self, key, path, content_type=None, cache_control=None):
            calls.append((key, cache_control))
            super().put_file(key, path, content_type, cache_control)

        def put_bytes(self, key, data, content_type=None, cache_control=None):
            calls.append((key, cache_control))
            super().put_bytes(key, data, content_type, cache_control)
    st = Rec(tmp_path / "s")
    f = tmp_path / "v.mp4"
    f.write_bytes(b"v")
    w = P.Writer(st)
    w.put_file("media/e/m/hud.mp4", f, "video/mp4", "mp4")
    w.put_json("site/x.json", {"a": 1}, "json")
    assert calls == [("media/e/m/hud.mp4", "public, max-age=31536000, immutable"),
                     ("site/x.json", "public, max-age=60")]


# ------------------------------------------------------------------ archetypes
def _arch_entry(cls="bump", shooter="drum", rng=(26.5, 29.0)):
    return {"height": {"class": cls,
                       "trench": {"class": "bump", "crossings": 138, "trench_crossings": 2,
                                  "bump_crossings": 133},
                       "image": {"height_in": 26.5, "height_range_in": list(rng) if rng else None}},
            "shooter": {"type": shooter, "computed_type": shooter, "scout_label": "turret",
                        "scout_agrees": False, "side_by_side_rel": 1.5234}}


def test_archetype_row_is_tracking_only():
    row = P.archetype_row(_arch_entry())
    assert row == {"height_class": "bump", "height_in": 26.5, "height_range_in": [26.5, 29.0],
                   "crossings": 138, "trench_crossings": 2, "bump_crossings": 133,
                   "shooter": "drum", "side_by_side_rel": 1.52}
    assert "scout" not in json.dumps(row)
    assert P.archetype_row(None) is None
    blank = P.archetype_row({"height": {"class": "unknown", "trench": {}, "image": {}},
                              "shooter": {"type": None, "computed_type": None}})
    assert blank == {"height_class": None, "height_in": None, "height_range_in": None,
                     "crossings": None, "trench_crossings": None, "bump_crossings": None,
                     "shooter": None, "side_by_side_rel": None}


def test_archetype_summary_counts_the_published_rows():
    teams = [{"team_number": 1, "archetype": P.archetype_row(_arch_entry())},
             {"team_number": 2, "archetype": P.archetype_row(_arch_entry("trench", None, None))},
             {"team_number": 3, "archetype": None}]
    env = {"trench_clearance_m": 0.565,
           "height_calibration": {"estimate_references": [{"team": 3128, "estimate_in": 29.0}]}}
    assert P.archetype_summary(env, teams) == {
        "height_class": {"trench": 1, "bump": 1, "unknown": 1},
        "shooter": {"drum": 1, "turret": 0, "unclear": 2},
        "trench_clearance_in": 22.24, "heights_measured": True,
        "height_estimate": {"team_number": 3128, "inches": 29.0}}
    assert P.archetype_summary(None, teams) is None
    assert P.archetype_summary({"height_calibration": {}}, teams)["height_estimate"] is None

