"""scripts/showcase_accuracy.py pure parts: launch profile + replay selection rule,
run/match maths, the contract partition, event shares on synthetic metas, audit
pooling, missed-where regions and contract validation."""
from __future__ import annotations

import pytest

from scripts import showcase_accuracy as A
from web import job_config as jc

DEFAULTS = {k.name: k.default for k in jc.KNOBS}
START = '''
export TEAM_READER="${TEAM_READER:-jev}"
export JEV_URL="${JEV_URL:-http://127.0.0.1:8105/v1/systemone}"
export WINDOW_LABELS_LINEUP_MIN_P="${WINDOW_LABELS_LINEUP_MIN_P:-0.90}"
'''
PROFILE = A.launch_profile(START)


def summary(cfg=None, push=None, teleop=True, wl=True, cal="calA"):
    s = {"config": {"window_labels": True, "window_labels_lineup_min_p": 0.9, **(cfg or {})},
         "periods": [{"label": "auto", "start_frame": 0, "end_frame": 100}]
         + ([{"label": "teleop", "start_frame": 110, "end_frame": 900}] if teleop else []),
         "window_labels": {"x": 1} if wl else None, "calibration_version": cal}
    if push is not None:
        s["output_center_push"] = {"m": push, "segments": []}
    return s


# ----------------------------------------------------------------- profile / rule
def test_launch_profile_reads_start_all_exports():
    assert A.parse_start_exports(START)["WINDOW_LABELS_LINEUP_MIN_P"] == "0.90"
    assert PROFILE["window_labels_lineup_min_p"] == pytest.approx(0.9)
    assert PROFILE["team_reader"] == "jev"
    assert PROFILE["output_center_push_m"] == DEFAULTS["output_center_push_m"]


def test_classify_default_run_without_push_gets_shift():
    ok, why, shift = A.classify_replay(summary(), "2026-12-05T01:00", PROFILE, DEFAULTS,
                                       "2026-12-01", {"calA"})
    assert ok and why is None and shift == pytest.approx(PROFILE["output_center_push_m"])


def test_classify_pushed_run_is_not_shifted_again():
    ok, _, shift = A.classify_replay(summary(push=PROFILE["output_center_push_m"]),
                                     "2026-12-05T08:00", PROFILE, DEFAULTS, "2026-12-01")
    assert ok and shift == 0.0


@pytest.mark.parametrize("s,created,cals,fragment", [
    (summary(cfg={"output_center_push_m": 0.0}), "2026-12-05", None, "A/B arm"),
    (summary(cfg={"window_labels_lineup_min_p": 0.8}), "2026-12-05", None, "lineup_min_p"),
    (summary(cfg={"corner_slot_gate": True}), "2026-12-05", None, "not a knob"),
    (summary(teleop=False), "2026-12-05", None, "full match"),
    (summary(wl=False), "2026-12-05", None, "window labels"),
    (summary(), "2026-11-20", None, "before"),
    (summary(cal="other"), "2026-12-05", {"calA"}, "another event"),
    (summary(cal=None), "2026-12-05", {"calA"}, "no calibration"),
])
def test_classify_rejections(s, created, cals, fragment):
    ok, why, _ = A.classify_replay(s, created, PROFILE, DEFAULTS, "2026-12-01", cals)
    assert not ok and fragment in why


def test_upload_knobs_are_ignored():
    ok, _, _ = A.classify_replay(summary(cfg={"gdrive_upload": True, "gdrive_upload_video": True}),
                                 "2026-12-05", PROFILE, DEFAULTS, "2026-12-01")
    assert ok


def test_select_runs_newest_passing_skipping_arms_junk_and_repeats():
    cands = [
        {"id": "push-off-arm", "created_at": "2026-12-05T07:27", "summary": summary(cfg={"output_center_push_m": 0.0})},
        {"id": "junk-event", "created_at": "2026-12-05T07:02", "summary": summary(cal="sonar")},
        {"id": "pushed", "created_at": "2026-12-05T08:32", "summary": summary(push=0.35)},
        {"id": "repeat", "created_at": "2026-12-05T00:21", "summary": summary()},
        {"id": "older", "created_at": "2026-12-04T23:54", "summary": summary()},
        {"id": "oldest", "created_at": "2026-12-04T20:00", "summary": summary()},
    ]
    sigs = {"pushed": "S", "repeat": "S", "older": "T", "oldest": "U"}
    chosen, rejected = A.select_runs(cands, 2, PROFILE, DEFAULTS, "2026-12-01", {"calA"},
                                     lambda c: sigs[c["id"]])
    assert [c["id"] for c in chosen] == ["pushed", "older"]
    assert [c["shift"] for c in chosen] == [0.0, pytest.approx(0.35)]
    assert {c["id"]: c["reason"].split(" ")[0] for c in rejected} == {
        "push-off-arm": "non-default", "junk-event": "main", "repeat": "same"}


def test_select_runs_fewer_than_n():
    chosen, rejected = A.select_runs([{"id": "a", "created_at": "2026-12-02", "summary": summary()}],
                                     3, PROFILE, DEFAULTS, "2026-12-01")
    assert len(chosen) == 1 and not rejected


# ----------------------------------------------------------------- GT maths
def scored(correct, wrong, unl, matched, proc, misid=2.0, med=0.3, p90=0.6):
    rob = {"team": "1", "visible": {"n_processed": proc, "n_matched": matched, "n_correct": correct,
                                    "n_wrong": wrong, "n_unlabeled": unl}}
    return {"headline": {"err": {"median": med, "p90": p90}, "coverage": matched / proc,
                         "label_on_wrong_robot": 0.1},
            "robots": [rob], "identity": {"misid_s": misid}}


def test_gt_run_metrics_partition_is_exact():
    m = A.gt_run_metrics(scored(60, 2, 24, 86, 100))
    assert m["tracked"] == pytest.approx(0.86) and m["missed"] == pytest.approx(0.14)
    assert m["right_team"] + m["no_team"] + m["wrong_team"] == pytest.approx(m["tracked"])
    assert A.partition_errors(m) == []


def test_partition_errors_flags_bad_rows():
    bad = {"tracked": 0.9, "missed": 0.2, "right_team": 0.5, "no_team": 0.1, "wrong_team": 0.0}
    errs = A.partition_errors(bad)
    assert len(errs) == 2


def test_combine_runs_mean_spread_misid_and_pooled_error():
    r1 = A.gt_run_metrics(scored(60, 2, 24, 86, 100, misid=10, med=0.2))
    r2 = A.gt_run_metrics(scored(70, 0, 20, 90, 100, misid=4, med=0.4))
    c = A.combine_runs([r1, r2])
    assert c["right_team"] == pytest.approx(0.65) and c["tracked"] == pytest.approx(0.88)
    assert c["spread"]["right_team"] == [pytest.approx(0.6), pytest.approx(0.7)]
    assert c["misid_s"] == pytest.approx(7.0)
    assert c["pos_err_med_m"] == pytest.approx(0.3)            # mean of run medians
    c2 = A.combine_runs([r1, r2], dists=[0.1, 0.2, 0.3, 0.4, 1.0])
    assert c2["pos_err_med_m"] == pytest.approx(0.3)           # pooled median
    assert A.partition_errors(c) == []


def test_mean_of_matches_is_unweighted_and_skips_missing():
    m = A.mean_of_matches([{"tracked": 0.8, "misid_s": 2}, {"tracked": 1.0, "misid_s": None}],
                          ("tracked", "misid_s"))
    assert m == {"tracked": pytest.approx(0.9), "misid_s": 2}


def test_run_samples_and_missed_where():
    res = {"robots": [{"team": "1", "samples": [
        {"state": "visible", "processed": True, "slot": "B1", "dist": 0.2, "frame": 1},
        {"state": "visible", "processed": True, "slot": None, "dist": None, "frame": 2},
        {"state": "estimated", "processed": True, "slot": "B1", "dist": 0.9, "frame": 3},
        {"state": "visible", "processed": False, "slot": None, "dist": None, "frame": 4}]}]}
    d, p = A.run_samples(res, {"1": {1: [8.0, 4.0], 2: [1.0, 1.0]}})
    assert d == [0.2] and p == [(8.0, 4.0, False), (1.0, 1.0, True)]
    mw = A.missed_where(p, 16.5, 8.0)
    assert mw["near_alliance_walls"]["share_of_time"] == 0.5
    assert mw["near_alliance_walls"]["share_of_misses"] == 1.0
    assert mw["corners"]["share_of_misses"] == 1.0
    merged = A.merge_missed_where([mw, mw])
    assert merged["n_samples"] == 4 and merged["corners"]["share_of_time"] == 0.5


def test_err_stats():
    assert A.err_stats([]) == (None, None)
    med, p90 = A.err_stats([0.1, 0.2, 0.3])
    assert med == pytest.approx(0.2) and p90 == pytest.approx(0.28)


# ----------------------------------------------------------------- events
def meta_of(frames, ranges=((0, 100),)):
    return {"summary": {"processing_ranges": [list(r) for r in ranges]},
            "frames": [{"frame_num": fn, "robots": rb} for fn, rb in frames]}


def rob(team=None, pos=(1.0, 2.0)):
    return {"slot": "B1", "team_number": team, "field_pos": list(pos) if pos else None}


def test_replay_shares_counts_positions_and_names_inside_ranges():
    m = meta_of([(0, [rob("1"), rob(None), rob("2", None)]),
                 (10, [rob("1")] * 6),
                 (500, [rob("1")] * 6)])                         # outside processing range
    tracked, named = A.replay_shares(m)
    assert tracked == pytest.approx(8 / 12)
    assert named == pytest.approx(7 / 8)
    assert A.replay_shares(meta_of([])) is None


def test_event_shares_mean_over_replays():
    e = A.event_shares([(0.8, 0.5), (1.0, 0.7), None])
    assert e == {"tracked": pytest.approx(0.9), "named": pytest.approx(0.6)}
    assert A.event_shares([None]) is None


def test_has_match_footage_keeps_cut_broadcasts():
    s = summary(teleop=False)
    assert A.has_match_footage(s) and not A.is_full_match(s)
    assert not A.has_match_footage({"periods": []})
    assert not A.has_match_footage({**s, "config": {"auto_period_only": True}})


# ----------------------------------------------------------------- audits
def test_pool_audits_is_seconds_weighted():
    ests = [{"labelled_s": 100.0, "misid": 0.02, "misid_s": 2.0, "coverage": 0.2, "n_confident": 30},
            {"labelled_s": 300.0, "misid": 0.0, "misid_s": 0.0, "coverage": 0.3, "n_confident": 40},
            {"labelled_s": 50.0, "misid": None, "misid_s": None, "coverage": 0.0, "n_confident": 0},
            None]
    p = A.pool_audits(ests)
    assert p["rate"] == pytest.approx(2.0 / 400.0)
    assert p["n_items"] == 70 and p["n_audits"] == 3
    assert p["judge_coverage"] == pytest.approx((20 + 90 + 0) / 450)
    assert A.pool_audits([]) is None


def test_newest_audit_per_match():
    aud = [{"match_key": "m1", "replay_created_at": "2026-11-10", "replay": "old"},
           {"match_key": "m1", "replay_created_at": "2026-11-15", "replay": "new"},
           {"match_key": "m2", "replay_created_at": None, "replay": "x"}]
    best = A.newest_audit_per_match(aud)
    assert best["m1"]["replay"] == "new" and best["m2"]["replay"] == "x"


# ----------------------------------------------------------------- contract
def good_doc():
    row = {"match_key": "2026cur_qm8", "label": "Curie Qual 8", "year": 2026, "robots": 5,
           "replays": ["a", "b"], "replay_dates": ["2026-12-05", "2026-12-05"],
           "tracked": 0.86, "right_team": 0.65, "no_team": 0.196, "wrong_team": 0.014,
           "missed": 0.14, "pos_err_med_m": 0.3, "pos_err_p90_m": 0.65, "misid_s": 11.1,
           "spread": {"right_team": [0.64, 0.66]}}
    prev_row = {k: row[k] for k in ("tracked", "right_team", "no_team", "wrong_team", "missed")}
    return {"schema": A.SCHEMA, "version": A.VERSION, "generated_at": "x",
            "pipeline": {"commit": "c", "as_of": "2026-12-05"},
            "ground_truth": {"n_matches": 1, "n_robots": 5, "n_events": 1, "n_seasons": 1,
                             "runs_per_match": 2, "match_radius_m": 1.0, "grid_s": 0.25,
                             "mean": dict(row), "matches": [row],
                             "previous": {"as_of": "2026-11-18", "mean": prev_row, "note": "n",
                                          "blog": A.BLOG_NOV15, "matches": {"2026cur_qm8": prev_row}}},
            "runtime": {"gpu": "RTX 3090", "per_match_min": [14, 28], "median_min": 21.8,
                        "n_runs": 8, "as_of": "2026-12-05"},
            "push_effect": None, "missed_where": None,
            "events": [{"event_key": "2026cur", "name": "Curie", "year": 2026, "n_scheduled": 139,
                        "n_processed": 138, "n_scored": 136, "tracked": 0.87, "named": 0.79,
                        "replay_dates": {}, "n_current_pipeline": 19, "current_pipeline": None,
                        "wrong_team_audit": None, "runtime": None, "lost": []}],
            "blind_spots": [{"event_key": "2026cur", "n_matches": 120, "as_of": "x",
                             "tiers": {"main": 0.2, "corner_only": 0.6, "none": 0.7},
                             "image": "accuracy/blindspots_2026cur.png"}],
            "notes": ["a note"]}


def test_validate_accepts_good_doc():
    assert A.validate(good_doc()) == []


def test_validate_catches_problems():
    d = good_doc()
    d["ground_truth"]["matches"][0]["no_team"] = 0.3          # breaks the partition
    d["events"][0]["event_key"] = "2026mantasim"               # simulator event
    d["blind_spots"][0]["tiers"].pop("none")
    del d["runtime"]
    d["ground_truth"]["previous"].pop("note")
    errs = A.validate(d)
    joined = " | ".join(errs)
    for frag in ("right + no_team + wrong", "simulator", "tiers", "runtime", "previous"):
        assert frag in joined
