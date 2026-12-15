"""Unit tests for the 2026 shooting_passing scouting metric and loader integration."""
from __future__ import annotations

import json

from web.scouting import export, loader, registry
from web.scouting.metrics.shooting_passing import ShootingPassingMetric
from web.scouting.model import MatchData


def _make_match(
    match_key: str,
    match_num: int,
    fuel_attr: dict,
    blue: list[int] = (3128, 254, 1987),
    red: list[int] = (870, 6800, 7028),
) -> MatchData:
    return MatchData(
        event_key="2026tst",
        match_key=match_key,
        comp_level="qm",
        match_number=match_num,
        set_number=1,
        year=2026,
        replay_id=f"rep-{match_num}",
        replay_created_at="2026-04-01T12:00:00Z",
        legacy_labels=False,
        alliances={"blue": list(blue), "red": list(red)},
        hub_auto={"blue": 40, "red": 35},
        frame_period_s=0.2,
        fuel_attribution=fuel_attr,
    )


def test_shooting_passing_metric_computes_rankings_heatmaps_and_charts():
    fa1 = {
        "tba_hub_scores": {
            "blue": {"totalPoints": 200},
            "red": {"totalPoints": 150},
        },
        "point_attribution": {
            "reconciled_with_tba": True,
            "robots": {
                "3128": {
                    "robot": "3128",
                    "alliance": "blue",
                    "auto_points": 40.0,
                    "teleop_points": 110.0,
                    "total_points": 150.0,
                    "shooting_s": 20.0,
                    "passing_s": 3.0,
                    "shots_counted_60hz": 65,
                    "clean_shots_60hz": 55,
                    "passes_counted_60hz": 12,
                    "solo_fire_rate_bps": 6.5,
                    "estimated_fire_rate_bps": 6.5,
                    "shooting_positions": [
                        {"t": 10.0, "ax": 2.4, "ay": 4.0, "dist_to_hub_m": 2.22},
                        {"t": 50.0, "ax": 2.5, "ay": 3.8, "dist_to_hub_m": 2.13},
                        {"t": 90.0, "ax": 1.6, "ay": 4.1, "dist_to_hub_m": 3.02},
                    ],
                },
                "254": {
                    "robot": "254",
                    "alliance": "blue",
                    "auto_points": 10.0,
                    "teleop_points": 40.0,
                    "total_points": 50.0,
                    "shooting_s": 6.0,
                    "passing_s": 14.0,
                    "shots_counted_60hz": 20,
                    "passes_counted_60hz": 45,
                    "estimated_fire_rate_bps": 4.2,
                    "shooting_positions": [
                        {"t": 60.0, "ax": 3.0, "ay": 2.5, "dist_to_hub_m": 2.23},
                    ],
                },
                "1987": {
                    "robot": "1987",
                    "alliance": "blue",
                    "auto_points": 0.0,
                    "teleop_points": 0.0,
                    "total_points": 0.0,
                    "shooting_s": 0.0,
                    "passing_s": 18.0,
                    "shots_counted_60hz": 0,
                    "passes_counted_60hz": 60,
                },
            },
            "events": [
                {"t": 12.0, "alliance": "blue", "delta": 40, "period": "auto", "shift": "auto",
                 "method": "solo", "splits": {"3128": 40.0}},
                {"t": 55.0, "alliance": "blue", "delta": 80, "period": "teleop", "shift": "shift2",
                 "method": "fire_rate_direct", "splits": {"3128": 60.0, "254": 20.0}},
                {"t": 115.0, "alliance": "blue", "delta": 80, "period": "teleop", "shift": "endgame",
                 "method": "match13_xp", "splits": {"3128": 50.0, "254": 30.0}},
            ],
        },
        "volleys": [
            {
                "robot": "3128", "alliance": "blue", "action": "shooting",
                "t_start": 9.0, "t_end": 16.0, "duration_s": 7.0,
                "mean_pos_alliance": [2.4, 4.0], "attributed_points": 40.0,
            },
            {
                "robot": "1987", "alliance": "blue", "action": "passing",
                "t_start": 40.0, "t_end": 58.0, "duration_s": 18.0,
                "mean_pos_alliance": [8.2, 3.5], "mean_dist_to_target_m": 6.1,
                "positions": [[42.0, 8.2, 3.5, 8.2, 3.5], [48.0, 8.4, 3.7, 8.4, 3.7]],
            },
        ],
    }

    m1 = _make_match("2026tst_qm1", 1, fa1)
    m2 = _make_match("2026tst_qm2", 2, fa1)
    m_missing = _make_match("2026tst_qm3", 3, None)

    metric = ShootingPassingMetric()
    res = metric.compute([m1, m2, m_missing], {"min_matches": 2, "cell_m": 0.5})

    assert res["n_matches_with_data"] == 2
    assert res["missing_matches"] == ["2026tst_qm3"]
    assert res["order"][0] == "3128"

    t3128 = res["teams"]["3128"]
    assert t3128["rank"] == 1
    assert t3128["role_profile"] == "scorer"
    assert t3128["total_points_per_match"] == 150.0
    assert t3128["auto_points_per_match"] == 40.0
    assert t3128["teleop_points_per_match"] == 110.0
    assert t3128["fire_rate_bps"] == 6.5
    assert t3128["alliance_score_share"] == 0.75
    assert len(t3128["shoot_cells"]) >= 2
    assert sum(t3128["shoot_dist_hist"]) == 6
    assert t3128["shift_points"]["auto"] == 40.0
    assert t3128["shift_points"]["shift2"] == 60.0
    assert t3128["shift_points"]["endgame"] == 50.0
    assert abs(sum(t3128["method_breakdown"].values()) - 1.0) < 0.01

    t254 = res["teams"]["254"]
    assert t254["role_profile"] == "hybrid"

    t1987 = res["teams"]["1987"]
    assert t1987["role_profile"] == "feeder"
    assert len(t1987["pass_cells"]) >= 1
    assert t1987["pass_dist_mean_m"] == 6.1

    # Event summary & scatter payload
    ev = res["event_summary"]
    assert len(ev["scatter"]) == len(res["teams"])
    assert len(ev["shoot_cells"]) >= 2
    assert len(ev["pass_cells"]) >= 1

    # Standard envelope + filter_team contract
    env = export.envelope(metric, "2026tst", 2026, [m1, m2], [], res, {"min_matches": 2, "cell_m": 0.5})
    assert env["metric"] == "shooting_passing"
    filtered = export.filter_team(env, 3128)
    assert list(filtered["teams"].keys()) == ["3128"]


def test_shooting_passing_registered_for_2026_only():
    keys_2026 = {m.key for m in registry.available_metrics(2026)}
    keys_2025 = {m.key for m in registry.available_metrics(2025)}
    assert "shooting_passing" in keys_2026
    assert "shooting_passing" not in keys_2025


def test_loader_reads_fuel_attribution_json_and_strips_heavy_ball_events(tmp_path, monkeypatch):
    ev_dir = tmp_path / "2026tst" / "matches"
    ev_dir.mkdir(parents=True)
    doc = {
        "point_attribution": {"robots": {"3128": {"total_points": 99.0}}, "events": []},
        "volleys": [{"robot": "3128", "action": "shooting", "duration_s": 4.0}],
        "ball_tracking": {
            "effective_hz": 30.0,
            "shots_by_robot": {"3128": 25},
            "events": [{"id": 1}, {"id": 2}],
            "air_samples": [[1.0, 2, 0]],
        },
    }
    (ev_dir / "2026tst_qm1.json").write_text(json.dumps(doc))
    monkeypatch.setattr(loader, "FUEL_ATTR_DIR", tmp_path)

    loaded = loader._load_fuel_attribution("2026tst", "2026tst_qm1", None, None)
    assert loaded is not None
    assert loaded["point_attribution"]["robots"]["3128"]["total_points"] == 99.0
    assert loaded["ball_tracking"]["effective_hz"] == 30.0
    assert "events" not in loaded["ball_tracking"]
    assert "air_samples" not in loaded["ball_tracking"]
