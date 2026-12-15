"""Barrier crossings + lanes (web/scouting/barrier_crossings.py) on synthetic tracks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from web.scouting import barrier_crossings as bc
from web.scouting.field_rules import auto_rules

RULES = auto_rules(2026)
W = RULES.field_m[1]


def _s(t, x, y, period="teleop"):
    return SimpleNamespace(t_match=float(t), x=float(x), y=float(y), period=period)


def _drive(x0, x1, y0, y1, t0=30.0, speed=2.0, dt=0.2, period="teleop"):
    """Straight drive sampled every ``dt`` s."""
    d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    n = max(1, int(d / speed / dt))
    return [_s(t0 + i * dt, x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, period)
            for i in range(n + 1)]


def test_bands_and_lanes():
    assert bc.barrier_bands(RULES) == [(4.0286, 5.2224), (11.3186, 12.5124)]
    assert bc.barrier_bands(None) == []
    assert bc.lane_of(0.6, RULES) == "trench" and bc.lane_of(W - 0.6, RULES) == "trench"
    assert bc.lane_of(2.5, RULES) == "bump" and bc.lane_of(5.5, RULES) == "bump"
    assert bc.lane_of(4.0, RULES) == "other"          # hub
    assert bc.lane_of(1.4, RULES) == "other"          # support block


def test_trench_and_bump_crossings_with_in_band_median():
    under = bc.crossings(_drive(2.5, 7.0, 0.6, 0.6), RULES)
    assert len(under) == 1
    c = under[0]
    assert c["lane"] == "trench" and c["direction"] == 1 and c["band_x0"] == 4.0286
    assert c["n_in_band"] > 0 and c["y"] == pytest.approx(0.6)
    assert c["period"] == "teleop" and 0 < c["gap_s"] <= 4.0
    over = bc.crossings(_drive(13.5, 10.0, 2.5, 2.5), RULES)      # back over the red bump
    assert [(c["lane"], c["direction"], c["band_x0"]) for c in over] == [("bump", -1, 11.3186)]


def test_interpolated_y_when_unseen_in_band():
    # seen only either side of the band: y interpolated at the band centre
    s = [_s(10.0, 3.6, 2.0), _s(11.0, 5.7, 3.0)]
    c = bc.crossings(s, RULES)[0]
    mid = (4.0286 + 5.2224) / 2
    assert c["n_in_band"] == 0
    assert c["y"] == pytest.approx(2.0 + (mid - 3.6) / (5.7 - 3.6) * 1.0)
    assert c["lane"] == "bump"


def test_gap_speed_and_period_gates():
    assert bc.crossings([_s(10.0, 3.6, 0.5), _s(14.5, 5.7, 0.5)], RULES) == []         # 4.5 s gap
    assert len(bc.crossings([_s(10.0, 3.6, 0.5), _s(13.9, 5.7, 0.5)], RULES)) == 1
    assert bc.crossings([_s(10.0, 3.6, 0.5), _s(10.2, 5.7, 0.5)], RULES) == []         # 10.5 m/s
    assert bc.crossings([_s(10.0, 3.6, 0.5), _s(10.6, 5.7, 0.5)], RULES, v_max=3.0) == []
    assert bc.crossings([_s(19.8, 3.6, 0.5, "auto"), _s(20.4, 5.7, 0.5, "teleop")], RULES) == []
    assert bc.crossings([_s(10.0, 3.6, 0.5)], RULES) == []


def test_stray_jitter_is_not_a_crossing_and_noise_lane_is_other():
    # parked at the band edge, jittering inside the margin: never on the far side
    s = [_s(10 + i * 0.2, 3.9 + 0.1 * (i % 2), 3.0) for i in range(30)]
    assert bc.crossings(s, RULES) == []
    # in and back out on the same side: no crossing
    assert bc.crossings(_drive(3.5, 4.6, 2.5, 2.5) + _drive(4.6, 3.5, 2.5, 2.5, t0=31.0), RULES) == []
    # a crossing through the hub's y is tracking noise -> "other"
    c = bc.crossings(_drive(2.5, 7.0, 4.0, 4.0), RULES)
    assert [x["lane"] for x in c] == ["other"]


def test_unsorted_samples_and_two_bands():
    s = _drive(2.5, 14.0, 0.6, 0.6, speed=3.0)[::-1]           # handed in reverse order
    c = bc.crossings(list(reversed(s))[::-1], RULES)
    assert [(x["band_x0"], x["lane"]) for x in c] == [(4.0286, "trench"), (11.3186, "trench")]
    assert c[0]["t"] < c[1]["t"]
