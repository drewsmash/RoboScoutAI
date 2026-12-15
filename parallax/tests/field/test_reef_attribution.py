"""Robot-following CORAL scorer attribution (web/field/reef_attribution.py)
and the broadcast-clock map (reef_timeline.ClockMap), on synthetic tracks."""
import numpy as np
import pytest

from web.field import reef_attribution as ra
from web.field import reef_timeline as rt


class _Face:
    def __init__(self, alliance, letters, center, normal):
        self.alliance, self.letters = alliance, letters
        self.center, self.normal = np.asarray(center, float), np.asarray(normal, float)


def blue_reef(cam=(8.67, -6.68, 4.19)):
    c = np.array([4.49, 4.026])
    faces = []
    for letters, ang in zip(("AB", "CD", "EF", "GH", "IJ", "KL"), (180, 240, 300, 0, 60, 120)):
        n = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        faces.append(_Face("blue", letters, [*(c + 0.831 * n), 0.31], [*n, 0.0]))
    return ra.Reef.from_faces(faces, "blue", cam)


def path_rows(tid, team, pts, t0=0.0, dt=0.1, state="visible", alliance="blue"):
    """Rows along straight segments between waypoints [(t, x, y)]."""
    rows = []
    for (ta, xa, ya), (tb, xb, yb) in zip(pts, pts[1:]):
        for t in np.arange(ta, tb, dt):
            a = (t - ta) / (tb - ta)
            rows.append((round(t, 3), tid, alliance, team, xa + a * (xb - xa), ya + a * (yb - ya), state))
    return rows


def test_reef_path_goes_around():
    reef = blue_reef()
    a, b = np.array([2.6, 4.026]), np.array([6.4, 4.026])          # straight line through the REEF
    d = reef.path(a, b)
    assert d > 3.8 + 0.3
    assert d < 3.8 * 1.6
    assert reef.path([2.6, 6.0], [6.4, 6.0]) == pytest.approx(3.8, abs=1e-6)   # clear of it
    assert reef.hidden["AB"] and reef.hidden["IJ"] and not reef.hidden["CD"]


def test_pose_fit_prefers_the_right_face():
    reef = blue_reef()
    p = reef.pose("GH")
    assert reef.pose_fit(p[None], "GH")[0] == pytest.approx(1.0)
    assert reef.pose_fit(p[None], "IJ")[0] < 0.05
    assert reef.pose_fit(reef.center[None], "GH")[0] == 0.0          # behind the face


def test_team_tracks_share_samples_near_a_label_change():
    rows = [(t / 10, "B1", "blue", "2080" if t < 50 else "7421", 1.0, 1.0, "visible") for t in range(100)]
    tt = ra.TeamTracks(rows, {"blue": ["2080", "7421", "2470"]})
    a, b = tt.get("2080"), tt.get("7421")
    # Far from the change: one owner, full trust; near it: shared.
    assert a["trust"][a["t"] == 1.0][0] > 0.9
    near_a = a["trust"][np.isclose(a["t"], 5.0)]
    near_b = b["trust"][np.isclose(b["t"], 5.0)]
    assert len(near_a) and len(near_b) and 0.2 < near_a[0] < 0.8 and 0.2 < near_b[0] < 0.8


def _solve(rows, events, lineup=("2080", "7421", "2470")):
    tt = ra.TeamTracks(rows, {"blue": list(lineup)})
    return ra.solve_alliance(events, list(lineup), tt, blue_reef(), ra.Params())


def test_seen_scorer_is_confident():
    reef = blue_reef()
    p = reef.pose("GH")
    rows = path_rows("B1", "2080", [(0, 8, 2), (4, *p), (6, *p), (9, 8, 2)])
    rows += path_rows("B2", "7421", [(0, 1.5, 7.0), (9, 1.6, 7.0)])
    rows += path_rows("B3", "2470", [(0, 7.0, 7.0), (9, 7.1, 7.0)])
    r = _solve(rows, [{"t": 5.2, "face": "GH", "conf_level": "high", "back": False}])[0]
    assert r["best_guess"] == "2080" and r["status"] == "confident"
    assert r["evidence"]["2080"]["how"] == "seen"


def test_hidden_scorer_found_by_bridging_the_gap():
    # 2080 drives behind the REEF toward the AB face (hidden from the main
    # camera), vanishes for 5 s and comes back out; the others are seen far away.
    reef = blue_reef()
    p = reef.pose("AB")
    rows = path_rows("B1", "2080", [(0, 2.0, 1.2), (3.0, 2.3, 2.6)])
    rows += path_rows("B1", "2080", [(8.0, 2.3, 5.4), (11, 2.0, 7.0)])
    rows += path_rows("B2", "7421", [(0, 7.5, 1.0), (11, 7.6, 1.0)])
    rows += path_rows("B3", "2470", [(0, 7.5, 7.0), (11, 7.4, 7.0)])
    r = _solve(rows, [{"t": 7.0, "face": "AB", "conf_level": "low", "back": True}])[0]
    assert r["best_guess"] == "2080"
    assert r["evidence"]["2080"]["how"] == "bridged"
    assert r["evidence"]["7421"]["E"] < 0.05


def test_one_robot_cannot_score_twice_in_a_second():
    # 2080 sits at GH through both fills; 7421 is near EF, less squarely.
    reef = blue_reef()
    gh, ef = reef.pose("GH"), reef.pose("EF")
    rows = path_rows("B1", "2080", [(0, *gh), (10, *gh)])
    off = ef + np.array([0.25, -0.25])
    rows += path_rows("B2", "7421", [(0, *off), (10, *off)])
    rows += path_rows("B3", "2470", [(0, 1.0, 7.0), (10, 1.0, 7.0)])
    ev = [{"t": 5.0, "face": "GH", "conf_level": "high", "back": False},
          {"t": 5.6, "face": "EF", "conf_level": "high", "back": False}]
    r = _solve(rows, ev)
    assert r[0]["best_guess"] == "2080" and r[1]["best_guess"] == "7421"


def test_reload_between_placements():
    reef = blue_reef()
    gh = reef.pose("GH")
    st = np.array(ra.CORAL_STATIONS["blue"][0]) + [0.6, 0.6]
    rows = path_rows("B1", "2080", [(0, *gh), (2, *gh), (5, *st), (6, *st), (9, *gh), (11, *gh)])
    tt = ra.TeamTracks(rows, {"blue": ["2080"]})
    e1 = {"t": 1.0, "face": "GH", "conf_level": "high", "back": False}
    e2 = {"t": 10.0, "face": "GH", "conf_level": "high", "back": False}
    pen, why = ra.pair_penalty("2080", e1, 1.0, e2, 10.0, tt, reef, ra.Params())
    assert pen == 0.0 and why == "station"
    rows2 = path_rows("B1", "2080", [(0, *gh), (11, *gh)])              # parked: no reload
    pen2, why2 = ra.pair_penalty("2080", e1, 1.0, e2, 10.0, ra.TeamTracks(rows2, {"blue": ["2080"]}),
                                 reef, ra.Params())
    assert pen2 < 0 and why2 == "no reload seen"


def test_clock_map_follows_an_off_rate_broadcast_clock():
    fps = 30.0
    # AUTO 0:15 -> 0:01 at 1 s/s from t=10, then 2:15 at t=26, counting at 0.97 s/s.
    samples = []
    for f in range(0, int(180 * fps), 15):
        t = f / fps
        if t < 10:
            v = 15
        elif t < 26:
            v = max(1, int(np.ceil(15 - (t - 10))))
        elif t < 28:
            v = 135
        else:
            v = max(0, int(np.ceil(135 - 0.97 * (t - 28) - 1e-9)))
        samples.append((f, v))
    samples[100] = (samples[100][0], 7)                 # an OCR misread
    cm = rt.ClockMap(samples, fps)
    per = rt.Periods(auto_start=10.0, auto_end=25.0, teleop_start=28.0, match_end=167.0, fps=fps, clock_map=cm)
    late = 28 + 120 / 0.97                              # broadcast shows 0:15 left here
    assert per.clock(late) in ("T 0:15", "T 0:16")
    assert per.model_clock(late) not in ("T 0:15", "T 0:16")   # the 1 s/s model has drifted
    assert per.clock(25.6) == "A 0:01"                  # 0:01 is held up to the jump
    assert per.clock(26.5) == "T 2:15"


def test_longest_nonincreasing_drops_misreads():
    pts = [(0, 10), (1, 9), (2, 30), (3, 8), (4, 2), (5, 7), (6, 6)]
    keep = rt._longest_nonincreasing(pts)
    assert [v for _, v in keep] == [10, 9, 8, 7, 6]
