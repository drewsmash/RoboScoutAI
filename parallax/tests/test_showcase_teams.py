"""Team-page extras for the showcase (scripts/showcase_teams.py): picking photos
and highlight moments, clip geometry, the facts text and the cross-event index."""
from __future__ import annotations

from types import SimpleNamespace

from scripts import publish_showcase as P
from scripts import showcase_teams as T
from showcase.storage import LocalStorage


def row(frame, box=(100, 100, 200, 220), clear=1, src="d", score=0.99, conf=1, speed=0.2,
        t=10.0, period="t"):
    return [frame, *box, clear, src, score, conf, speed, t, period]


# ------------------------------------------------------------------ scan
def test_scan_rows_boxes_segments_and_clear():
    samples = [SimpleNamespace(frame_num=f, slot="R1", confirmed=True, x=1.0 + i * 0.1, y=2.0,
                               t_match=i * 0.1, period="teleop") for i, f in enumerate((60, 66, 72))]
    md = SimpleNamespace(
        teams={254: SimpleNamespace(samples=samples, alliance="red")},
        identity_segments=[{"slot": "R1", "start_frame": 60, "end_frame": 66, "team": 254,
                            "confirmed": True, "score": 0.98, "source": "window_digits"},
                           {"slot": "R1", "start_frame": 72, "end_frame": 90, "team": 1678,
                            "confirmed": True, "score": 0.99, "source": "window_digits"}])
    lines = [
        {"frame_num": 60, "main": [{"slot": "R1", "box": [100, 100, 200, 200]},
                                   {"slot": "B2", "box": [600, 100, 700, 200]}]},
        {"frame_num": 66, "main": [{"slot": "R1", "box": [110, 100, 210, 200]},
                                   {"slot": "B2", "box": [205, 100, 300, 200]}]},     # touching
        {"frame_num": 72, "main": [{"slot": "R1", "box": [120, 100, 220, 200]}]},
        {"frame_num": 78, "main": [{"slot": "R1", "box": [130, 100, 230, 200], "ghost": True}]},
    ]
    rows = T.scan_rows(md, lines, (1920, 720))[254]
    assert [x[T.R_FRAME] for x in rows] == [60, 66, 72]
    assert [x[T.R_CLEAR] for x in rows] == [1, 0, 1]
    assert rows[0][T.R_SRC] == "d" and rows[0][T.R_SCORE] == 0.98
    assert rows[2][T.R_SRC] == "n"          # that stretch of the slot belongs to another team
    assert rows[1][T.R_SPEED] == 1.0        # 0.1 m in 0.1 s


def test_box_clear_edges_and_neighbours():
    assert T.box_clear([100, 100, 200, 200], [], (1920, 720))
    assert not T.box_clear([2, 100, 90, 200], [], (1920, 720))                    # at the edge
    assert not T.box_clear([100, 100, 200, 200], [[205, 100, 300, 200]], (1920, 720))
    assert T.box_clear([100, 100, 200, 200], [[230, 100, 300, 200]], (1920, 720))


# ------------------------------------------------------------------ photos
def test_photo_ok_gates():
    assert T.photo_ok(row(1))
    assert not T.photo_ok(row(1, clear=0))
    assert not T.photo_ok(row(1, src="f"))              # label was filled in, not read
    assert not T.photo_ok(row(1, score=0.9))
    assert not T.photo_ok(row(1, conf=0))
    assert not T.photo_ok(row(1, box=(100, 100, 150, 160)))        # too small
    assert not T.photo_ok(row(1, box=(100, 100, 200, 300)))        # too tall: two robots
    assert not T.photo_ok(row(1, speed=3.5))
    assert T.photo_ok(row(1, speed=None))


def test_photo_candidates_spaced_and_ranked():
    rows = [row(600, box=(0 + 100, 100, 200, 200)), row(630, box=(100, 100, 260, 300)),
            row(1200, box=(100, 100, 220, 240)), row(1800, box=(100, 100, 210, 230), speed=1.9),
            row(2400, box=(100, 100, 215, 235))]
    got = T.photo_candidates(rows, fps=60.0, per_match=3, min_apart_s=6.0)
    assert [x[T.R_FRAME] for x in got] == [630, 1200, 2400]      # 600 is within 6 s of 630


def test_photo_candidates_avoid_a_box_that_leaps():
    """A box parked on field equipment, then snapped back to the robot: no photo near the leap."""
    parked = [row(f, box=(758, 556, 966, 702)) for f in range(7500, 7656, 12)]
    back = [row(f, box=(1052, 334, 1242, 560)) for f in range(7656, 7800, 12)]
    later = [row(f, box=(1052, 334, 1242, 560)) for f in range(7800, 8400, 12)]
    assert T.box_leaps(parked + back + later, fps=60.0) == [7656]
    got = T.photo_candidates(parked + back + later, fps=60.0, per_match=3, min_apart_s=2.0)
    assert got and all(abs(x[T.R_FRAME] - 7656) > 1.5 * 60 for x in got)
    assert T.box_leaps(parked, fps=60.0) == []
    grown = [row(600, box=(100, 100, 200, 200)), row(612, box=(100, 100, 200, 300))]   # twice as tall at once
    assert T.box_leaps(grown, fps=60.0) == [612]


def cand(quality, camera="main", zone=0, box=(100, 100, 200, 220), frame=60, person=0.0,
         match_key="a", bounds=(1920, 720)):
    return {"match_key": match_key, "quality": quality, "camera": camera, "zone": zone,
            "person": person, "row": row(frame, box=box), "bounds": list(bounds), "origin": [0, 0]}


def test_pick_photos_takes_one_per_view_main_and_corner_in_turn():
    left, mid, right = (100, 300, 200, 420), (900, 300, 1000, 420), (1700, 300, 1800, 420)
    scored = [cand(9, zone=0, box=left), cand(8.5, zone=0, box=(140, 300, 240, 420), match_key="b"),
              cand(7, zone=1, box=mid), cand(6, zone=2, box=right),
              cand(50, "corner_left", box=(300, 150, 480, 280), bounds=(960, 377)),
              cand(40, "corner_left", box=(500, 150, 680, 280), bounds=(960, 377), match_key="b"),
              cand(30, "corner_right", box=(300, 150, 480, 280), bounds=(960, 377))]
    got = T.pick_photos(scored)
    assert [(T.photo_view(c), c["quality"]) for c in got] == [
        (("main", 0), 9), (("corner_left", 0), 50), (("main", 1), 7), (("corner_right", 0), 30),
        (("main", 2), 6)]                      # the second-best of a view is never added
    assert [c["quality"] for c in T.pick_photos(scored, n=2)] == [9, 50]


def test_pick_photos_wants_main_views_from_different_sides():
    """The best of two zones can sit either side of the line between them: one view."""
    scored = [cand(9, zone=0, box=(560, 300, 640, 400)),
              cand(8, zone=1, box=(650, 300, 730, 400)),            # 90 px from the first
              cand(5, zone=1, box=(1100, 300, 1180, 400)),
              cand(4, zone=2, box=(1700, 300, 1780, 400))]
    assert [c["quality"] for c in T.pick_photos(scored)] == [9, 5, 4]


def test_pick_photos_keeps_people_and_weak_ones_as_a_last_resort():
    scored = [cand(9, zone=0), cand(8, zone=1, box=(900, 300, 1000, 420), person=0.3),
              cand(2, zone=2, box=(1700, 300, 1800, 420))]
    got = T.pick_photos(scored)                   # only one clean view: the next best fills in
    assert [c["quality"] for c in got] == [9, 8]
    clean = scored + [cand(7, "corner_left", bounds=(960, 377))]
    assert [c["quality"] for c in T.pick_photos(clean)] == [9, 7]   # two clean views: no last resort
    # a second photo of the only view is taken from another spot before the same one
    same = [cand(9, zone=0), cand(8, zone=0, box=(105, 100, 205, 220), match_key="b"),
            cand(6, zone=0, box=(480, 300, 580, 420))]
    assert [c["quality"] for c in T.pick_photos(same)] == [9, 6]
    assert [c["quality"] for c in T.pick_photos(same[:2])] == [9, 8]
    assert T.same_spot(same[0], same[1]) and not T.same_spot(same[0], same[2])
    assert T.pick_photos([]) == []
    # the weak floor is per camera kind: a corner photo is not weak next to a big main one
    mixed = [cand(100, zone=0), cand(10, "corner_left", bounds=(960, 377))]
    assert [c["quality"] for c in T.pick_photos(mixed)] == [100, 10]


def test_person_share_counts_only_people_in_front():
    box = [100, 100, 200, 200]
    assert T.person_share([], box) == 0.0
    assert T.person_share([[150, 120, 260, 260]], box) == 0.4        # reaches below the robot: in front
    assert T.person_share([[150, 20, 260, 160]], box) == 0.0         # stands higher up: behind it
    assert T.person_share([[300, 100, 380, 300]], box) == 0.0        # beside it


def test_corner_rows_views_and_candidates():
    samples = [SimpleNamespace(frame_num=f, slot="R1", confirmed=True, x=1.0, y=2.0,
                               t_match=i * 0.1, period="teleop") for i, f in enumerate((60, 66, 600))]
    md = SimpleNamespace(
        teams={254: SimpleNamespace(samples=samples, alliance="red")},
        identity_segments=[{"slot": "R1", "start_frame": 0, "end_frame": 999, "team": 254,
                            "confirmed": True, "score": 0.98, "source": "window_digits"}])
    views = {"corner_left": {"crop": [0, 703, 960, 377], "masks": [[500, 280, 460, 97]]}}
    lines = [
        {"frame_num": 60, "main": [{"slot": "R1", "box": [100, 300, 200, 420]}],
         "corners": {"corner_left": [{"slot": "R1", "box": [200, 60, 380, 180]},
                                     {"slot": None, "box": [600, 60, 700, 150]}],
                     "corner_right": [{"slot": "R1", "box": [200, 60, 380, 180]}]}},     # not a known view
        {"frame_num": 66, "main": [{"slot": "R1", "box": [100, 300, 200, 420]}],
         "corners": {"corner_left": [{"slot": "R1", "box": [200, 60, 380, 180]},
                                     {"slot": "R1", "box": [500, 60, 600, 180]}]}},      # two boxes, one slot
        {"frame_num": 600, "main": [{"slot": "R1", "box": [100, 300, 200, 420]}],
         "corners": {"corner_left": [{"slot": "R1", "box": [560, 190, 740, 310]}]}},
    ]
    rows, corner = T.scan_all(md, lines, (1920, 720), views)
    assert [x[T.R_FRAME] for x in rows[254]] == [60, 66, 600]
    assert list(corner) == ["corner_left"]
    assert [x[T.R_FRAME] for x in corner["corner_left"][254]] == [60, 600]
    assert T.scan_rows(md, lines, (1920, 720)) == rows
    scan = {"main_size": [1920, 720], "teams": rows, "views": views, "corners": corner}
    got = T.match_candidates(scan, 254, fps=60.0)
    assert [(c["camera"], c["zone"], c["row"][T.R_FRAME]) for c in got] == [
        ("main", 0, 60), ("main", 0, 600), ("corner_left", 0, 60)]   # frame 600's corner crop would
    box, rect = T.photo_geometry(got[2])                              # take in the overlay
    assert box == [200.0, 763.0, 380.0, 883.0]           # moved into the composite frame
    assert rect[1] >= 703 and rect[1] + rect[2] <= 703 + 377 and rect[2] == 261


def test_corner_photo_ok_and_zones_and_overlay_share():
    assert T.corner_photo_ok(row(1, box=(100, 100, 280, 220)))               # wide and low is normal
    assert not T.corner_photo_ok(row(1, box=(100, 100, 160, 150)))           # too small
    assert not T.corner_photo_ok(row(1, box=(100, 100, 280, 220), speed=1.8))
    assert not T.corner_photo_ok(row(1, box=(100, 100, 280, 220), src="f"))
    assert [T.view_zone(row(1, box=(x, 0, x + 100, 100)), 1920) for x in (0, 800, 1820)] == [0, 1, 2]
    assert T.overlay_share((0, 0, 100), [[50, 0, 100, 100]]) == 0.5
    assert T.overlay_share((0, 0, 100), [[200, 0, 50, 50]]) == 0.0


def test_comb_score_tells_torn_frames_from_clean_ones():
    import numpy as np
    yy, xx = np.mgrid[0:120, 0:160]
    smooth = 128 + 80 * np.sin(yy / 9.0 + xx / 13.0)                      # varies slowly down the rows
    clean = np.clip(np.dstack([smooth] * 3), 0, 255).astype(np.uint8)
    torn = clean.copy()
    torn[1::2] = np.roll(torn[1::2], 24, axis=1)                          # the second field, shifted
    torn[1::2, :, :] = np.clip(torn[1::2].astype(int) + 60, 0, 255)
    assert T.comb_score(clean) < T.COMB_CLEAN < T.COMB_BAD < T.comb_score(torn)
    assert T.comb_score(T.one_field(torn)) < T.COMB_CLEAN                  # one field: no tearing left
    assert T.one_field(torn).shape == torn.shape
    assert T.comb_score(clean[:4]) == 0.0                                  # too small to judge


def test_comb_factor_scales_between_clean_and_torn():
    assert T.comb_factor(None) == 1.0 and T.comb_factor(0.54) == 1.0
    assert abs(T.comb_factor(5.0) - T.COMB_WORST_FACTOR) < 1e-9
    mid = T.comb_factor((T.COMB_CLEAN + T.COMB_BAD) / 2)
    assert T.COMB_WORST_FACTOR < mid < 1.0


def test_photo_crop_rect_stays_inside():
    x, y, side = T.photo_crop_rect([10, 600, 110, 700], (1920, 720))
    assert side == 145 and x == 0 and y == 720 - 145
    assert T.photo_crop_rect([900, 300, 1000, 380], (1920, 720)) == (878, 268, 145)


# ------------------------------------------------------------------ moments
def match_doc(shots=(), robots=()):
    return {"source": {"fps": 60.0}, "shots": list(shots), "robots": list(robots),
            "phases": [{"phase": "auto", "start_frame": 600, "end_frame": 1800}],
            "frame_range": [540, 10600]}


def test_volley_moments_most_balls_first():
    shots = [{"team_number": 254, "kind": "shot", "start_frame": 3000, "end_frame": 3120, "balls": 9,
              "pos": [3.0, 4.0], "target": [4.6, 4.0]},
             {"team_number": 254, "kind": "shot", "start_frame": 5000, "end_frame": 5180, "balls": 21,
              "pos": [2.0, 4.0], "target": [4.6, 4.0]},
             {"team_number": 254, "kind": "shot", "start_frame": 6000, "end_frame": 6060, "balls": 2},
             {"team_number": 254, "kind": "pass", "start_frame": 7000, "end_frame": 7090, "balls": 4},
             {"team_number": 1678, "kind": "shot", "start_frame": 8000, "end_frame": 8100, "balls": 30}]
    got = T.volley_moments(match_doc(shots), 254, "shot")
    assert [m["stats"]["balls"] for m in got] == [21, 9]
    assert got[0]["core"] == [5000, 5180] and got[0]["f0"] == 4940 and got[0]["f1"] == 5270
    assert got[0]["stats"] == {"balls": 21, "duration_s": 3.0, "distance_m": 2.6}
    assert [m["kind"] for m in T.volley_moments(match_doc(shots), 254, "pass")] == ["pass"]


def test_sprint_moments_skips_identity_jumps():
    frames = list(range(1000, 1000 + 6 * 60, 6))                      # 6 s at 10 Hz
    xs = [1.0 + 0.1 * i if i < 30 else 4.0 + 0.3 * (i - 30) for i in range(60)]    # 1 m/s then 3 m/s
    xs[55:] = [x + 5.0 for x in xs[55:]]                               # a 5 m jump at sample 55
    robot = {"frame": frames, "x": xs, "y": [2.0] * 60, "segments": [[0, 59]]}
    got = T.sprint_moments(robot, 60.0)
    assert len(got) == 1
    m = got[0]
    assert m["stats"]["speed_mps"] == 3.0
    a, b = (m["core"][0] - 1000) // 6, (m["core"][1] - 1000) // 6
    assert not (a < 55 <= b)                                           # the window avoids the jump


def test_clamp_window_and_coverage_and_jumps():
    m = T.clamp_window({"f0": 1000, "f1": 1060, "core": [1020, 1040]}, 60.0, [900, 5000])
    assert m["f1"] - m["f0"] == 240 and m["f0"] == 910
    long = T.clamp_window({"f0": 1000, "f1": 2500, "core": [1000, 2500]}, 60.0, None)
    assert long["f0"] == 1000 and long["f1"] == 1000 + 9 * 60
    rows = [row(f, box=(100 + i * 4, 100, 200 + i * 4, 200)) for i, f in enumerate(range(1000, 1300, 6))]
    assert T.window_coverage(rows, 1000, 1294, 6) == 1.0
    assert T.window_coverage(rows[::2], 1000, 1294, 6) < 0.55
    assert T.window_jumps(rows, 1000, 1300, 60.0) == 0
    rows[20] = row(rows[20][0], box=(900, 100, 1000, 200))             # the label hops to another robot
    assert T.window_jumps(rows, 1000, 1300, 60.0) == 2


def test_choose_highlights_prefers_fresh_matches_and_no_overlap():
    cands = {"volley": [{"kind": "volley", "match_key": "a", "f0": 100, "f1": 400, "value": 9}],
             "sprint": [{"kind": "sprint", "match_key": "a", "f0": 300, "f1": 500, "value": 5},   # overlaps
                        {"kind": "sprint", "match_key": "a", "f0": 900, "f1": 1100, "value": 4},
                        {"kind": "sprint", "match_key": "b", "f0": 50, "f1": 300, "value": 3}],
             "auto": []}
    got = T.choose_highlights(cands, ("volley", "sprint", "auto"))
    assert [(m["kind"], m["match_key"], m["f0"]) for m in got] == [("volley", "a", 100), ("sprint", "b", 50)]
    assert T.highlight_order({"role_profile": "feeder"})[0] == "pass"


def test_choose_highlights_keeps_the_three_most_notable_kinds():
    mk = lambda kind, i: [{"kind": kind, "match_key": f"m{i}", "f0": 0, "f1": 100, "value": 1}]   # noqa: E731
    cands = {k: mk(k, i) for i, k in enumerate(("volley", "crossing", "sprint", "auto", "pass"))}
    order = ("volley", "crossing", "sprint", "auto", "pass")
    assert [m["kind"] for m in T.choose_highlights(cands, order)] == ["volley", "crossing", "sprint"]
    # the main job leads even when it ranks low; then the kinds the team stands out in
    stand = {"volley": 0.1, "crossing": 0.2, "sprint": 0.9, "auto": 0.5, "pass": 0.95}
    got = T.choose_highlights(cands, order, standings=stand)
    assert [m["kind"] for m in got] == ["volley", "pass", "sprint"]
    assert len(got) == T.N_CLIPS == 3 and T.CLIP_MAX_S <= T.CLIP_LIMIT_S == 15.0
    del cands["volley"]
    assert [m["kind"] for m in T.choose_highlights(cands, order, standings=stand)] == ["pass", "sprint", "auto"]


def test_standing_ranks_a_teams_best_among_the_events():
    assert T.standing(9, [3, 9, 5, 7]) == (1, 1.0)
    assert T.standing(5, [3, 9, 5, 7]) == (3, 0.5)
    assert T.standing(5, [5, 5, 9]) == (2, 2 / 3)          # ties share the better rank
    assert T.standing(1, []) == (1, 0.0)


def test_highlight_text_gives_a_top_ten_rank():
    m = {"kind": "sprint", "label": "Qual 8", "stats": {"distance_m": 9.0, "duration_s": 2.0, "speed_mps": 4.5}}
    assert T.highlight_text(m, 254)[1] == "9 m in 2 s, about 4.5 m/s. Qual 8."
    assert T.highlight_text({**m, "rank": 2, "ranked": 74}, 254)[1].endswith("Qual 8. Ranks 2nd of 74 teams.")
    assert T.highlight_text({**m, "rank": 11, "ranked": 74}, 254)[1].endswith("Qual 8.")
    auto = {"kind": "auto", "label": "Qual 8", "rank": 1, "ranked": 74,
            "stats": {"routine_n": 5, "autos": 9, "clip_s": 8.0}}
    assert "Ranks" not in T.highlight_text(auto, 254)[1]


def test_highlight_text():
    title, cap = T.highlight_text({"kind": "volley", "label": "Qual 8",
                                   "stats": {"balls": 21, "duration_s": 3.0, "distance_m": 2.6}}, 254)
    assert title == "Biggest volley" and cap == "21 balls shot in 3 s from 2.6 m out. Qual 8."
    title, cap = T.highlight_text({"kind": "crossing", "label": "Final 1",
                                   "stats": {"lane": "trench", "duration_s": 0.7}}, 254)
    assert title == "Under the trench" and "under the trench in 0.7 s. Final 1." in cap


# ------------------------------------------------------------------ clip geometry
def test_interp_boxes_interpolates_and_drops_long_gaps():
    rows = [row(1000, box=(100, 100, 200, 200)), row(1006, box=(112, 100, 212, 200)),
            row(1100, box=(500, 100, 600, 200))]
    got = T.interp_boxes(rows, 1000, 1010, 2)
    assert got[1000] == [100, 100, 200, 200]
    assert got[1002] == [104, 100, 204, 200]
    assert got[1008] is None                # 94 source frames to the next box: not held


def test_clip_crop_is_16_9_inside_the_view_or_the_whole_view():
    box = [900, 300, 1000, 400]
    x, y, w, h = T.clip_crop([box], [], (1920, 720))
    assert abs(w / h - 16 / 9) < 0.02 and w >= T.CLIP_MIN_CROP_W
    assert x >= 0 and y >= 0 and x + w <= 1920 and y + h <= 720
    assert x <= 900 and x + w >= 1000 and y <= 300 and y + h >= 400
    wide = [[100, 300, 200, 400], [1700, 300, 1800, 400]]
    assert T.clip_crop(wide, [], (1920, 720)) == (0, 0, 1920, 720)


def test_team_balls_only_direct_main_view_events_in_the_window():
    doc = {"ball_tracking": {"events": [
        {"robot": "254", "t_launch": 10.0, "t_end": 11.0, "kind": "shooting", "hub_bound": True,
         "obs": [[0, 100, 100], [100, 110, 90]]},
        {"robot": "R2", "t_launch": 10.2, "t_end": 11.0, "kind": "shooting", "hub_bound": True,
         "obs": [[0, 1, 1], [100, 2, 2]]},
        {"robot": "254", "t_launch": 10.4, "t_end": 11.0, "kind": "airborne", "hub_bound": False,
         "obs": [[0, 1, 1], [100, 2, 2]]},
        {"robot": "254", "t_launch": 30.0, "t_end": 31.0, "kind": "passing",
         "obs": [[0, 1, 1], [100, 2, 2]]}]}}
    got = T.team_balls(doc, 254, 9.0, 12.0)
    assert len(got) == 1 and got[0]["kind"] == "shot" and got[0]["t0"] == 10.0
    assert T.team_balls(doc, 254, 29.0, 32.0)[0]["kind"] == "pass"
    assert T.team_balls(None, 254, 0, 100) == []


# ------------------------------------------------------------------ facts
TEAM_DOC = {
    "summary": {"team_number": 254, "n_matches": 14, "points_per_match": 266.2, "shots_per_match": 210.4,
                "peak_fire_rate_bps": 37.0, "role_profile": "scorer", "intake_balls_per_match": 181.0,
                "avg_speed_mps": 1.21, "max_sustained_mps": 3.3, "moving_frac": 0.58,
                "cycles_per_min": 2.3, "opp_side_frac": 0.01,
                "archetype": {"height_class": "trench", "height_in": 21.6, "height_range_in": None,
                              "crossings": 132, "trench_crossings": 57, "bump_crossings": 69,
                              "shooter": "drum", "side_by_side_rel": 2.08}},
    "ranks": {"points_per_match": 1, "peak_fire_rate_bps": 2, "avg_speed_mps": 12,
              "cycles_per_min": 23, "intake_balls_per_match": 3, "opp_side_frac": 61},
    "n_ranked": 74,
    "shooting": {"dist_bins_m": [0, 1, 2, 3, 4, 5, 6, 7], "shoot_dist_hist": [0, 3, 40, 51, 9, 1, 0, 0]},
    "auto": {"clusters": [{"id": 0, "n": 6}, {"id": 1, "n": 3}],
             "paths": [{"match_key": f"e_qm{i}", "cluster": 0} for i in range(11)]},
    "matches": [{"label": "Qual 8", "points": 135.1, "shots": 128},
                {"label": "Final 1", "points": 301.9, "shots": 250},
                {"label": "Qual 20", "points": None, "shots": None},
                {"label": "Qual 31", "points": 200.0, "shots": 190}],
}


def test_team_facts_sentences():
    facts = {f["key"]: f["text"] for f in T.team_facts(TEAM_DOC)}
    assert list(facts) == ["build", "shooter", "scoring", "fire_rate", "range", "intake", "driving",
                           "cycles", "far_side", "auto", "best_match"]
    assert facts["build"] == ("A low robot: 57 of its 132 barrier crossings went under the trench, "
                              "and it measures about 22 in tall.")
    assert "2.08 times as often" in facts["shooter"]
    assert facts["scoring"] == ("Mostly a scorer: about 266 HUB points a match (1st of 74 teams) "
                                "from about 210 tracked shots.")
    assert facts["fire_rate"] == "At its fastest it launches 37 balls in one second (2nd of 74 teams)."
    assert facts["range"] == "Shoots most often from 3 to 4 m from the HUB (49% of its shots)."
    assert facts["driving"] == ("Averages 1.2 m/s (12th of 74 teams) and holds 3.3 m/s at full speed; "
                                "on the move 58% of the time.")
    assert facts["far_side"].startswith("Stays on its own side")
    assert facts["auto"] == "Has 2 repeatable auto routines; its favourite ran in 6 of 11 tracked autos."
    assert facts["best_match"] == "Final 1: 302 HUB points from 250 shots."


def test_team_facts_leaves_out_what_is_unknown():
    assert T.team_facts({"summary": {"team_number": 1}}) == []
    doc = {"summary": {"archetype": {"height_class": None, "shooter": None, "crossings": 3},
                       "opp_side_frac": 0.31, "points_per_match": None},
           "ranks": {"opp_side_frac": 2}, "n_ranked": 40}
    facts = T.team_facts(doc)
    assert [f["key"] for f in facts] == ["far_side"]
    assert facts[0]["text"] == ("Spends 31% of teleop on the opponent's side of the field "
                                "(2nd of 40 teams).")
    assert T.height_text({"height_range_in": [27.2, 29.0], "height_in": 28}) == "27 to 29 in"
    assert T._ord(11) == "11th" and T._ord(22) == "22nd" and T._ord(113) == "113th" and T._ord(3) == "3rd"


# ------------------------------------------------------------------ team index
def _event(key, name, date):
    return {"event_key": key, "name": name, "year": 2026, "start_date": date, "end_date": date}


def test_build_team_index_orders_and_notes():
    a = T.index_event_entry(_event("2026b", "Beach Blitz", "2026-10-30"),
                            {"summary": {"archetype": {"height_class": "bump", "shooter": "drum"}},
                             "ranks": {"points_per_match": 3}, "n_ranked": 40,
                             "matches": [{"match_key": "2026b_qm1", "label": "Qual 1", "points": 50.0,
                                          "shots": 40, "alliance": "red"}]})
    b = T.index_event_entry(_event("2026a", "State Champs", "2026-04-09"),
                            {"summary": {"archetype": {"height_class": "trench", "shooter": "drum"}}})
    idx = T.build_team_index(254, [a, b], "now")
    assert [e["event_key"] for e in idx["events"]] == ["2026a", "2026b"]
    assert idx["events"][1]["matches"] == [{"match_key": "2026b_qm1", "label": "Qual 1", "points": 50.0,
                                            "shots": 40, "avg_speed_mps": None, "cycles": None,
                                            "tracked_s": None}]
    assert idx["notes"] == [
        "Its build read changed: a low, trench-height robot at State Champs, then a tall robot "
        "that goes over the bump at Beach Blitz.",
        "Read as a multi-ball (drum-style) shooter at both events."]
    assert T.build_team_index(254, [a], "now")["notes"] == []


def test_archetype_notes_say_where_a_read_was_not_clear():
    def entry(key, name, date, arch):
        return T.index_event_entry(_event(key, name, date), {"summary": {"archetype": arch}})
    es = [entry("2026a", "FIRST State Champs presented by Acme", "2026-04-09", {"height_class": "bump", "shooter": "drum"}),
          entry("2026b", "Curie Division", "2026-04-29", {"height_class": "bump", "shooter": "drum"}),
          entry("2026c", "Beach Blitz presented by Someone", "2026-10-30", {"height_class": "bump", "shooter": None})]
    assert T.build_team_index(3128, es, "now")["notes"] == [
        "Read as a tall robot that goes over the bump at all 3 events.",
        "Read as a multi-ball (drum-style) shooter at 2 of 3 events; the shooter was not clear at Beach Blitz."]
    assert T.short_event_name("FIRST State Champs presented by Acme") == "State Champs"


def _published(st, event_key, name, date, teams):
    st.put_bytes(f"site/events/{event_key}/event.json",
                 P.dumps({**_event(event_key, name, date),
                          "teams": [{"team_number": t, "n_matches": 3} for t in teams]}))
    for t in teams:
        st.put_bytes(f"site/events/{event_key}/teams/{t}.json",
                     P.dumps({"summary": {"team_number": t, "n_matches": 3}, "ranks": {}, "n_ranked": 2,
                              "matches": []}))


def test_rebuild_team_indexes_writes_and_removes(tmp_path):
    st = LocalStorage(tmp_path)
    _published(st, "2026a", "A", "2026-04-09", [254, 1678])
    _published(st, "2026b", "B", "2026-10-30", [254])
    st.put_bytes("site/index.json", P.dumps({"events": [{"event_key": "2026a"}, {"event_key": "2026b"}]}))
    st.put_bytes("site/teams/9999.json", b"{}")                     # a team no longer published
    w = P.Writer(st)
    assert P.rebuild_team_indexes(st, w, lambda *_: None) == 2
    doc = P.read_json(st, "site/teams/254.json")
    assert doc["schema"] == "parallax.showcase.team_index"
    assert [e["event_key"] for e in doc["events"]] == ["2026a", "2026b"]
    assert len(P.read_json(st, "site/teams/1678.json")["events"]) == 1
    assert not st.exists("site/teams/9999.json")
    w2 = P.Writer(st)
    P.rebuild_team_indexes(st, w2, lambda *_: None)                  # nothing changed: nothing rewritten
    assert w2.stats["team index json"]["written"] == 0


def test_team_extras_carry_over_and_prune_leaves_team_media():
    old = {"photos": [{"url": "e/teams/254/photo1.jpg?v=1"}], "highlights": [{"kind": "volley"}],
           "facts": [{"key": "stale"}]}
    doc = P.with_team_extras(dict(TEAM_DOC), old)
    assert doc["photos"] == old["photos"] and doc["highlights"] == old["highlights"]
    assert doc["facts"][0]["key"] == "build"                         # facts are always rewritten
    assert P.with_team_extras(dict(TEAM_DOC), None)["photos"] == []
    keys = ["media/e/e_qm8/hud.mp4", "media/e/e_qm9/hud.mp4", "media/e/teams/254/photo1.jpg",
            "media/e/teams/254/clip_volley.mp4"]
    assert P.prune_keys(keys, "e", {"e_qm8"}) == ["media/e/e_qm9/hud.mp4"]
