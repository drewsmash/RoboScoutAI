"""Zone visitor rule of the 60 Hz airborne tracker (knob airborne_zone_visitor).

A robot standing in the OPPONENT's alliance zone (a defender) is only the origin
of balls that leave that zone. The backward trace picks the nearest box, so a
defender in contact with a shooter took that shooter's HUB shots; as the
defender's they were "passing" candidates, failed the pass gate and counted for
nobody. With the rule, such a ball that flies at the zone's HUB (and not on past
it) goes to the best home-alliance candidate as a hub-bound shot.
"""
from __future__ import annotations

import cv2
import numpy as np

from tests.test_fuel_launch import _make_side_cal
from web.field.airborne_ball_tracker import (
    AirborneBallTracker,
    AirborneTrackerConfig,
    CountedBallEvent,
    _BallTrack,
)
from web.field.floor_fuel import ViewSpec

L, W = 16.54, 8.07
AZ = 4.03


def _tracker(rule: bool = True, **cfg) -> AirborneBallTracker:
    return AirborneBallTracker(
        (L, W), [ViewSpec("main", _make_side_cal(L, W))],
        cfg=AirborneTrackerConfig(zone_visitor_rule=rule, **cfg), alliance_zone_x=AZ)


G_PX = 700.0


def _visitor_ball(tr: AirborneBallTracker, end_past: float = 0.0, lob: bool = False,
                  visitor_xy=(2.6, 3.4), cands=None) -> _BallTrack:
    """A finished track the backward trace gave to red 302 (standing in the blue
    zone); blue 5712 is the runner-up. A ballistic arc (image gravity G_PX) from
    2.2 hopper half-widths before the blue hub's centre and 3 half-heights below it.

    Default: it tops out before the hub and drops into the hopper after 0.9 s,
    tracked to ``end_past`` half-widths past the hub centre (0 = into the hopper).
    ``lob``: twice as fast sideways, so it crosses the hub still climbing (apex
    ~1 half-width past it); the track is lost after 0.3 s, well before the hub."""
    hu, hv, rx, ry = tr._hopper_regions["main"]["blue"]
    u0, v0 = hu - 2.2 * rx, hv + 3.0 * ry
    t_hub = 0.45 if lob else 0.9                       # when the arc is over the hub centre
    vu = 2.2 * rx / t_hub
    vv0 = (hv - v0 - 0.5 * G_PX * 0.9 ** 2) / 0.9      # same climb in both: apex after 0.67 s
    t_end = 0.3 if lob else (2.2 + end_past) * rx / vu
    t0 = 50.0
    pts = [(t0 + k / 60.0, u0 + vu * k / 60.0, v0 + vv0 * k / 60.0 + 0.5 * G_PX * (k / 60.0) ** 2)
           for k in range(int(round(t_end * 60)) + 1)]
    te = pts[-1][0] - t0
    ball = _BallTrack(track_id=1, view="main", u=pts[-1][1], v=pts[-1][2],
                      vu=vu, vv=vv0 + G_PX * te, g_px=G_PX, hits=len(pts),
                      t_first=t0, t_last=pts[-1][0], points=pts,
                      obs=[(t, u, v) for t, u, v in pts])
    ball.origin_robot, ball.origin_alliance, ball.origin_kind = "302", "red", "passing"
    ball.origin_cost, ball.origin_xy = 0.10, visitor_xy
    ball.origin_cands = cands if cands is not None else [
        ("302", 0.10, visitor_xy[0], visitor_xy[1], "red"),
        ("5712", 0.45, 2.2, 4.0, "blue"),
    ]
    tr._check_hopper_bound(ball, tr.views["main"])
    return ball


def test_hub_ball_of_a_visitor_goes_to_the_home_candidate_as_a_shot():
    tr = _tracker()
    ball = _visitor_ball(tr)
    assert ball.home_hub_dist <= 1.0 and not ball.hub_bound     # red's own hub is at the far end
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None
    assert (ev.robot, ev.alliance, ev.kind, ev.hub_bound) == ("5712", "blue", "shooting", True)
    assert ev.visitor == "302" and not ev.ambiguous
    assert ev.robot_pos == [2.2, 4.0] and ev.pass_gate is None  # a shot: never gated
    assert tr.zone_visitor_stats == {"hub_balls": 1, "reassigned": 1, "left_zone": 0,
                                     "no_home_candidate": 0}
    summ = tr.summary()
    assert summ["shots_by_robot"] == {"5712": 1} and summ["hub_balls_by_alliance"]["blue"] == 1
    assert summ["zone_visitor"]["reassigned"] == 1 and summ["zone_visitor"]["balls"] == 1
    d = ev.to_dict()
    assert d["visitor"] == "302" and CountedBallEvent.from_dict(d).visitor == "302"


def test_knob_off_keeps_the_ball_on_the_visitor_and_it_counts_for_nobody():
    tr = _tracker(rule=False)
    ev = tr._finalize_track(_visitor_ball(tr), tr.views["main"])
    assert ev is not None and ev.robot == "302" and ev.alliance == "red"
    assert ev.kind != "shooting" and ev.visitor is None          # the old result
    summ = tr.summary()
    assert summ["shots_by_robot"] == {} and "zone_visitor" not in summ
    assert "visitor" not in ev.to_dict()


def test_a_ball_seen_flying_on_past_the_hub_left_the_zone_and_stays_with_the_visitor():
    """A defender lobbing fuel out of the zone: the track does not end at the hub."""
    tr = _tracker()
    assert tr._hub_out_sign(tr.views["main"], "blue") == 1.0     # midfield is to the right of the blue hub
    assert tr._hub_out_sign(tr.views["main"], "red") == -1.0
    ev = tr._finalize_track(_visitor_ball(tr, end_past=2.5), tr.views["main"])
    assert ev is not None and ev.robot == "302" and ev.visitor is None
    assert tr.zone_visitor_stats["left_zone"] == 1 and tr.zone_visitor_stats["reassigned"] == 0


def test_a_ball_still_climbing_over_the_hub_left_the_zone_even_on_a_short_track():
    """Dense volleys break tracks early. This one ends before the hub, its path
    runs through the hopper ellipse, but its arc peaks past the hub: it is
    flying over, not dropping in, so it stays the visitor's."""
    tr = _tracker()
    ball = _visitor_ball(tr, lob=True)
    hu, _hv, rx, _ry = tr._hopper_regions["main"]["blue"]
    assert ball.home_hub_dist <= 1.0                             # bound for the hub by its path
    assert (ball.points[-1][1] - hu) / rx < 0.0                  # never seen past the hub
    assert (tr._arc_apex_u(ball) - hu) / rx > 0.9                # the arc tops out past it
    assert (tr._arc_apex_u(_visitor_ball(tr)) - hu) / rx < -0.3  # a shot tops out before it
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "302" and ev.visitor is None
    assert tr.zone_visitor_stats["left_zone"] == 1 and tr.zone_visitor_stats["reassigned"] == 0
    # the apex test off: only "seen past the hub" counts, and the ball is moved
    tr2 = _tracker(zone_visitor_apex_past_frac=99.0)
    ev2 = tr2._finalize_track(_visitor_ball(tr2, lob=True), tr2.views["main"])
    assert ev2 is not None and ev2.robot == "5712" and ev2.visitor == "302"


def test_without_a_home_candidate_nothing_changes():
    tr = _tracker()
    ball = _visitor_ball(tr, cands=[("302", 0.10, 2.6, 3.4, "red"), ("125", 0.60, 3.0, 5.0, "red")])
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "302" and ev.visitor is None
    assert tr.zone_visitor_stats["no_home_candidate"] == 1


def test_a_home_robot_far_outside_its_zone_is_not_a_shooter_candidate():
    tr = _tracker()
    ball = _visitor_ball(tr, cands=[("302", 0.10, 2.6, 3.4, "red"),
                                    ("5712", 0.45, AZ + 3.0, 4.0, "blue")])
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "302"
    assert tr.zone_visitor_stats["no_home_candidate"] == 1


def test_a_robot_outside_the_opponent_zone_is_not_a_visitor():
    """Red robot in the neutral zone: the rule does not look at its balls."""
    tr = _tracker()
    assert tr._visited_zone("red", 2.6) == "blue" and tr._visited_zone("blue", L - 2.6) == "red"
    assert tr._visited_zone("red", AZ + 0.8) == "blue"           # the shooting-zone edge
    assert tr._visited_zone("red", AZ + 1.0) is None
    assert tr._visited_zone("blue", 2.6) is None and tr._visited_zone(None, 2.6) is None
    ball = _visitor_ball(tr, visitor_xy=(6.5, 3.4))
    assert ball.home_hub_dist == 99.0
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "302"
    assert tr.zone_visitor_stats["hub_balls"] == 0


def test_two_close_home_candidates_make_the_moved_ball_ambiguous():
    tr = _tracker()
    ball = _visitor_ball(tr, cands=[("302", 0.10, 2.6, 3.4, "red"), ("5712", 0.45, 2.2, 4.0, "blue"),
                                    ("7421", 0.60, 2.4, 4.6, "blue")])
    ev = tr._finalize_track(ball, tr.views["main"])
    assert ev is not None and ev.robot == "5712" and ev.ambiguous


def test_a_moved_ball_is_deduplicated_against_the_home_robots_own_launch():
    """The rule runs before the fragment dedup: a moved ball starting at the
    same instant as a launch already counted for 5712 is its fragment / volley
    mate, not a second ball."""
    tr = _tracker()
    first = _visitor_ball(tr)
    assert tr._finalize_track(first, tr.views["main"]) is not None
    second = _visitor_ball(tr)
    second.track_id = 2
    assert tr._finalize_track(second, tr.views["main"]) is None
    assert len(tr.events) == 1 and tr.events[0].frag + tr.events[0].volley == 1
    zv = tr.summary()["zone_visitor"]
    assert zv["reassigned"] == 2 and zv["balls"] == 1            # tracks judged vs balls counted


def _render_shots(cal, launches, t_end: float, flight_s: float, fps: float = 60.0):
    """60 Hz frames of yellow balls on 3-D parabolas, each drawn for ``flight_s``
    after its launch (a ball that drops into the hub is gone; one lobbed out of
    the zone keeps flying)."""
    w, h = cal.image_size
    out = []
    for k in range(int(round(t_end * fps))):
        t = k / fps
        img = np.full((h, w, 3), 42, np.uint8)
        for t0, (x0, y0, z0), (vx, vy, vz) in launches:
            dt = t - t0
            if not (0.0 <= dt <= flight_s):
                continue
            uv = cal.field_to_image_visible(
                (x0 + vx * dt, y0 + vy * dt, z0 + vz * dt - 0.5 * 9.81 * dt * dt),
                margin_px=0.0, image_size=(w, h))
            if uv is not None:
                cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 7, (20, 225, 245), -1)
        out.append((t, img))
    return out


def _contact_match(rule: bool, flight_s: float = 0.50) -> dict:
    """End to end: blue 5712 shoots 4 balls at its hub (reached after 0.50 s of
    flight; ``flight_s`` = how long each ball stays in sight) with red 302 parked
    against it. 302's box sits right under the launch point (5712's own box is
    drawn a little behind it) and the launch detector flags both robots (the
    balls rise over both boxes), so the backward trace picks 302."""
    cal = _make_side_cal(L, W)
    tr = AirborneBallTracker((L, W), [ViewSpec("main", cal)],
                             cfg=AirborneTrackerConfig(zone_visitor_rule=rule), alliance_zone_x=AZ)
    T = 0.50
    vx, vz = (4.62 - 2.2) / T, (1.85 - 0.90 + 0.5 * 9.81 * T * T) / T
    uS, vS = cal.field_to_image((2.2, 4.0, 0.35))
    robots = {"main": [
        {"key": "5712", "alliance": "blue", "x": 1.7, "y": 4.2, "box": [uS - 78, vS - 30, uS - 18, vS + 30]},
        {"key": "302", "alliance": "red", "x": 2.3, "y": 3.9, "box": [uS - 30, vS - 34, uS + 30, vS + 30]},
    ]}
    states = {"5712": {"robot": "5712", "alliance": "blue", "action": "shooting",
                       "shoot_score": 0.5, "pass_score": 0.0},
              "302": {"robot": "302", "alliance": "red", "action": "passing",
                      "shoot_score": 0.0, "pass_score": 0.5}}
    tr.update_launch_state(0.0, states, robots)
    launches = [(0.10 + i * 0.22, (2.2, 4.0, 0.90), (vx, 0.0, vz)) for i in range(4)]
    for t, img in _render_shots(cal, launches, t_end=1.6, flight_s=flight_s):
        if int(round(t * 60)) % 6 == 0 and t <= 0.95:
            tr.update_launch_state(t, states, robots)
        tr.step_raw_frame(t, {"main": img})
    tr.flush()
    return tr.summary()


def test_end_to_end_defender_in_contact_no_longer_takes_the_shooters_balls():
    off = _contact_match(rule=False)
    assert off["shots_by_robot"].get("5712", 0) == 0             # the bug: every ball on the defender
    assert sum(1 for e in off["events"] if e["robot"] == "302") >= 3
    assert all(e["kind"] != "shooting" for e in off["events"] if e["robot"] == "302")

    on = _contact_match(rule=True)
    assert on["shots_by_robot"].get("5712", 0) >= 3
    assert on["hub_balls_by_alliance"] == {"blue": on["shots_by_robot"]["5712"], "red": 0}
    assert on["zone_visitor"]["reassigned"] >= 3
    assert not [e for e in on["events"] if e["robot"] == "302"]
    assert all(e.get("visitor") == "302" for e in on["events"] if e["robot"] == "5712")


def test_end_to_end_balls_that_fly_on_out_of_the_zone_stay_with_the_visitor():
    """The same launches seen flying on for 0.75 s, well past the hub: they
    left the zone, so they may be the defender's (the pass gate then decides
    whether they are passes)."""
    on = _contact_match(rule=True, flight_s=0.75)
    assert on["shots_by_robot"].get("5712", 0) <= 1
    assert sum(1 for e in on["events"] if e["robot"] == "302") >= 3
    assert on["zone_visitor"]["left_zone"] >= 3
