"""Per-robot fuel trail colours on the replay HUD (web/hud_draw.py)."""
import numpy as np

from web.hud_draw import (TRAIL_PALETTE, TRAIL_UNATTRIBUTED, draw_ball_tracking_overlay,
                          robot_trail_colors)


def test_robot_trail_colors_are_stable_and_distinct_per_alliance():
    c = robot_trail_colors({"blue": ["9023", "254", "3128"], "red": ["4027", "1684", "2412", "R1"]})
    assert [c[k] for k in ("254", "3128", "9023")] == list(TRAIL_PALETTE["blue"])   # numeric order
    assert [c[k] for k in ("1684", "2412", "4027")] == list(TRAIL_PALETTE["red"])
    assert c["R1"] not in TRAIL_PALETTE["red"] + TRAIL_PALETTE["blue"]           # slot key: extra colour
    assert len(set(c.values())) == len(c)


def _frame(balls, robot_colors=None):
    img = np.zeros((200, 400, 3), np.uint8)
    bt = {"active_balls": balls}
    if robot_colors is not None:
        bt["robot_colors"] = robot_colors
    draw_ball_tracking_overlay(img, bt)
    return img


def _ball(robot, kind="shooting", hub=True, pts=((20, 150), (380, 150))):
    return {"pts": list(pts), "kind": kind, "hub_bound": hub, "ambiguous": False,
            "robot": robot, "progress": 1.0, "show_tag": False}


def test_trail_takes_the_robot_colour_in_per_robot_mode():
    rc = {"254": (255, 170, 30), "9023": (255, 90, 175)}
    img = _frame([_ball("254")], rc)
    assert tuple(int(v) for v in img[150, 200]) == (255, 170, 30)
    img = _frame([_ball(None)], rc)
    assert tuple(int(v) for v in img[150, 200]) == TRAIL_UNATTRIBUTED
    # without a colour map: the old kind colours (gold = clean hub shot)
    img = _frame([_ball("254")])
    assert tuple(int(v) for v in img[150, 200]) == (0, 235, 255)


def test_passes_are_dashed_in_per_robot_mode():
    rc = {"254": (255, 170, 30)}
    row = _frame([_ball("254", kind="passing", hub=False)], rc)[150, 30:370]
    lit = (row == np.array([255, 170, 30])).all(axis=1)
    assert lit.any() and not lit.all()       # gaps between dashes
    row = _frame([_ball("254")], rc)[150, 30:370]
    assert (row == np.array([255, 170, 30])).all(axis=1).all()   # shots stay solid
