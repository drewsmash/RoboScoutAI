"""Tests for Tier 1 fast-robot tracking improvements:
- TbdTracker time-normalized velocity, damped lookahead, adaptive miss expansion
- FieldTracker colorless_pigeonhole_seed (single-alliance pigeonhole & expired reach)
- IdentityRegistry far_dist_m relink budget
"""
from __future__ import annotations

import numpy as np

from web.field.identity import IdentityObservation, IdentityRegistry
from web.field.selective_prop import SelectiveConfig, TbdTracker, _Track
from web.field.tracker import FieldDetection, FieldTracker


def test_tbd_velocity_normalizes_by_frame_gap():
    trk = _Track(1, (100, 100, 140, 140), "red", frame_idx=0)
    # 20 px/frame over a 4-frame gap -> total dx=80, normalized vx must be 20, not 80.
    trk.observe((180, 100, 220, 140), "red", frame_idx=4)
    vx, vy = trk.velocity()
    assert abs(vx - 20.0) < 1e-6
    assert abs(vy) < 1e-6


def test_tbd_reacquires_fast_robot_after_brief_blur_dropout():
    """A fast robot moving 25 px/frame misses 2 frames (moves 75 px across a 40 px box).
    With damped lookahead + adaptive expansion, TbdTracker keeps the same oid."""
    cfg = SelectiveConfig(iou_expand=0.25)
    tracker = TbdTracker(cfg)
    # Establish speed = 25 px/frame on frames 0, 1, 2
    for f in range(3):
        x = 100 + 25 * f
        obs = tracker.step(f, [((x, 100, x + 40, 140), "red")])
        assert list(obs.keys()) == [1]
    # Frames 3 and 4: motion-blurred / occluded (missed)
    assert tracker.step(3, []) == {}
    assert tracker.step(4, []) == {}
    # Frame 5: reappears at x = 100 + 25*5 = 225 (75 px from last box x=150)
    obs5 = tracker.step(5, [((225, 100, 265, 140), "red")])
    assert list(obs5.keys()) == [1], f"expected same oid 1, got {list(obs5.keys())}"


def test_field_tracker_colorless_pigeonhole_reseed_single_alliance():
    """When blue has 3/3 active slots and red has 2/3, an unmatched colourless
    detection (e.g. fast red robot behind near rail) seeds red's free slot."""
    ft = FieldTracker(
        field_length=16.5,
        alliance_by_territory=False,
        colorless_pigeonhole_seed=True,
        dup_seed_guard_m=0.5,
    )
    dets = [
        FieldDetection(pos=(2.0, 2.0), color="blue", box=(0, 0, 10, 10)),
        FieldDetection(pos=(3.0, 4.0), color="blue", box=(0, 0, 10, 10)),
        FieldDetection(pos=(4.0, 6.0), color="blue", box=(0, 0, 10, 10)),
        FieldDetection(pos=(12.0, 4.0), color="red", box=(0, 0, 10, 10)),
        FieldDetection(pos=(13.0, 6.0), color="red", box=(0, 0, 10, 10)),
        # 254 on blue half along near rail with bumper hidden (color=unknown)
        FieldDetection(pos=(6.0, 0.8), color="unknown", box=(0, 0, 10, 10)),
    ]
    out = ft.update(dets, {}, dt=0.1)
    red_active = [t for t in out if t.alliance == "red" and t.state == "visible"]
    assert len(red_active) == 3
    assert any(abs(t.pos[0] - 6.0) < 0.2 and abs(t.pos[1] - 0.8) < 0.2 for t in red_active)


def test_field_tracker_colorless_pigeonhole_reseed_expired_reach():
    """When both alliances have free slots, a colourless detection near a recently
    expired red slot (and far from blue) re-seeds that red slot."""
    ft = FieldTracker(
        field_length=16.5,
        alliance_by_territory=False,
        colorless_pigeonhole_seed=True,
        max_coast_open=2,
        phys_reach_mps=6.5,
        dup_seed_guard_m=0.5,
    )
    # Seed 1 red robot at (10.0, 1.0) and 1 blue robot at (2.0, 6.0)
    ft.update([
        FieldDetection(pos=(10.0, 1.0), color="red", box=(0, 0, 10, 10)),
        FieldDetection(pos=(2.0, 6.0), color="blue", box=(0, 0, 10, 10)),
    ], {}, dt=0.2)
    # Expire the red slot (miss 3 frames > max_coast_open=2) while blue stays visible
    for _ in range(3):
        ft.update([
            FieldDetection(pos=(2.0, 6.0), color="blue", box=(0, 0, 10, 10)),
        ], {}, dt=0.2)
    assert all(not t.active for t in ft._slots("red"))
    # Red robot reappears 1.5 m away along the near rail as colourless
    out = ft.update([
        FieldDetection(pos=(2.0, 6.0), color="blue", box=(0, 0, 10, 10)),
        FieldDetection(pos=(8.5, 1.0), color="unknown", box=(0, 0, 10, 10)),
    ], {}, dt=0.2)
    red_active = [t for t in out if t.alliance == "red" and t.state == "visible"]
    assert len(red_active) == 1
    assert abs(red_active[0].pos[0] - 8.5) < 0.2


def test_identity_registry_far_dist_allows_fast_relink():
    emb = np.zeros(16, dtype=np.float32)
    emb[0] = 1.0
    reg = IdentityRegistry(continuity=True, far_dist_m=5.5, app_floor=0.55)
    reg.update_frame(0, [IdentityObservation(slot_id=3, pos=(10.0, 2.0), alliance="red", embedding=emb)])
    assert len(reg.identities) == 1
    orig_id = next(iter(reg.identities))
    # Fast robot reappears 4.5 m away (> legacy 3.5 m, < 5.5 m) with matching embedding
    reg.update_frame(10, [IdentityObservation(slot_id=3, pos=(5.5, 2.0), alliance="red", embedding=emb)])
    assert len(reg.identities) == 1
    assert reg.identities[orig_id].active_slot == 3


def test_window_labels_fast_chain_bridge_and_elim_dup_guard():
    """Fast robot (5.5 m/s) bridges 1.0 s gap (5.5 m) in fill_chains, and
    eliminate_chains blocks duplicate slots within ELIM_DUP_PARTNER_DIST_M of a named partner."""
    from web.field import window_labels as wl

    assert wl.FILL_BRIDGE_SPEED_M_S >= 6.0
    # Build 2 runs of R1 separated by 1.0s (5 frames at 5fps) and 5.5m (fast robot!)
    frames = []
    for i in range(12):
        fn = i * 12  # 60fps -> 5fps analysis
        if i < 3:
            r1_pos = [2.0, 2.0]
        elif i >= 8:
            r1_pos = [7.5, 2.0]  # 5.5m away after 1.0s gap
        else:
            r1_pos = None
        robs = []
        if r1_pos is not None:
            robs.append({"slot": "R1", "alliance": "red", "field_pos": r1_pos})
        frames.append({"frame_num": fn, "robots": robs})
    w0 = wl.Window(wid=0, slot="R1", run=0, idx=[0, 1, 2], samples=[0])
    w1 = wl.Window(wid=1, slot="R1", run=1, idx=[8, 9, 10, 11], samples=[8])
    chains, bridged = wl.fill_chains(frames, [w0, w1], fps=60.0)
    assert bridged == 1 and len(chains) == 1

    # Duplicate-slot guard in eliminate_chains: R3 sits 1.2m from named R1 -> blocked;
    # at frame 1 R3 moves 4.0m away from R1 & R2 -> admitted as 254!
    eframes = [
        {"frame_num": 0, "robots": [
            {"slot": "R1", "alliance": "red", "field_pos": [5.0, 4.0]},
            {"slot": "R2", "alliance": "red", "field_pos": [12.0, 4.0]},
            {"slot": "R3", "alliance": "red", "field_pos": [6.2, 4.0]},  # 1.2m from R1 -> dup!
        ]},
        {"frame_num": 12, "robots": [
            {"slot": "R1", "alliance": "red", "field_pos": [5.0, 4.0]},
            {"slot": "R2", "alliance": "red", "field_pos": [12.0, 4.0]},
            {"slot": "R3", "alliance": "red", "field_pos": [9.0, 1.0]},  # >4m from both -> real!
        ]},
    ]
    ew = [
        wl.Window(wid=0, slot="R1", run=0, idx=[0, 1], samples=[0]),
        wl.Window(wid=1, slot="R2", run=0, idx=[0, 1], samples=[0]),
        wl.Window(wid=2, slot="R3", run=0, idx=[0, 1], samples=[0]),
    ]
    lab = {
        (0, "R1"): ("6800", wl.RANK_DIGITS, 0.99, 2),
        (1, "R1"): ("6800", wl.RANK_DIGITS, 0.99, 2),
        (0, "R2"): ("8613", wl.RANK_DIGITS, 0.99, 2),
        (1, "R2"): ("8613", wl.RANK_DIGITS, 0.99, 2),
    }
    st = wl.eliminate_chains(eframes, ew, lab, 60.0, ["6800", "8613", "254"], ["1", "2", "3"],
                             colours={2: {1: "red"}})
    assert (0, "R3") not in lab, "duplicate slot 1.2m from R1 must be blocked"
    assert lab.get((1, "R3")) and lab[(1, "R3")][0] == "254"
    assert st["elim_frames"] == 1



def test_is_fuel_ball_robot_fp_vetoes_yellow_ball_and_keeps_bumpered_robot():
    from web.field.detect_schema import is_fuel_ball_robot_fp

    # Corner-like 640x357 frame with a bright yellow ball (BGR=(0,220,235))
    frame = np.full((357, 640, 3), 80, dtype=np.uint8)
    frame[274:314, 154:195] = (0, 220, 235)
    ball_box = (154.0, 274.0, 195.0, 314.0)

    # Small yellow ball with no bumper -> vetoed
    assert is_fuel_ball_robot_fp(frame, ball_box, fuel_boxes=(), bumper_boxes=()) is True
    # Overlapping a fuel_ball detection -> vetoed even on neutral gray frame
    gray = np.full((357, 640, 3), 80, dtype=np.uint8)
    assert is_fuel_ball_robot_fp(gray, ball_box, fuel_boxes=[ball_box], bumper_boxes=()) is True
    # Corroborated by a bumper -> NEVER vetoed
    assert is_fuel_ball_robot_fp(
        frame, ball_box, fuel_boxes=[ball_box], bumper_boxes=[(156.0, 290.0, 193.0, 312.0)]
    ) is False
    # Normal dark robot box (e.g., 254 black mesh hopper) -> NEVER vetoed
    robot_box = (100.0, 170.0, 220.0, 280.0)
    frame[170:280, 100:220] = (30, 30, 30)
    assert is_fuel_ball_robot_fp(frame, robot_box, fuel_boxes=(), bumper_boxes=()) is False
