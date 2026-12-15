"""web/field/label_fill.py: runs, the bracketed and persist modes, the
one-team-per-alliance-per-frame rule, unnamed tokens, apply_label_fill and the
segment-row patch."""
import copy

import pytest

from web.field import label_fill as lf

DT = 0.1                                       # 10 fps replay


def _row(slot, team=None, pos=(3.0, 2.0), alliance=None, confirmed=None):
    return {"slot": slot, "alliance": alliance or ("blue" if slot[0] == "B" else "red"),
            "team_number": team, "confirmed": bool(team) if confirmed is None else confirmed,
            "field_pos": list(pos)}


def _frames(n, rows):
    """n frames; ``rows(i)`` -> the robot rows of frame i."""
    return [{"i": i, "t": round(i * DT, 4), "frame_num": 100 + 3 * i, "robots": rows(i)}
            for i in range(n)]


def _track(labels, slot="B1", pos=(3.0, 2.0)):
    """One slot present on every frame with these labels (None = unnamed)."""
    return _frames(len(labels), lambda i: [_row(slot, labels[i], pos)])


def _teams(frames, slot="B1", k=0):
    out = []
    for f in frames:
        rows = [r for r in f["robots"] if r["slot"] == slot]
        out.append(rows[k]["team_number"] if len(rows) > k else "-")
    return out


# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #

def test_one_slot_present_throughout_is_one_run():
    run_of = lf.build_runs(_track([None] * 10))
    assert len(set(run_of.values())) == 1 and len(run_of) == 10


def test_a_gap_over_one_second_splits_the_run_and_one_second_does_not():
    # present 0-4, absent 5-13, back at 14: gap t14 - t4 = 1.0 s -> same run
    frames = _frames(20, lambda i: [] if 5 <= i <= 13 else [_row("B1")])
    run_of = lf.build_runs(frames)
    assert len(set(run_of.values())) == 1
    # absent 5-14, back at 15: 1.1 s -> new run
    frames = _frames(20, lambda i: [] if 5 <= i <= 14 else [_row("B1")])
    run_of = lf.build_runs(frames)
    assert run_of[(4, 0)] != run_of[(15, 0)]


def test_a_teleport_splits_the_run_but_a_short_or_slow_step_does_not():
    fast = _frames(4, lambda i: [_row("B1", pos=(3.0 + (1.5 if i >= 2 else 0.0), 2.0))])
    run_of = lf.build_runs(fast)                 # 1.5 m in 0.1 s
    assert run_of[(1, 0)] != run_of[(2, 0)]
    short = _frames(4, lambda i: [_row("B1", pos=(3.0 + (0.9 if i >= 2 else 0.0), 2.0))])
    assert len(set(lf.build_runs(short).values())) == 1      # 9 m/s but under 1 m
    # 1.5 m across a 0.5 s absence: 3 m/s
    slow = _frames(10, lambda i: [] if 2 <= i <= 5 else [
        _row("B1", pos=(3.0 + (1.5 if i >= 6 else 0.0), 2.0))])
    assert len(set(lf.build_runs(slow).values())) == 1


def test_duplicate_slot_rows_get_their_own_run_and_positionless_rows_none():
    frames = _frames(3, lambda i: [_row("B1", pos=(3.0, 2.0)), _row("B1", pos=(9.0, 6.0)),
                                   {**_row("B2"), "field_pos": None},
                                   {**_row("B3"), "field_pos": [None, None]}])
    run_of = lf.build_runs(frames)
    assert run_of[(0, 0)] == run_of[(2, 0)] and run_of[(0, 1)] == run_of[(2, 1)]
    assert run_of[(0, 0)] != run_of[(0, 1)]
    assert (0, 2) not in run_of and (0, 3) not in run_of


# --------------------------------------------------------------------------- #
# bracketed
# --------------------------------------------------------------------------- #

def test_bracketed_fills_between_same_team_labels_only():
    frames = _track(["254", None, None, "254", None, "1678", None, None])
    fills, stats = lf.apply_label_fill(frames, "bracketed")
    assert _teams(frames) == ["254", "254", "254", "254", None, "1678", None, None]
    assert fills == [(1, "B1", "254"), (2, "B1", "254")]
    assert frames[1]["robots"][0]["confirmed"] is False
    assert frames[0]["robots"][0]["confirmed"] is True
    assert stats["mode"] == "bracketed" and stats["runs"] == 1
    assert stats["filled_robot_frames"] == 2 and stats["filled_frames"] == 2
    assert stats["unnamed_robot_frames"] == 5


def test_bracketed_leaves_run_edges_unnamed():
    frames = _track([None, None, "254", "254", None])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == [] and _teams(frames) == [None, None, "254", "254", None]


def test_bracketed_never_bridges_a_gap_over_one_second():
    labels = {i: "254" for i in range(5)} | {i: None for i in range(16, 19)} | {19: "254"}
    frames = _frames(20, lambda i: [] if 5 <= i <= 15 else [_row("B1", labels[i])])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == []                      # 16-18 start a new run: a leading edge


def test_bracketed_bridges_a_short_absence_inside_the_run():
    labels = {0: "254", 1: None, 6: None, 7: "254"}
    frames = _frames(8, lambda i: [] if 2 <= i <= 5 else [_row("B1", labels[i])])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == [(1, "B1", "254"), (6, "B1", "254")]


def test_bracketed_never_bridges_a_teleport():
    frames = _frames(5, lambda i: [_row("B1", ["254", None, None, None, "254"][i],
                                        pos=(3.0 + (2.0 if i >= 2 else 0.0), 2.0))])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == []


def test_bracketed_keeps_one_team_per_alliance_per_frame():
    # B2 shows 254 on frame 2: B1's bracketed stretch is filled except there
    b2 = {2: "254"}
    frames = _frames(5, lambda i: [_row("B1", ["254", None, None, None, "254"][i]),
                                   _row("B2", b2.get(i), pos=(8.0, 5.0)),
                                   _row("R1", "254" if i == 3 else None, pos=(12.0, 5.0))])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert _teams(frames, "B1") == ["254", "254", None, "254", "254"]
    assert _teams(frames, "R1") == [None, None, None, "254", None]   # other alliance: no block
    assert (2, "B1", "254") not in fills


def test_bracketed_first_run_wins_a_contested_frame():
    # B1 and B2 both bracket 254 over frame 1 (a mislabel upstream): B1's run
    # appears first, so it takes the frame; B2 stays unnamed there
    frames = _frames(3, lambda i: [_row("B1", [ "254", None, "254"][i]),
                                   _row("B2", ["254", None, "254"][i], pos=(8.0, 5.0))])
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == [(1, "B1", "254")]


def test_unnamed_tokens_are_unnamed():
    for token in ("", "None", "unknown", "?", "AMBIGUOUS", "ambiguous", " "):
        frames = _track(["254", token, "254"])
        fills, _ = lf.apply_label_fill(frames, "bracketed")
        assert fills == [(1, "B1", "254")], token
    # a token is no bracket either
    frames = _track(["unknown", None, "unknown"])
    assert lf.apply_label_fill(frames, "bracketed")[0] == []
    assert lf.team_or_none(None) is None and lf.team_or_none(" 254 ") == "254"
    assert lf.team_or_none(254) == "254"


def test_existing_labels_are_never_changed():
    labels = ["254", "254", "1678", "254", None, "254", "unknown"]
    for mode in ("bracketed", "persist"):
        frames = _track(labels)
        before = copy.deepcopy(frames)
        fills, _ = lf.apply_label_fill(frames, mode)
        for i, f in enumerate(frames):
            if all(i != fi for fi, _s, _t in fills):
                assert f == before[i], (mode, i)
        assert _teams(frames)[:4] == ["254", "254", "1678", "254"]


# --------------------------------------------------------------------------- #
# persist
# --------------------------------------------------------------------------- #

def test_persist_fills_forward_then_backward():
    frames = _track([None, None, "254", None, None])
    fills, stats = lf.apply_label_fill(frames, "persist")
    assert _teams(frames) == ["254"] * 5
    assert stats["filled_forward"] == 2 and stats["filled_backward"] == 2
    assert stats["filled_robot_frames"] == 4
    assert all(f["robots"][0]["confirmed"] is False for i, f in enumerate(frames) if i != 2)
    assert [fi for fi, _s, _t in fills] == [3, 4, 1, 0]          # forward pass first


def test_persist_needs_an_eighty_percent_share():
    # forward at frame 4: 254 x3 / 1678 x1 = 75%: no fill; backward reaches
    # frames 4-5 before any vote
    frames = _track(["254", "254", "254", "1678", None, None])
    assert lf.apply_label_fill(frames, "persist")[0] == []
    # 254 x4 / 1678 x1 = 80%: filled
    frames = _track(["254", "254", "254", "254", "1678", None])
    fills, _ = lf.apply_label_fill(frames, "persist")
    assert fills == [(5, "B1", "254")]


def test_persist_never_falls_back_to_a_second_team():
    # B1's run: 1678 x1 then 254 x4. On frame 5 the top team 254 is shown on
    # B2, so B1 stays unnamed rather than taking 1678.
    frames = _frames(6, lambda i: [_row("B1", ["1678", "254", "254", "254", "254", None][i]),
                                   _row("B2", "254" if i == 5 else None, pos=(8.0, 5.0))])
    lf.apply_label_fill(frames, "persist")
    assert _teams(frames, "B1")[5] is None


def test_persist_backward_votes_include_the_forward_fills():
    # forward: frames 2-4 take 254 (frame 0 has no vote yet). Backward, fresh
    # counts: 1678 x1 (frame 5) then 254 x4 (frames 4..1, three of them forward
    # fills) = 80% at frame 0 -> 254. Counting only the original labels it
    # would be 1:1 there and frame 0 would stay unnamed.
    frames = _track([None, "254", None, None, None, "1678"])
    lf.apply_label_fill(frames, "persist")
    assert _teams(frames) == ["254", "254", "254", "254", "254", "1678"]


def test_persist_runs_are_separate():
    labels = {0: "254", 1: None, 13: None, 14: None}
    frames = _frames(15, lambda i: [] if 2 <= i <= 12 else [_row("B1", labels[i])])
    fills, stats = lf.apply_label_fill(frames, "persist")
    assert fills == [(1, "B1", "254")] and stats["runs"] == 2


def test_persist_keeps_one_team_per_alliance_per_frame():
    # two runs both voting 254: the stronger run takes frame 3
    frames = _frames(4, lambda i: [_row("B1", ["254", "254", "254", None][i]),
                                   _row("B2", [None, "254", None, None][i], pos=(8.0, 5.0))])
    lf.apply_label_fill(frames, "persist")
    assert _teams(frames, "B1")[3] == "254"
    assert _teams(frames, "B2") == [None, "254", None, None]


# --------------------------------------------------------------------------- #
# apply_label_fill
# --------------------------------------------------------------------------- #

def test_off_is_a_no_op():
    frames = _track(["254", None, "254"])
    before = copy.deepcopy(frames)
    assert lf.apply_label_fill(frames, "off") == ([], {"mode": "off"})
    assert frames == before


def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        lf.apply_label_fill(_track(["254"]), "fill")


def test_frames_without_t_or_robots_are_tolerated():
    frames = _track(["254", None, "254"])
    frames.insert(1, {"i": 99, "frame_num": 101})            # no t, no robots
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert fills == [(2, "B1", "254")]


def test_restamp_filled_events_touches_only_events_on_filled_rows():
    frames = _frames(3, lambda i: [_row("B1", ["254", None, "254"][i]),
                                   _row("R1", None, pos=(12.0, 5.0))])
    events = [{"frame_num": 1, "slot": "B1", "team_number": None, "robot_label": "B1"},
              {"frame_num": 1, "slot": "R1", "team_number": "9999", "robot_label": "9999"},
              {"frame_num": 0, "slot": "B1", "team_number": "1111", "robot_label": "1111"}]
    fills, _ = lf.apply_label_fill(frames, "bracketed")
    assert lf.restamp_filled_events(frames, events, fills) == 1
    assert events[0] == {"frame_num": 1, "slot": "B1", "team_number": "254",
                         "robot_label": "254"}
    assert events[1]["team_number"] == "9999" and events[2]["team_number"] == "1111"


# --------------------------------------------------------------------------- #
# patch_segments
# --------------------------------------------------------------------------- #

def _seg(a, b, team=None, source="window_none", **kw):
    row = {"start_frame": a, "end_frame": b, "team_number": team, "confirmed": bool(team),
           "score": 0.9 if team else None, **kw}
    if source is not None:
        row["source"] = source
    return row


def test_patch_splits_unnamed_rows_at_filled_stretches():
    # frame_num = 100 + 3 i. B1 named 0-3, unnamed 4-11 (rows cover the gap),
    # named 12-14; fills on 5-7 and 10.
    frames = _frames(15, lambda i: [_row("B1")])
    segs = {0: [_seg(100, 109, "254", "window_digits"), _seg(112, 133),
                _seg(136, 142, "254", "window_lineup")],
            3: [_seg(100, 142)]}
    original = copy.deepcopy(segs)
    fills = [(5, "B1", "254"), (6, "B1", "254"), (7, "B1", "254"), (10, "B1", "254")]
    out = lf.patch_segments(segs, frames, fills, "label_fill_bracketed")
    assert segs == original                                   # input untouched
    assert out[3] == original[3]
    rows = out[0]
    assert [(r["start_frame"], r["end_frame"], r["team_number"], r.get("source"))
            for r in rows] == [
        (100, 109, "254", "window_digits"),
        (112, 112, None, "window_none"),
        (115, 121, "254", "label_fill_bracketed"),
        (124, 127, None, "window_none"),
        (130, 130, "254", "label_fill_bracketed"),
        (133, 133, None, "window_none"),
        (136, 142, "254", "window_lineup")]
    filled = [r for r in rows if r.get("source") == "label_fill_bracketed"]
    assert all(r["confirmed"] is False and r["score"] is None for r in filled)
    assert rows[0] == original[0][0] and rows[-1] == original[0][2]
    # contiguous: every row starts on the grid frame after the previous end
    for a, b in zip(rows, rows[1:]):
        assert b["start_frame"] == a["end_frame"] + 3


def test_patch_leaves_labelled_rows_alone_even_with_fills_inside():
    frames = _frames(5, lambda i: [_row("R2")])
    segs = {4: [_seg(100, 112, "1678", "read")]}
    out = lf.patch_segments(segs, frames, [(2, "R2", "254")], "label_fill_persist")
    assert out == segs


def test_patch_keeps_rows_without_a_source_sourceless_and_splits_by_team():
    frames = _frames(6, lambda i: [_row("B2")])
    segs = {1: [_seg(100, 115, source=None, track=1)]}
    fills = [(0, "B2", "254"), (1, "B2", "254"), (2, "B2", "1678")]
    out = lf.patch_segments(segs, frames, fills, "label_fill_persist")
    assert [(r["start_frame"], r["end_frame"], r["team_number"], r.get("source"), r["track"])
            for r in out[1]] == [(100, 103, "254", "label_fill_persist", 1),
                                 (106, 106, "1678", "label_fill_persist", 1),
                                 (109, 115, None, None, 1)]


def test_patch_absent_frames_inside_an_unnamed_row_stay_unnamed():
    # B1 present on frames 0, 1, 4, 5 (absent 2-3); fills on 1 and 4
    frames = _frames(6, lambda i: [] if i in (2, 3) else [_row("B1")])
    segs = {0: [_seg(100, 115)]}
    out = lf.patch_segments(segs, frames, [(1, "B1", "254"), (4, "B1", "254")],
                            "label_fill_bracketed")
    assert [(r["start_frame"], r["end_frame"], r["team_number"]) for r in out[0]] == [
        (100, 100, None), (103, 103, "254"), (106, 109, None), (112, 112, "254"),
        (115, 115, None)]


def test_patch_skips_a_frame_two_fills_disagree_on():
    frames = _frames(3, lambda i: [_row("B1"), _row("B1", pos=(9.0, 6.0))])
    segs = {0: [_seg(100, 106)]}
    out = lf.patch_segments(segs, frames, [(1, "B1", "254"), (1, "B1", "1678")],
                            "label_fill_persist")
    assert out == segs
    out = lf.patch_segments(segs, frames, [(1, "B1", "254"), (1, "B1", "254")],
                            "label_fill_persist")
    assert [r["team_number"] for r in out[0]] == [None, "254", None]


def test_patch_with_no_fills_or_no_rows():
    frames = _frames(3, lambda i: [_row("B1")])
    assert lf.patch_segments({}, frames, [(1, "B1", "254")], "label_fill_bracketed") == {}
    segs = {0: [_seg(100, 106)]}
    assert lf.patch_segments(segs, frames, [], "label_fill_bracketed") == segs


def test_fill_source_names():
    assert lf.SOURCE == {"bracketed": "label_fill_bracketed", "persist": "label_fill_persist"}
