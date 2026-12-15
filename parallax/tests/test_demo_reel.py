"""scripts/demo_reel.py: draw-list interpolation and spec expansion."""
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "demo_reel", Path(__file__).resolve().parent.parent / "scripts" / "demo_reel.py")
demo_reel = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(demo_reel)
interp_line = demo_reel.interp_line


def _box(slot, box, alliance="red", ghost=False, mask=None):
    return {"slot": slot, "alliance": alliance, "box": box, "ghost": ghost,
            "score": 1, "mask_poly": mask}


def _line(main=(), corners=None, radar=(), hubs=(), hub_boxes=()):
    return {"i": 0, "frame_num": 0, "main": list(main), "corners": corners or {},
            "radar": list(radar), "hubs": list(hubs), "hub_boxes": list(hub_boxes)}


def test_box_moves_linearly():
    a = _line([_box("R1", [100, 100, 200, 200])])
    b = _line([_box("R1", [160, 120, 260, 240])])
    out = interp_line(a, b, 0.5)
    assert out["main"][0]["box"] == pytest.approx([130, 110, 230, 220])
    assert interp_line(a, b, 0.0)["main"][0]["box"] == [100, 100, 200, 200]
    assert interp_line(a, b, 1.0)["main"][0]["box"] == pytest.approx([160, 120, 260, 240])
    assert a["main"][0]["box"] == [100, 100, 200, 200]          # input untouched


def test_held_when_missing_jumping_or_state_changes():
    a = _line([_box("R1", [100, 100, 200, 200]), _box("B1", [0, 0, 50, 50], "blue"),
               _box("R2", [300, 300, 400, 400]), _box("R3", [500, 500, 600, 600])])
    b = _line([_box("B1", [1000, 0, 1050, 50], "blue"),         # > 25% of 1920 px
               _box("R2", [310, 300, 410, 400], ghost=True),     # ghost state flips
               _box("R3", [510, 500, 610, 600], alliance="blue")])  # alliance flips
    out = {e["slot"]: e["box"] for e in interp_line(a, b, 0.5, main_w=1920)["main"]}
    assert out == {"R1": [100, 100, 200, 200], "B1": [0, 0, 50, 50],
                   "R2": [300, 300, 400, 400], "R3": [500, 500, 600, 600]}


def test_slot_only_in_next_line_not_drawn_early():
    a = _line([])
    b = _line([_box("R1", [0, 0, 10, 10])])
    assert interp_line(a, b, 0.9)["main"] == []


def test_duplicate_slot_held():
    a = _line([], corners={"cl": [_box("R1", [0, 0, 10, 10]), _box("R1", [50, 0, 60, 10]),
                                  _box(None, [70, 0, 80, 10])]})
    b = _line([], corners={"cl": [_box("R1", [5, 0, 15, 10])]})
    out = interp_line(a, b, 0.5, corner_w={"cl": 960})["corners"]["cl"]
    assert [e["box"] for e in out] == [[0, 0, 10, 10], [50, 0, 60, 10], [70, 0, 80, 10]]


def test_corner_jump_uses_view_width():
    a = _line([], corners={"cl": [_box("R1", [0, 0, 10, 10])]})
    b = _line([], corners={"cl": [_box("R1", [300, 0, 310, 10])]})
    held = interp_line(a, b, 0.5, corner_w={"cl": 960})["corners"]["cl"][0]["box"]
    moved = interp_line(a, b, 0.5, corner_w={"cl": 1920})["corners"]["cl"][0]["box"]
    assert held == [0, 0, 10, 10]
    assert moved == pytest.approx([150, 0, 160, 10])


def test_mask_rides_with_box_and_others_held():
    a = _line([_box("R1", [100, 100, 200, 200], mask=[[100, 100], [200, 100], [150, 200]])],
              hubs=[{"alliance": "red", "x": 1, "y": 2}], hub_boxes=[[1, 2, 3, 4]])
    b = _line([_box("R1", [120, 100, 220, 200])], hubs=[], hub_boxes=[])
    out = interp_line(a, b, 0.5)
    assert out["main"][0]["mask_poly"] == [[110, 100], [210, 100], [160, 200]]
    assert out["hubs"] == a["hubs"] and out["hub_boxes"] == a["hub_boxes"]


def test_radar_dot_and_trail():
    ra = {"slot": "B1", "alliance": "blue", "pos": [1.0, 2.0], "state": "visible",
          "trail": [[0.5, 2.0], [1.0, 2.0]]}
    rb = {"slot": "B1", "alliance": "blue", "pos": [2.0, 2.0], "state": "visible",
          "trail": [[1.0, 2.0], [2.0, 2.0]]}
    out = interp_line(_line(radar=[ra]), _line(radar=[rb]), 0.25)["radar"][0]
    assert out["pos"] == pytest.approx([1.25, 2.0])
    assert out["trail"][-1] == pytest.approx([1.25, 2.0])
    far = dict(rb, pos=[9.0, 2.0])                               # > RADAR_JUMP_M
    assert interp_line(_line(radar=[ra]), _line(radar=[far]), 0.5)["radar"][0]["pos"] == [1.0, 2.0]
    coast = dict(rb, state="coasting")
    assert interp_line(_line(radar=[ra]), _line(radar=[coast]), 0.5)["radar"][0]["pos"] == [1.0, 2.0]


def test_no_next_line_holds():
    a = _line([_box("R1", [0, 0, 10, 10])])
    assert interp_line(a, None, 0.5) is a
    assert interp_line(None, a, 0.5) is None


def test_source_position_and_units():
    ts, fns = [0.0, 0.2, 0.4], [330, 342, 372]                  # gap in the 2nd interval
    assert demo_reel.source_position(0.1, ts, fns) == pytest.approx(336)
    assert demo_reel.source_position(0.3, ts, fns) == pytest.approx(357)
    spec = {"segments": [{"type": "card", "title": "A", "seconds": 2},
                         {"type": "match", "replay_id": "x", "card": {"title": "Q1"},
                          "mode": "hud"}]}
    units = demo_reel.expand_units(spec)
    assert [(si, kind) for si, kind, _ in units] == [(0, "card"), (1, "card"), (1, "hud")]
    assert "card" not in units[2][2]


# ---------------------------------------------------------------- x-ray segments

xray = demo_reel.xray_module()


def test_source_interval_and_line_lookup():
    fns = [100, 112, 124]
    assert demo_reel.source_interval(fns, 106) == (0, pytest.approx(0.5))
    assert demo_reel.source_interval(fns, 124) == (2, 0.0)
    assert demo_reel.source_interval(fns, 90) == (0, pytest.approx(-10 / 12))
    a = _line([_box("R1", [0, 0, 10, 10])])
    b = _line([_box("R1", [12, 0, 22, 10])])
    rp = demo_reel.SimpleNamespace(lines=[a, b, None], vw=1920, corner_w={})
    line, i = demo_reel.line_for_source_frame(rp, fns, 106)
    assert i == 0 and line["main"][0]["box"] == pytest.approx([6, 0, 16, 10])


def test_layer_index_holds_last_never_future():
    idx = xray.LayerIndex([{"frame": 20, "n": 2}, {"frame": 10, "n": 1}, {"frame": 30, "n": 3}])
    assert idx.at(9) is None
    assert idx.at(10)["n"] == 1
    assert idx.at(19)["n"] == 1
    assert idx.at(20)["n"] == 2
    assert idx.at(1000)["n"] == 3
    assert len(idx) == 3


def test_layer_source_frames_unique_sorted():
    ts, fns = [0.0, 0.2, 0.4], [300, 312, 324]
    out = xray.layer_source_frames(0.0, 0.4, ts, fns, layer_fps=15)
    assert out == sorted(set(out)) and out[0] == 300 and out[-1] == 324
    assert len(out) == 7


def test_legend_counts_order_and_tracked():
    layer = {"robots": [{}] * 6, "bumpers": [{}] * 5, "fuel": [[0, 0, 1, 1]] * 3,
             "persons": [{}] * 2, "tags": [{}] * 8, "tags_located": [{}] * 3,
             "hub_openings": [{}], "masks": [{}] * 4}
    counts = xray.legend_counts(layer, tracked=5)
    assert [k for k, _, _ in counts] == ["robots", "bumpers", "fuel", "persons", "tags",
                                         "tags_located", "hub_openings", "masks", "tracked"]
    assert [n for _, _, n in counts] == [6, 5, 3, 2, 8, 3, 1, 4, 5]
    assert [n for _, _, n in xray.legend_counts(None, 0)] == [0] * 9
    im = xray.legend_image(counts, font_size=16)
    assert im.mode == "RGBA" and im.height == 30 and im.width > 300


def test_cache_roundtrip_digest_and_fingerprint(tmp_path):
    p = xray.cache_path("rid", 0, 80, cache_dir=tmp_path)
    assert p.name == "rid_0_80.jsonl.gz"
    assert xray.cache_digest(p) is None
    header = {"version": xray.CACHE_VERSION, "replay_id": "rid", "layer_fps": xray.LAYER_FPS}
    frames = [{"frame": 1, "robots": [], "masks": [{"slot": "B1", "poly": [[0, 0], [1, 0], [1, 1]]}]}]
    xray.write_cache(p, header, frames)
    h, f = xray.load_cache(p)
    assert h == header and f == frames
    assert xray.cache_valid(h, "rid", xray.LAYER_FPS)
    assert not xray.cache_valid(h, "other", xray.LAYER_FPS)
    assert not xray.cache_valid(dict(h, version=-1), "rid", xray.LAYER_FPS)
    d1 = xray.cache_digest(p)
    xray.write_cache(p, header, frames)                  # gzip mtime 0: same bytes
    assert xray.cache_digest(p) == d1
    fp1 = demo_reel.xray_fingerprint(p)
    xray.write_cache(p, header, frames + [{"frame": 2}])
    fp2 = demo_reel.xray_fingerprint(p)
    assert fp1 != fp2 and fp1[1] == fp2[1] and fp1[3] == fp2[3]
    k1 = demo_reel.unit_key("match", {"xray": True}, {"fps": 30}, ["rid", [], fp1])
    k2 = demo_reel.unit_key("match", {"xray": True}, {"fps": 30}, ["rid", [], fp2])
    assert k1 != k2


def test_tracked_prompts_skip_ghost_phantom_and_clip():
    line = _line([_box("R1", [-10, 5, 100, 900]), _box("B1", [0, 0, 50, 50], "blue", ghost=True),
                  _box("R2", [10, 10, 60, 60]), _box(None, [0, 0, 9, 9])])
    rows = {"R1": {"team_number": "254", "confirmed": True},
            "B1": {"team_number": "1", "confirmed": True}}
    out = xray.tracked_prompts(line, rows, {}, (1920, 723))
    assert out == [("R1", "red", [0.0, 5.0, 100.0, 722.0])]       # R2 has no row: phantom


def test_radar_velocity_central_difference():
    def rl(pos, slot="B1"):
        return _line(radar=[{"slot": slot, "alliance": "blue", "pos": pos}])
    lines = [rl([0.0, 0.0]), rl([0.2, 0.0]), rl([0.4, 0.2]), None]
    ts = [0.0, 0.2, 0.4, 0.6]
    v = demo_reel.radar_velocity(lines, ts, 1)
    assert v["B1"] == pytest.approx((1.0, 0.5))
    assert demo_reel.radar_velocity(lines, ts, 2)["B1"] == pytest.approx((1.0, 1.0))
    jump = [rl([0.0, 0.0]), rl([9.0, 0.0])]
    assert demo_reel.radar_velocity(jump, [0.0, 0.2], 0) == {}


def test_scoreboard_guard():
    assert demo_reel.scoreboard_guard({}, 1920) == []
    regs = {"blue_center": (782, 61, 118, 68), "red_center": (1022, 65, 118, 62),
            "match_clock": (904, 63, 114, 64)}
    assert demo_reel.scoreboard_guard(regs, 1920) == [(0, 0, 1920, 125), (422, 0, 1500, 164)]


def test_wire_calibration_override_loads_and_keys(tmp_path, monkeypatch):
    import json
    import numpy as np
    from web.field.calibration import CameraCalibration
    cal = CameraCalibration(
        K=np.array([[1000.0, 0, 960], [0, 1000.0, 360], [0, 0, 1]]), D=np.zeros(5),
        rvec=np.array([[0.1], [0.2], [0.3]]), tvec=np.array([[1.0], [2.0], [3.0]]),
        image_size=(1920, 723), crop_region=None, field_season="2026-rebuilt-welded",
        rms_error=0.5, mode="pinhole")
    p = tmp_path / "wire.json"
    p.write_text(json.dumps(cal.to_json()))
    got = demo_reel.load_wire_calibration(str(p))
    assert np.allclose(got.rvec, cal.rvec) and np.allclose(got.tvec, cal.tvec)
    assert demo_reel.load_wire_calibration(None) is None
    with pytest.raises(demo_reel.ReelError):
        demo_reel.load_wire_calibration(str(tmp_path / "missing.json"))

    cache = tmp_path / "c.jsonl.gz"
    xl = demo_reel.xray_module()
    cache.write_bytes(b"")
    monkeypatch.setattr(xl, "cache_digest", lambda f: "d")
    fp0 = demo_reel.xray_fingerprint(cache)
    fp1 = demo_reel.xray_fingerprint(cache, str(p))
    assert fp1[:len(fp0)] == fp0 and len(fp1) == len(fp0) + 1
    p.write_text(json.dumps({**cal.to_json(), "rms_error": 0.7}))
    assert demo_reel.xray_fingerprint(cache, str(p)) != fp1


def _printed_tag(img, quad):
    """Draw a tag the way the locator's template expects: white border, dark square."""
    import cv2
    import numpy as np
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    cv2.fillConvexPoly(img, np.round((q - c) * 1.4 + c).astype(np.int32), 230)
    cv2.fillConvexPoly(img, np.round(q).astype(np.int32), 30)
    cv2.fillConvexPoly(img, np.round((q - c) * 0.75 + c).astype(np.int32), 110)


def _square(cx, cy, side):
    h = side / 2
    return [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]


def test_locate_undecoded_tags_finds_printed_tag_near_prediction():
    import numpy as np
    img = np.full((200, 300), 90, np.uint8)
    _printed_tag(img, _square(103, 98, 16))            # truth 3 px right, 2 px up
    preds = {7: (np.array([100.0, 100.0]), np.array(_square(100, 100, 16), float), 16.0)}
    got = xray.locate_undecoded_tags(img, {}, preds, {})
    assert [g["id"] for g in got] == [7] and got[0]["ncc"] >= xray.LOCATE_NCC_MIN
    q = np.asarray(got[0]["corners"]).reshape(4, 2)
    assert np.allclose(q.mean(axis=0), [103, 98], atol=1.0)


def test_locate_skips_decoded_blank_and_oversized():
    import numpy as np
    blank = np.full((200, 300), 90, np.uint8)
    p = np.array(_square(100, 100, 16), float)
    preds = {7: (np.array([100.0, 100.0]), p, 16.0)}
    assert xray.locate_undecoded_tags(blank, {}, preds, {}) == []          # nothing there
    img = blank.copy()
    _printed_tag(img, _square(100, 100, 16))
    assert xray.locate_undecoded_tags(img, {7: p}, preds, {}) == []        # already decoded
    big = {7: (np.array([100.0, 100.0]), p, xray.LOCATE_MAX_SIDE_PX + 1)}
    assert xray.locate_undecoded_tags(img, {}, big, {}) == []              # would have decoded


def test_locate_pair_anchored_to_decoded_partner():
    import numpy as np
    img = np.full((200, 300), 90, np.uint8)
    _printed_tag(img, _square(102, 101, 16))
    _printed_tag(img, _square(142, 101, 16))
    preds = {7: (np.array([100.0, 100.0]), np.array(_square(100, 100, 16), float), 16.0),
             8: (np.array([140.0, 100.0]), np.array(_square(140, 100, 16), float), 16.0)}
    decoded = {8: np.array(_square(142, 101, 16), float)}
    got = xray.locate_undecoded_tags(img, decoded, preds, {7: 8, 8: 7})
    assert [g["id"] for g in got] == [7]
    q = np.asarray(got[0]["corners"]).reshape(4, 2)
    assert np.allclose(q.mean(axis=0), [102, 101], atol=1.0)


def test_tags_current_gates_refresh():
    assert not xray.tags_current(None)
    assert not xray.tags_current({"version": xray.CACHE_VERSION})
    assert xray.tags_current({"tag_locate": xray.TAG_LOCATE_VERSION})
