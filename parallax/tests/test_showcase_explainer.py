"""scripts/showcase_explainer.py pure parts: x-ray lines -> contract primitives, the
hold lookup, clip sync arithmetic, wireframe topology matching, reads / shots items,
manifest + layer-file validation and the --only manifest merge."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from scripts import showcase_explainer as E

XRAY_LINE = {
    "frame": 3864,
    "robots": [{"box": [134.33, 243.81, 262.8, 355.1], "conf": 0.9594}],
    "bumpers": [{"box": [1189.1, 562.7, 1310.2, 644.4], "color": "red", "conf": 0.91},
                {"box": [10, 20, 30, 40], "color": "blue", "conf": 0.5},
                {"box": [1, 2, 3, 4], "color": None, "conf": 0.4}],
    "fuel": [[100.04, 200.06, 110.0, 210.0]],
    "hub_openings": [{"box": [1352.8, 151.4, 1518.4, 248.0], "conf": 0.649}],
    "persons": [],
    "tags": [{"id": 5, "corners": [1435.2, 294.5, 1457.3, 294.7, 1462.0, 272.8, 1439.9, 271.5]}],
    "tags_located": [{"id": 3, "corners": [1322.0, 248.3, 1328.0, 254.9, 1331.8, 233.9, 1325.6, 227.6],
                      "ncc": 0.674}],
    "masks": [{"slot": "B1", "alliance": "blue", "poly": [[344, 256], [332, 255.4], [306, 258], [298, 261]]}],
}


# ----------------------------------------------------------------- primitives
def test_xray_boxes_rounding_conf_and_colour():
    rob = E.xray_boxes(XRAY_LINE, "robots")
    assert rob == [[134.3, 243.8, 262.8, 355.1, 0.96, None, None]]
    bum = E.xray_boxes(XRAY_LINE, "bumpers")
    assert [b[5] for b in bum] == ["r", "b", None]
    assert bum[0][4] == 0.91
    fuel = E.xray_boxes(XRAY_LINE, "fuel")          # bare boxes: no confidence
    assert fuel == [[100.0, 200.1, 110.0, 210.0, None, None, None]]
    assert E.xray_boxes(XRAY_LINE, "persons") == []
    assert E.xray_boxes({}, "robots") == []


def test_quads_labelled_and_not():
    t = E.xray_quads(XRAY_LINE, "tags", labelled=True)
    assert len(t) == 1 and len(t[0]) == 9 and t[0][8] == "5"
    loc = E.xray_quads(XRAY_LINE, "tags_located", labelled=False)
    assert loc[0][8] is None and loc[0][:2] == [1322.0, 248.3]
    with pytest.raises(ValueError):
        E.quad_item([1, 2, 3])


def test_poly_item_ints_alliance_and_decimation():
    it = E.poly_item(XRAY_LINE["masks"][0]["poly"], "blue", 6800)
    assert it == {"c": "b", "label": "6800", "p": [344, 256, 332, 255, 306, 258, 298, 261]}
    assert all(isinstance(v, int) for v in it["p"])
    assert E.poly_item([[0, 0], [1, 1]], "red") is None          # not a polygon
    big = [[i, i * 2] for i in range(100)]
    d = E.poly_item(big, "R2", None, max_pts=24)
    assert d["c"] == "r" and 3 <= len(d["p"]) // 2 <= 24


@pytest.mark.parametrize("a,want", [("red", "r"), ("blue", "b"), ("R2", "r"), ("B1", "b"),
                                    ("r", "r"), (None, None), ("", None), ("green", None)])
def test_alliance_code(a, want):
    assert E.alliance_code(a) == want


# ----------------------------------------------------------------- hold + sync
def test_sample_at_hold_semantics():
    frames = [3864, 3868, 3872]
    assert E.sample_at(frames, 3863) is None          # nothing before the first sample
    assert E.sample_at(frames, 3864) == 0
    assert E.sample_at(frames, 3867) == 0             # held, not interpolated
    assert E.sample_at(frames, 3868) == 1             # never a future sample
    assert E.sample_at(frames, 99999) == 2


def test_clip_sync_arithmetic():
    n = E.clip_n_frames(3864, 6504)
    assert n == 1321
    fr = E.clip_source_frames(3864, 2.0, n)
    assert fr[0] == 3864 and fr[-1] == 6504 and fr[1] - fr[0] == 2
    # every x-ray sample (15 Hz = 4 source frames) lands exactly on a clip frame
    assert set(range(3864, 6505, 4)) <= set(fr)
    # the contract's inverse: clip frame i -> source frame0 + i * step
    i = 660
    assert fr[i] == 3864 + i * 2


def test_clip_size_keeps_aspect_and_even():
    assert E.clip_size(482) == (1280, 482)
    w, h = E.clip_size(361)
    assert h % 2 == 0 and w % 2 == 0
    assert abs(w / h - 1920 / 723) < 0.02


# ----------------------------------------------------------------- wireframe
def _proj(scale, drop=()):
    def f(pts):
        pts = np.asarray(pts, float)
        uv = pts[:, :2] * scale
        ok = np.ones(len(pts), bool)
        for i, p in enumerate(pts):
            if any(np.allclose(p[:2], d) for d in drop):
                ok[i] = False
        return uv, ok
    return f


def test_edge_samples_ends_and_count():
    s = E.edge_samples((0, 0), (4, 0), 4)
    assert s.shape == (5, 3) and np.allclose(s[:, 0], [0, 1, 2, 3, 4]) and np.allclose(s[:, 2], 0)


def test_wire_sets_identical_topology_with_drops_in_either_set():
    edges = [((0, 0, 0), (8, 0, 0), 8), ((0, 1, 0), (0, 5, 0), 4)]
    a = _proj(10.0, drop=[(3, 0)])              # set A cannot draw x=3 on edge 1
    b = _proj(12.0, drop=[(0, 3)])              # set B cannot draw y=3 on edge 2
    sa, sb = E.wire_sets(edges, [a, b])
    assert [len(x) for x in sa] == [len(x) for x in sb]
    # edge 1 split at x=3 in BOTH sets: [0..2] and [4..8]; edge 2 split at y=3: [1..2], [4..5]
    assert [len(x) // 2 for x in sa] == [3, 5, 2, 2]
    assert sa[0][:2] == [0.0, 0.0] and sb[0][:2] == [0.0, 0.0]
    assert sa[1][:2] == [40.0, 0.0] and sb[1][:2] == [48.0, 0.0]


def test_wire_sets_drops_non_finite_and_single_points():
    def nanproj(pts):
        uv = np.asarray(pts, float)[:, :2].copy()
        uv[1] = np.nan
        return uv, np.ones(len(pts), bool)
    (s,) = E.wire_sets([((0, 0, 0), (2, 0, 0), 2)], [nanproj])
    assert s == []                             # samples 0 and 2 are lone points: no line


# ----------------------------------------------------------------- reads + shots
def test_read_items_label_only_confident_team():
    reads = [{"box": [1844.8, 426.5, 1919.7, 505.5], "colour": "red", "team": "6800", "p": 0.9659},
             {"box": [1242.1, 576.1, 1386.6, 673.5], "colour": "red", "team": None, "p": 0.4396},
             {"box": [139.3, 319.3, 228.3, 354.5], "colour": "blue", "team": "5907", "p": 0.7549}]
    it = E.read_items(reads)
    assert it[0] == [1844.8, 426.5, 1919.7, 505.5, 0.97, "r", "6800"]
    assert it[1][6] is None and it[1][4] == 0.44
    assert it[2][6] is None                    # named, but below the reel's 0.80 display bar
    assert E.read_items(None) == []


def test_ball_head_progress_and_window():
    P = np.array([[0, 0], [10, 0], [20, 0]], np.float32)
    assert E.ball_head(P, 100, 120, 99) is None
    assert E.ball_head(P, 100, 120, 121) is None
    assert E.ball_head(P, 100, 120, 100) == (0.0, 0.0)
    assert E.ball_head(P, 100, 120, 110) == (10.0, 0.0)
    assert E.ball_head(P, 100, 120, 120) == (20.0, 0.0)
    assert E.ball_head(P, 100, 100, 100) == (0.0, 0.0)


# ----------------------------------------------------------------- validation
def _layers_doc():
    return {"schema": "parallax.showcase.layers", "version": 1, "coord_size": [1920, 723],
            "frames": [3864, 3868],
            "layers": {"robots": {"type": "boxes", "samples": [[E.box_item([1, 2, 3, 4], 0.5)], []]},
                       "masks": {"type": "polys", "samples": [[], [E.poly_item([[0, 0], [5, 0], [5, 5]], "r")]]},
                       "tags": {"type": "quads", "samples": [[E.quad_item(range(8), 1)], []]},
                       "wireframe": {"type": "lines", "sets": [
                           {"id": "read5", "title": "a", "note": "1 px", "lines": [[0, 0, 1, 1]]},
                           {"id": "all12", "title": "b", "note": "0.5 px", "lines": [[0, 0, 2, 2]]}]}}}


def _manifest():
    return {"schema": "parallax.showcase.explainer", "version": 1, "generated_at": "x",
            "match": {"event_key": "2026cur", "match_key": "2026cur_f1m1", "label": "Final 1"},
            "scenes": [
                {"id": "calibration", "section": "calibration", "kind": "layers", "title": "t",
                 "caption": "c", "base": {"type": "image", "url": "explainer/c.jpg", "width": 1920,
                                          "height": 723, "source_frame": 4644},
                 "data": "explainer/d.json",
                 "layers": [{"key": "tags", "title": "T", "colour": "#0f0", "on": True},
                            {"key": "wireframe", "title": "W", "colour": "#0ff", "on": True}],
                 "controls": [{"type": "blend", "layer": "wireframe", "label": "Tags used",
                               "from": "read5", "to": "all12", "value": 0}]},
                {"id": "detection", "section": "detection", "kind": "layers", "title": "t",
                 "caption": "c", "base": {"type": "video", "url": "explainer/m.mp4",
                                          "poster": "explainer/m.jpg", "width": 1280, "height": 482,
                                          "fps": 30.0, "n_frames": 2, "source_frame0": 3864,
                                          "source_step": 2.0},
                 "data": "explainer/d.json",
                 "layers": [{"key": "robots", "title": "R", "colour": "#fff", "on": True}],
                 "controls": [{"type": "threshold", "layers": ["robots"], "label": "Min", "min": 0.35,
                               "max": 1.0, "step": 0.01, "value": 0.35}]},
                {"id": "depth", "section": "depth", "kind": "compare", "title": "t", "caption": "c",
                 "mode": "wipe", "labels": ["Camera", "Depth"],
                 "media": {"type": "video", "url": "explainer/s.mp4", "poster": "explainer/s.jpg",
                           "layout": "stacked", "width": 1280, "height": 482, "fps": 30.0,
                           "n_frames": 300}}]}


def test_valid_docs_pass():
    assert E.validate_layers_doc(_layers_doc()) == []
    assert E.validate_manifest(_manifest(), {"explainer/d.json": _layers_doc()}) == []


def test_layers_doc_problems_found():
    d = _layers_doc()
    d["layers"]["robots"]["samples"].pop()
    d["layers"]["wireframe"]["sets"][1]["lines"] = [[0, 0, 2, 2, 3, 3]]
    d["frames"] = [3868, 3864]
    errs = " | ".join(E.validate_layers_doc(d))
    assert "1 samples for 2 frames" in errs and "topology differs" in errs and "ascending" in errs
    d2 = _layers_doc()
    d2["layers"]["robots"]["samples"][0][0][5] = "red"
    assert any("bad box" in e for e in E.validate_layers_doc(d2))


@pytest.mark.parametrize("mutate,needle", [
    (lambda m: m["scenes"][0].pop("caption"), "missing caption"),
    (lambda m: m["scenes"][0].update(section="tracking"), "bad section"),
    (lambda m: m["scenes"][1]["base"].pop("source_step"), "missing source_step"),
    (lambda m: m["scenes"][1]["controls"][0].update(layers=["persons"]), "control on persons"),
    (lambda m: m["scenes"][0]["controls"][0].update(to="all18"), "blend sets"),
    (lambda m: m["scenes"][1]["layers"].append({"key": "ghosts", "title": "G", "colour": "#000",
                                                "on": False}), "ghosts not in"),
    (lambda m: m["scenes"][2]["media"].pop("layout"), "missing layout"),
    (lambda m: m["scenes"][2].update(mode="slide"), "bad mode"),
    (lambda m: m["scenes"].append(copy.deepcopy(m["scenes"][0])), "duplicate scene ids"),
])
def test_manifest_problems_found(mutate, needle):
    m = _manifest()
    mutate(m)
    errs = E.validate_manifest(m, {"explainer/d.json": _layers_doc()})
    assert any(needle in e for e in errs), errs


def test_merge_scenes_keeps_unbuilt_drops_skipped_and_orders():
    old = [{"id": "fuel"}, {"id": "detection", "v": 1}, {"id": "depth"}]
    new = [{"id": "detection", "v": 2}, {"id": "calibration"}]
    out = E.merge_scenes(old, new, rebuilt={"detection", "calibration", "depth"})
    assert [s["id"] for s in out] == ["calibration", "detection", "fuel"]     # depth rebuilt + skipped
    assert out[1]["v"] == 2


def test_scene_ids_and_sections_are_the_contracts():
    assert set(E.SCENE_SECTION) == set(E.SCENE_ORDER)
    assert set(E.SCENE_SECTION.values()) <= set(E.SECTIONS)
    assert E.SCENE_ORDER.index("calibration") < E.SCENE_ORDER.index("detection") \
        < E.SCENE_ORDER.index("masks") < E.SCENE_ORDER.index("identity") \
        < E.SCENE_ORDER.index("depth") < E.SCENE_ORDER.index("fuel")


def test_match_label():
    assert E.match_label_of("2026cur_f1m1") == "Final 1"
    assert E.match_label_of("2026cur_qm8") == "Qual 8"
