#!/usr/bin/env python3
"""Post-process a Manta Sim 2025 film: lens distortion, 2025 broadcast composite, image-space truth.

The film itself is rendered locally (git-excluded harness, team 3128's engine) as three PINHOLE renders with a
margin on every side, one per broadcast camera, from our real 2025hop calibrations. This script only reads our
calibrations and the harness output:

  cams --out cams.json       camera config for the harness: K, D, rvec/tvec (+ R), image size, composite crop,
                             render margin and the margin render's K (cx + m, cy + m)
  compose FILM_DIR           each view distorted with the calibration's own lens model (exact inverse map via
                             cv2.undistortPointsIter, P = K_render; linear for RGB, nearest for the ID pass),
                             pasted at its crop of a 1920x1080 composite (gaps a dark neutral grey) ->
                             FILM_DIR/film.mp4 (H.264, every frame kept: frame idx == truth idx),
                             FILM_DIR/composite/id/%06d.png (16-bit uid, composite coords),
                             FILM_DIR/image-truth.jsonl (per frame, view, visible uid: pixels, bbox, centroid,
                             projected 3D centre via CameraCalibration + crop offset)
  check FILM_DIR             alignment: projected 3D centre vs ID-mask centroid / bbox for pieces with >= 30 px;
                             median / p95 px error per view; overlay JPGs (truth centres, branch letters)

  .venv/bin/python scripts/sim2025_film_post.py cams --out data/sonar/legacy2025/film/cams.json
  .venv/bin/python scripts/sim2025_film_post.py compose data/sonar/legacy2025/film/out/seed1
  .venv/bin/python scripts/sim2025_film_post.py check data/sonar/legacy2025/film/out/seed1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.field.calibration import CameraCalibration  # noqa: E402

VIEWS = ("main", "corner_left", "corner_right")
DEFAULT_CALIBS = {
    "main": "web/uploads/calibration_2025hop_main__20261111-230036-747550.json",
    "corner_left": "web/uploads/calibration_2025hop_corner_left__20261112-002007-907170.json",
    "corner_right": "web/uploads/calibration_2025hop_corner_right__20261112-002007-908074.json",
}
DEFAULT_LAYOUT = "web/uploads/composite_layout_2025hop.json"
FRAME_SIZE = (1920, 1080)
GAP_BGR = (28, 27, 26)          # dark neutral grey between panels
MARGIN_FRAC = 0.12              # render margin, fraction of the view's larger side
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
CHECK_MIN_PX = 30


# ---------------------------------------------------------------------------------------------------------
# camera config
def load_calibration(path) -> CameraCalibration:
    """A calibration JSON, bare or wrapped under "calibration" (web/uploads versions)."""
    d = json.loads(Path(path).read_text())
    return CameraCalibration.from_json(d.get("calibration", d))


def undistort_points(pts, K, D, P) -> np.ndarray:
    """Distorted pixels (N, 2) of camera (K, D) -> ideal pinhole pixels of camera matrix P, iterated to
    convergence (OpenCV's default is a fixed 5 iterations, short of exact towards the corners)."""
    return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), np.asarray(K, float),
                               np.asarray(D, float).reshape(-1, 1), R=None, P=np.asarray(P, float),
                               criteria=UNDISTORT_CRITERIA).reshape(-1, 2)


def undistort_map(K, D, size, K_render) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel (u_d, v_d) of the final (distorted) W x H view: where to sample the pinhole render whose
    intrinsics are K_render. Exact inverse of cv2.projectPoints' distortion (iterated to 1e-12)."""
    W, H = int(size[0]), int(size[1])
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    und = undistort_points(pts, K, D, K_render).reshape(H, W, 2)
    return und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)


def required_margin(K, D, size) -> float:
    """Pixels the undistorted image reaches beyond the view on any side (border pixels only)."""
    W, H = int(size[0]), int(size[1])
    xs, ys = np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)
    border = np.concatenate([np.stack([xs, np.zeros(W)], 1), np.stack([xs, np.full(W, H - 1.0)], 1),
                             np.stack([np.zeros(H), ys], 1), np.stack([np.full(H, W - 1.0), ys], 1)])
    und = undistort_points(border, K, D, K).reshape(-1, 2)
    over = max(-und[:, 0].min(), -und[:, 1].min(), und[:, 0].max() - (W - 1), und[:, 1].max() - (H - 1), 0.0)
    return float(over)


def build_cams(calib_paths: dict | None = None, layout_path=DEFAULT_LAYOUT, margin_frac: float = MARGIN_FRAC,
               root: Path = ROOT) -> dict:
    """Camera config for the film harness from our calibration files + the composite layout."""
    calib_paths = calib_paths or DEFAULT_CALIBS
    layout = json.loads((root / layout_path).read_text() if not Path(layout_path).is_absolute() else Path(layout_path).read_text())
    views = []
    for name in VIEWS:
        p = Path(calib_paths[name])
        p = p if p.is_absolute() else root / p
        cal = load_calibration(p)
        if cal.mode != "pinhole":
            raise ValueError(f"{name}: calibration mode {cal.mode!r}, the film harness needs pinhole")
        W, H = (int(x) for x in cal.image_size)
        crop = [int(x) for x in layout["cameras"][name]["crop"]]
        if (crop[2], crop[3]) != (W, H):
            raise ValueError(f"{name}: layout crop {crop[2:]} != calibration image size {[W, H]}")
        need = required_margin(cal.K, cal.D, (W, H))
        m = max(int(round(margin_frac * max(W, H))), int(math.ceil(need)) + 4)
        Kr = np.array(cal.K, float).copy()
        Kr[0, 2] += m
        Kr[1, 2] += m
        R, _ = cv2.Rodrigues(np.asarray(cal.rvec, float))
        views.append({
            "name": name, "calibration": str(p.relative_to(root) if p.is_relative_to(root) else p),
            "image_size": [W, H], "crop": crop, "K": np.asarray(cal.K, float).tolist(),
            "D": np.asarray(cal.D, float).reshape(-1).tolist(), "rvec": np.asarray(cal.rvec, float).reshape(-1).tolist(),
            "tvec": np.asarray(cal.tvec, float).reshape(-1).tolist(), "R": R.tolist(), "margin": m,
            "margin_needed": round(need, 2), "render_size": [W + 2 * m, H + 2 * m], "K_render": Kr.tolist(),
            "field_season": cal.field_season,
        })
    return {"frame_size": list(layout.get("frame_size", FRAME_SIZE)), "layout": str(layout_path),
            "gap_bgr": list(GAP_BGR), "views": views}


def cmd_cams(a) -> None:
    calibs = dict(DEFAULT_CALIBS)
    for name in VIEWS:
        v = getattr(a, name)
        if v:
            calibs[name] = v
    cams = build_cams(calibs, a.layout)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cams, indent=1))
    for v in cams["views"]:
        print(f"{v['name']:<12} {v['image_size'][0]}x{v['image_size'][1]} crop {v['crop']} margin {v['margin']} "
              f"(needs {v['margin_needed']}) render {v['render_size'][0]}x{v['render_size'][1]}")
    print(f"-> {a.out}")


# ---------------------------------------------------------------------------------------------------------
# film I/O
def load_film(film_dir: Path) -> tuple[dict, dict]:
    meta = json.loads((film_dir / "meta.json").read_text())
    cams = json.loads((film_dir / "cams.json").read_text())
    return meta, cams


def read_truth(film_dir: Path):
    with open(film_dir / "truth.jsonl") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def calibrations(cams: dict) -> dict:
    out = {}
    for v in cams["views"]:
        out[v["name"]] = CameraCalibration.from_json({
            "K": v["K"], "D": v["D"], "rvec": v["rvec"], "tvec": v["tvec"], "image_size": v["image_size"],
            "crop_region": None, "field_season": v.get("field_season", "2025-reefscape-welded"), "mode": "pinhole"})
    return out


@lru_cache(maxsize=None)
def _letters() -> dict:
    from scripts.manta_sim_2025_truth import branch_letter_map
    from web.field.field_model import FieldModel
    return branch_letter_map(FieldModel.load("2025-reefscape-welded"))


def branch_letter(side: str, index: int) -> str:
    return _letters()[(side, int(index))]


# ---------------------------------------------------------------------------------------------------------
# compose
_W: dict = {}


def _init_worker(film_dir: str, meta: dict, cams: dict) -> None:
    cv2.setNumThreads(1)
    _W["dir"] = Path(film_dir)
    _W["meta"], _W["cams"] = meta, cams
    raw = {v["name"]: v for v in meta["views"]}
    _W["views"] = []
    for v in cams["views"]:
        mx, my = undistort_map(v["K"], v["D"], v["image_size"], v["K_render"])
        fx, fy = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        r = raw[v["name"]]
        _W["views"].append({"name": v["name"], "crop": v["crop"], "src": (r["x"], r["y"], *r["render_size"]),
                            "mx": mx, "my": my, "fx": fx, "fy": fy})


def compose_frame(k: int, film_dir: Path | None = None):
    """(composite BGR, composite uid uint16) for frame k."""
    d = film_dir or _W["dir"]
    rgb = cv2.imread(str(d / "raw" / "rgb" / f"{k:06d}.jpg"), cv2.IMREAD_COLOR)
    uid = cv2.imread(str(d / "raw" / "id" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
    if rgb is None or uid is None:
        raise FileNotFoundError(f"frame {k}: raw render missing in {d}")
    Wf, Hf = _W["cams"]["frame_size"]
    comp = np.empty((Hf, Wf, 3), np.uint8)
    comp[:] = _W["cams"].get("gap_bgr", GAP_BGR)
    cid = np.zeros((Hf, Wf), np.uint16)
    for v in _W["views"]:
        x0, y0, w, h = v["src"]
        cx, cy, cw, ch = v["crop"]
        comp[cy:cy + ch, cx:cx + cw] = cv2.remap(rgb[y0:y0 + h, x0:x0 + w], v["fx"], v["fy"], cv2.INTER_LINEAR,
                                                 borderMode=cv2.BORDER_REPLICATE)
        cid[cy:cy + ch, cx:cx + cw] = cv2.remap(uid[y0:y0 + h, x0:x0 + w], v["mx"], v["my"], cv2.INTER_NEAREST,
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return comp, cid


def uid_stats(cid: np.ndarray, crop) -> dict:
    """uid -> (pixels, [x0, y0, x1, y1) bbox, (cx, cy) centroid), composite coordinates, inside one view's crop."""
    cx, cy, cw, ch = crop
    sub = cid[cy:cy + ch, cx:cx + cw]
    ys, xs = np.nonzero(sub)
    if not len(ys):
        return {}
    u = sub[ys, xs]
    order = np.argsort(u, kind="stable")
    u, ys, xs = u[order], ys[order], xs[order]
    uniq, start, counts = np.unique(u, return_index=True, return_counts=True)
    x0, x1 = np.minimum.reduceat(xs, start), np.maximum.reduceat(xs, start)
    y0, y1 = np.minimum.reduceat(ys, start), np.maximum.reduceat(ys, start)
    mx, my = np.add.reduceat(xs.astype(np.float64), start) / counts, np.add.reduceat(ys.astype(np.float64), start) / counts
    return {int(q): (int(n), [int(a) + cx, int(b) + cy, int(c) + cx + 1, int(e) + cy + 1], (float(f) + cx, float(g) + cy))
            for q, n, a, b, c, e, f, g in zip(uniq, counts, x0, y0, x1, y1, mx, my)}


def _compose_job(k: int):
    comp, cid = compose_frame(k)
    cv2.imwrite(str(_W["dir"] / "composite" / "id" / f"{k:06d}.png"), cid)
    stats = {v["name"]: uid_stats(cid, v["crop"]) for v in _W["views"]}
    return k, comp.tobytes(), stats


def _ident(o: dict) -> dict:
    keep = ("robot", "team", "side", "piece_id", "index", "level", "slot", "face", "high", "target", "missed", "lands_as_piece")
    out = {k: o[k] for k in keep if k in o and o[k] is not None}
    if o.get("category") == "branch":
        out["letter"] = branch_letter(o["side"], o["index"])
    if o.get("category") == "in_flight" and o.get("branch"):
        out["branch_letter"] = branch_letter(o["branch"]["side"], o["branch"]["index"])
        out["branch"] = o["branch"]
    return out


def image_truth_line(truth: dict, stats: dict, cals: dict, cams: dict) -> dict:
    objs = {o["uid"]: o for o in truth["objects"]}
    out = {"frame": truth["frame"], "t": truth["t"], "views": {}}
    for v in cams["views"]:
        st = stats.get(v["name"], {})
        cx, cy = v["crop"][:2]
        uids = [u for u in st if u in objs]
        pts = np.array([objs[u]["center"] for u in uids], float).reshape(-1, 3)
        uv, ok = cals[v["name"]].project_checked(pts, margin_px=None) if len(pts) else (np.zeros((0, 2)), np.zeros(0, bool))
        rows = []
        for j, u in enumerate(uids):
            o = objs[u]
            n, bbox, cen = st[u]
            rows.append({"uid": u, "kind": o["kind"], "category": o["category"], "px": n, "bbox": bbox,
                         "centroid": [round(cen[0], 2), round(cen[1], 2)],
                         "proj": [round(float(uv[j, 0]) + cx, 2), round(float(uv[j, 1]) + cy, 2)] if ok[j] else None,
                         **_ident(o)})
        out["views"][v["name"]] = rows
    unknown = sorted({u for s in stats.values() for u in s if u not in objs})
    if unknown:
        out["unknown_uids"] = unknown
    return out


def frame_count(mp4: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def cmd_compose(a) -> None:
    d = Path(a.film_dir)
    meta, cams = load_film(d)
    n = meta["frames"]
    truths = list(read_truth(d))
    if len(truths) != n:
        raise SystemExit(f"truth.jsonl has {len(truths)} lines, meta says {n} frames")
    (d / "composite" / "id").mkdir(parents=True, exist_ok=True)
    cals = calibrations(cams)
    Wf, Hf = cams["frame_size"]
    mp4 = d / "film.mp4"
    tmp = d / "film.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{Wf}x{Hf}", "-framerate", str(meta["fps"]), "-i", "-", "-c:v", "libx264",
                           "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           "-an", str(tmp)], stdin=subprocess.PIPE)
    workers = a.workers or max(1, min(12, (os.cpu_count() or 4) - 2))
    with open(d / "image-truth.jsonl", "w") as it, \
            Pool(workers, initializer=_init_worker, initargs=(str(d), meta, cams)) as pool:
        for k, comp, stats in pool.imap(_compose_job, range(n), chunksize=4):
            ff.stdin.write(comp)
            it.write(json.dumps(image_truth_line(truths[k], stats, cals, cams)) + "\n")
            if (k + 1) % 500 == 0:
                print(f"  composed {k + 1}/{n}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    tmp.replace(mp4)
    nf = frame_count(mp4)
    status = "OK" if nf == n else "MISMATCH"
    print(f"{mp4}: {nf} video frames, {n} truth lines, {n} image-truth lines -> {status}")
    meta["composite"] = {"mp4": str(mp4), "video_frames": nf, "truth_frames": n, "frame_count_ok": nf == n,
                         "crf": a.crf, "gap_bgr": cams.get("gap_bgr", list(GAP_BGR))}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    if nf != n:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------
# check
COLORS = {"robot": (255, 255, 255), "coral": (60, 220, 255), "algae": (120, 255, 60)}


def draw_overlay(comp: np.ndarray, truth: dict, line: dict) -> np.ndarray:
    img = comp.copy()
    objs = {o["uid"]: o for o in truth["objects"]}
    for vname, rows in line["views"].items():
        for r in rows:
            col = COLORS.get(r["kind"], (255, 0, 255))
            x0, y0, x1, y1 = r["bbox"]
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, 1)
            if r["proj"]:
                p = (int(round(r["proj"][0])), int(round(r["proj"][1])))
                cv2.circle(img, p, 4, (0, 0, 255), -1)
            c = (int(round(r["centroid"][0])), int(round(r["centroid"][1])))
            cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, 8, 1)
            o = objs[r["uid"]]
            if r["category"] == "robot":
                label = str(o["team"])
            elif r["category"] == "branch":
                label = f"L{o['level']}{r['letter']}"
            elif r["category"] in ("in_flight", "hp_roll"):
                label = "fly" + (f">{r['branch_letter']}" if r.get("branch_letter") else ("x" if r.get("missed") else ""))
            elif r["category"] == "trough":
                label = "L1"
            else:
                label = r["category"][:4]
            if r["px"] >= 20 or r["category"] == "robot":
                cv2.putText(img, label, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, label, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.putText(img, f"frame {truth['frame']}  t={truth['t']:.2f}s  {truth['period']}  R {truth['score']['red']} - B {truth['score']['blue']}"
                "   red dot = projected 3D centre, cross = ID-mask centroid", (8, 1072), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def cmd_check(a) -> None:
    d = Path(a.film_dir)
    meta, cams = load_film(d)
    lines = [json.loads(s) for s in open(d / "image-truth.jsonl") if s.strip()]
    truths = list(read_truth(d))
    nf = frame_count(d / "film.mp4") if (d / "film.mp4").exists() else None
    print(f"frames: truth {len(truths)}, image-truth {len(lines)}, video {nf}, meta {meta['frames']} -> "
          f"{'OK' if len(truths) == len(lines) == nf == meta['frames'] else 'MISMATCH'}")
    report = {"frames": {"truth": len(truths), "image_truth": len(lines), "video": nf}, "views": {}}
    print(f"alignment (pieces with >= {CHECK_MIN_PX} ID px; px = |projected 3D centre - mask centroid|):")
    def summary(errs, inside):
        e = np.array(errs)
        return {"n": len(e), "median_px": round(float(np.median(e)), 2), "p95_px": round(float(np.percentile(e, 95)), 2),
                "max_px": round(float(e.max()), 2), "inside_bbox": round(sum(inside) / len(e), 4)}

    for v in cams["views"]:
        cx, cy, cw, ch = v["crop"]
        rows = []                         # (err, inside bbox, category, truncated by the panel edge)
        for ln in lines:
            for r in ln["views"][v["name"]]:
                if r["kind"] == "robot" or r["px"] < CHECK_MIN_PX or not r["proj"]:
                    continue
                e = math.hypot(r["proj"][0] - r["centroid"][0], r["proj"][1] - r["centroid"][1])
                x0, y0, x1, y1 = r["bbox"]
                px, py = r["proj"]
                inside = x0 <= px < x1 and y0 <= py < y1
                cut = x0 <= cx or y0 <= cy or x1 >= cx + cw or y1 >= cy + ch or not (cx <= px < cx + cw and cy <= py < cy + ch)
                rows.append((e, inside, r["category"], cut))
        if not rows:
            print(f"  {v['name']:<12} no pieces")
            continue
        rep = summary([r[0] for r in rows], [r[1] for r in rows])
        clean = [r for r in rows if not r[3]]
        rep["untruncated"] = summary([r[0] for r in clean], [r[1] for r in clean]) if clean else None
        cats = {}
        for r in clean:
            cats.setdefault(r[2], []).append(r[0])
        rep["untruncated_by_category"] = {c: {"n": len(x), "median_px": round(float(np.median(x)), 2),
                                              "p95_px": round(float(np.percentile(x, 95)), 2)} for c, x in sorted(cats.items())}
        report["views"][v["name"]] = rep
        u = rep["untruncated"] or {}
        print(f"  {v['name']:<12} all n={rep['n']:<6} median {rep['median_px']:5.2f} p95 {rep['p95_px']:6.2f} | not cut by the panel edge "
              f"n={u.get('n', 0):<6} median {u.get('median_px', float('nan')):5.2f} p95 {u.get('p95_px', float('nan')):6.2f} "
              f"inside bbox {100 * u.get('inside_bbox', 0):.1f}%")
        print("               " + "  ".join(f"{c} {s['median_px']}/{s['p95_px']} (n={s['n']})" for c, s in rep["untruncated_by_category"].items()))
    unknown = sum(1 for ln in lines if ln.get("unknown_uids"))
    print(f"frames with ID pixels of no truth object: {unknown}")
    report["frames_with_unknown_uids"] = unknown
    # Overlays: given frames, else the frames with the most visible objects at a few points in the match.
    if a.frames:
        picks = [int(x) for x in a.frames.split(",")]
    else:
        n = len(lines)
        picks = []
        for lo, hi in [(0.08, 0.2), (0.45, 0.6), (0.85, 0.98)]:
            rng = range(int(lo * n), max(int(lo * n) + 1, int(hi * n)))
            picks.append(max(rng, key=lambda k: sum(len(r) for r in lines[k]["views"].values())))
    _init_worker(str(d), meta, cams)
    outs = []
    for k in picks:
        comp, _ = compose_frame(k, d)
        p = d / f"overlay_{k:06d}.jpg"
        cv2.imwrite(str(p), draw_overlay(comp, truths[k], lines[k]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        outs.append(str(p))
    print("overlays: " + ", ".join(outs))
    report["overlays"] = outs
    (d / "check.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cams", help="camera config for the film harness")
    c.add_argument("--out", required=True)
    c.add_argument("--layout", default=DEFAULT_LAYOUT)
    for name in VIEWS:
        c.add_argument(f"--{name}", help=f"calibration JSON (default {DEFAULT_CALIBS[name]})")
    c.set_defaults(fn=cmd_cams)
    p = sub.add_parser("compose", help="distort + composite + mp4 + image-truth")
    p.add_argument("film_dir")
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--preset", default="medium")
    p.add_argument("--workers", type=int, default=0)
    p.set_defaults(fn=cmd_compose)
    k = sub.add_parser("check", help="3D-vs-ID alignment + overlay JPGs")
    k.add_argument("film_dir")
    k.add_argument("--frames", help="comma-separated frame indices for the overlays")
    k.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
