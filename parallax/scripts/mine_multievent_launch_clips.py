#!/usr/bin/env python3
"""Mine diverse multi-event candidate launch clips across 2026 events for VLM teacher distillation.

Strictly EXCLUDES 2026cur_qm22 and 2026cur_qm84 from the unlabeled pool so our
gold evaluation matches remain 100% uncontaminated. Also exports a 120-clip
calibration subset from 2026cur_qm84 (with GT labels stored separately) so we can
measure the VLM teacher's exact precision/recall before trusting its pseudo-labels.

Outputs:
  - <out>/multievent_mined.npz : 18x96x96 LaunchNet clips + scalars + metadata
  - <out>/vlm_strips.tar       : 512x512 2x2 RGB temporal contact strips + manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_run as ffr
from web.field.field_model import FieldModel
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector
from web.field.fuel_launch_net import build_launch_clip, canonical_crop_rect
from web.field.occlusion import hub_prisms
from web.scouting import field_rules

HELD_OUT_MATCHES = {"2026cur_qm22", "2026cur_qm84"}


def _make_vlm_strip(
    frs: list[np.ndarray],
    rbs: list[Sequence[float]],
    dx_tgt: float,
    kind: str,
    tile: int = 256,
) -> bytes:
    """Create a crisp 2x2 (512x512) RGB temporal montage showing the robot (cyan box)
    and its target direction (arrow) across 4 timestamps (~0.8 s) — NOT flipped, so
    visual arena landmarks stay natural for the VLM."""
    n = len(frs)
    idxs = [int(round(i * (n - 1) / 3.0)) for i in range(4)]
    mid = idxs[1]
    h0, w0 = frs[mid].shape[:2]
    # Use a wider context window around the robot + upper launch corridor so VLM sees full arc
    x1, y1, x2, y2 = [float(v) for v in rbs[mid]]
    bw, bh = max(24.0, x2 - x1), max(24.0, y2 - y1)
    if dx_tgt >= 0:
        cx1, cx2 = x1 - 0.9 * bw, x2 + 2.6 * bw
    else:
        cx1, cx2 = x1 - 2.6 * bw, x2 + 0.9 * bw
    cy1, cy2 = y1 - 2.8 * bh, y2 + 0.4 * bh
    # Keep roughly square aspect so balls don't distort
    cw, ch = cx2 - cx1, cy2 - cy1
    side = max(cw, ch, 160.0)
    mx, my = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
    ix1 = max(0, int(round(mx - side * 0.5)))
    iy1 = max(0, int(round(my - side * 0.5)))
    ix2 = min(w0, int(round(mx + side * 0.5)))
    iy2 = min(h0, int(round(my + side * 0.5)))
    cw_a = max(16, ix2 - ix1)
    ch_a = max(16, iy2 - iy1)

    tiles = []
    for k, fi in enumerate(idxs):
        crop = frs[fi][iy1:iy2, ix1:ix2]
        # Deinterlace quickly for crisp VLM readability (average even/odd rows)
        if crop.shape[0] >= 4:
            e = crop[0::2]
            o = crop[1::2]
            nh = min(len(e), len(o))
            crop = cv2.resize(cv2.addWeighted(e[:nh], 0.5, o[:nh], 0.5, 0.0), (tile, tile), interpolation=cv2.INTER_AREA)
        else:
            crop = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
        # Draw cyan box on query robot
        bx1, by1, bx2, by2 = [float(v) for v in rbs[fi]]
        px1 = int(round((bx1 - ix1) * tile / cw_a))
        py1 = int(round((by1 - iy1) * tile / ch_a))
        px2 = int(round((bx2 - ix1) * tile / cw_a))
        py2 = int(round((by2 - iy1) * tile / ch_a))
        cv2.rectangle(crop, (max(1, px1), max(1, py1)), (min(tile - 2, px2), min(tile - 2, py2)), (255, 255, 0), 2)
        # Draw target direction arrow at top corner of tile 0
        if k == 0:
            ax0 = tile - 58 if dx_tgt >= 0 else 58
            ax1 = tile - 14 if dx_tgt >= 0 else 14
            cv2.arrowedLine(crop, (ax0, 22), (ax1, 22), (0, 200, 255), 3, tipLength=0.45)
        cv2.putText(crop, f"t{k+1}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, f"t{k+1}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)

    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else b""


def _pick_replays(db_path: Path, per_event: int = 5) -> list[tuple[str, str, str, Path]]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT id, event_key, match_key, source_video_path FROM replays "
        "WHERE status='complete' AND event_key IN ('2026cur','2026hop','2026cabl','2026cascmp') "
        "ORDER BY event_key, match_key, created_at DESC"
    ).fetchall()
    conn.close()
    seen_mk = set(HELD_OUT_MATCHES)
    by_ev: dict[str, list] = defaultdict(list)
    for rid, ev, mk, vp in rows:
        if not mk or mk in seen_mk:
            continue
        p = Path(vp) if vp else None
        if p and not p.is_file():
            p = REPO / "web" / "uploads" / p.name
        rdir = REPO / "web" / "replays" / rid
        if p and p.is_file() and (rdir / "meta.json").is_file() and (rdir / "draw.jsonl.gz").is_file():
            seen_mk.add(mk)
            by_ev[ev].append((rid, ev, mk, p))
    picked = []
    rng = random.Random(42)
    for ev in sorted(by_ev):
        cands = by_ev[ev]
        rng.shuffle(cands)
        picked.extend(cands[:per_event])
    return picked


def _mine_one_replay(
    rid: str, ev: str, mk: str, vpath: Path,
    cfg: FuelLaunchConfig, fm: FieldModel, prisms, az: float, person_model,
    max_clips: int = 90,
    gt_sec_state: dict | None = None,
) -> list[dict]:
    replay_dir = REPO / "web" / "replays" / rid
    meta = json.loads((replay_dir / "meta.json").read_text())
    try:
        views = ffr._load_replay_views(meta, main_only=True)
    except Exception as e:
        print(f"  skip {mk}: {e}", flush=True)
        return []
    v_main = views[0]
    w, h = v_main.cal.image_size
    draw_by_fn = ffr._load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in (meta.get("frames") or ()) if "frame_num" in f}
    if len(meta_by_fn) < 50:
        return []

    det = FuelLaunchDetector((fm.length_m, fm.width_m), views, cfg=cfg, prisms=prisms, alliance_zone_x=az)
    team_al_cnt = defaultdict(lambda: defaultdict(int))
    for mrec in meta_by_fn.values():
        for r in mrec.get("robots") or ():
            if r.get("team_number") and r.get("alliance"):
                team_al_cnt[str(r["team_number"])][str(r["alliance"])] += 1
    team_al = {t: max(c.items(), key=lambda kv: kv[1])[0] for t, c in team_al_cnt.items()}

    meta_fns = sorted(meta_by_fn)
    cap = cv2.VideoCapture(str(vpath))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta_fns[0])
    needed = set(meta_fns)
    last_fn = meta_fns[-1]
    fi = meta_fns[0]
    cached_p = []
    last_pt = -1e9
    by_sec: dict[int, list[dict]] = defaultdict(list)

    while fi <= last_fn:
        if fi not in needed:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full = cap.read()
        if not ok:
            break
        cx, cy, cw, ch = v_main.crop
        mbgr = full[cy:cy + ch, cx:cx + cw]
        t_s = fi / vid_fps
        if person_model is not None and (t_s - last_pt) >= 0.65:
            res = person_model(mbgr, classes=[0], conf=0.30, verbose=False)
            cached_p = res[0].boxes.xyxy.cpu().numpy().tolist() if res and res[0].boxes is not None else []
            last_pt = t_s

        mrec = meta_by_fn[fi]
        drec = draw_by_fn.get(fi) or {}
        slot_info = {}
        for r in mrec.get("robots") or ():
            if r.get("slot") and r.get("team_number") and r.get("field_pos"):
                tk = str(r["team_number"])
                al = team_al.get(tk, str(r.get("alliance") or "blue"))
                slot_info[r["slot"]] = (tk, al, float(r["field_pos"][0]), float(r["field_pos"][1]))

        rlist, rboxes, by_r = [], [], {}
        for e in drec.get("main") or ():
            box = e.get("box")
            if not box or e.get("ghost"):
                continue
            rboxes.append(box)
            info = slot_info.get(e.get("slot"))
            if info:
                rec = {"key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": box}
                rlist.append(rec)
                by_r[info[0]] = rec
        states = det.update(t_s, {"main": mbgr}, {"main": rlist},
                            person_boxes={"main": cached_p}, all_robot_boxes={"main": rboxes})
        sec = int(fi / vid_fps)
        by_sec[sec].append({
            "bgr": mbgr, "by_r": by_r, "other_all": rboxes + cached_p, "states": states,
        })
        fi += 1
    cap.release()

    # Collect candidates across buckets (passing-rich, shooting-rich, hard-negatives)
    buckets: dict[str, list[tuple[float, int, str, dict]]] = defaultdict(list)
    static_masks = list(getattr(v_main.cal, "masks", ()) or ()) + list(v_main.masks or ())
    for sec in sorted(by_sec):
        fbuf = by_sec[sec]
        if len(fbuf) < 3:
            continue
        teams = set(fbuf[len(fbuf) // 2]["by_r"].keys())
        for tk in teams:
            frs, rbs, obs, cl_s, cl_p, xs, ys, als = [], [], [], [], [], [], [], []
            for item in fbuf:
                r = item["by_r"].get(tk)
                if r is None:
                    continue
                frs.append(item["bgr"]); rbs.append(r["box"])
                obs.append([b for b in item["other_all"] if b != r["box"]])
                st = item["states"].get(tk) or {}
                cl_s.append(float(st.get("shoot_score", 0.0)))
                cl_p.append(float(st.get("pass_score", 0.0)))
                xs.append(r["x"]); ys.append(r["y"]); als.append(r["alliance"])
            if len(frs) < 3:
                continue
            mid = len(frs) // 2
            rx, ry, al = float(np.mean(xs)), float(np.mean(ys)), als[mid]
            ax = rx if al == "blue" else (fm.length_m - rx)
            is_own = ax <= az + cfg.shoot_zone_margin_m
            kind = "shooting" if is_own else "passing"
            ms = float(np.mean(cl_s)); mp = float(np.mean(cl_p))
            meta_c = {"frs": frs, "rbs": rbs, "obs": obs, "rx": rx, "ry": ry, "ax": ax, "al": al,
                      "kind": kind, "ms": ms, "mp": mp}
            if gt_sec_state is not None:
                gst = gt_sec_state.get((tk, sec), "idle")
                if gst == "unknown":
                    continue
                buckets[f"gt_{gst}"].append((max(ms, mp), sec, tk, meta_c))
            else:
                if kind == "passing" and mp >= 0.15:
                    buckets["pass_cand"].append((mp, sec, tk, meta_c))
                elif kind == "passing" and ax <= fm.length_m - az - 0.5:
                    buckets["pass_low"].append((mp + random.random() * 0.05, sec, tk, meta_c))
                elif kind == "shooting" and ms >= 0.15:
                    buckets["shoot_cand"].append((ms, sec, tk, meta_c))
                else:
                    buckets["idle_neg"].append((max(ms, mp) + random.random() * 0.05, sec, tk, meta_c))

    # Subsample with temporal spacing (>=2s between clips of same robot)
    rng = random.Random(hash(mk) & 0xFFFFFFFF)
    if gt_sec_state is not None:
        quotas = {"gt_passing": 40, "gt_firing": 45, "gt_idle": 45}
    else:
        quotas = {
            "pass_cand": int(max_clips * 0.42),
            "pass_low": int(max_clips * 0.14),
            "shoot_cand": int(max_clips * 0.24),
            "idle_neg": int(max_clips * 0.20),
        }

    picked = []
    used_rs: dict[str, list[int]] = defaultdict(list)
    for bname, q in quotas.items():
        items = buckets.get(bname, [])
        if bname in ("pass_cand", "shoot_cand"):
            # Mix top-scoring + random mid-scoring for diversity
            items.sort(key=lambda x: -x[0])
            top_half = items[:q]
            rest = items[q:]
            rng.shuffle(rest)
            items = top_half[: q // 2] + rest[: q] + top_half[q // 2:]
        else:
            rng.shuffle(items)
        got = 0
        for _sc, sec, tk, mc in items:
            if got >= q:
                break
            if any(abs(sec - s0) < 2 for s0 in used_rs[tk]):
                continue
            used_rs[tk].append(sec)
            got += 1

            al, rx, ry, kind = mc["al"], mc["rx"], mc["ry"], mc["kind"]
            tgt3 = ((4.62 if al == "blue" else fm.length_m - 4.62), fm.width_m * 0.5, 1.85) if kind == "shooting" else (
                (az * 0.55 if al == "blue" else fm.length_m - az * 0.55), ry, 1.10
            )
            tgt_uv = v_main.cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(w, h))
            mid = len(mc["rbs"]) // 2
            rcx = 0.5 * (mc["rbs"][mid][0] + mc["rbs"][mid][2])
            bh = max(16.0, mc["rbs"][mid][3] - mc["rbs"][mid][1])
            dx_tgt = (tgt_uv[0] - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
            clip = build_launch_clip(mc["frs"], mc["rbs"], dx_tgt, other_boxes_per_frame=mc["obs"],
                                     static_masks=static_masks, cfg=cfg)
            cl_max = min(max(mc["ms"], mc["mp"]), 3.0) / 3.0
            sc_vec = np.array([0.0, 0.0, 0.0, 0.0, min(bh / 300.0, 1.0), 1.0, cl_max, 0.0], np.float32)
            jpg = _make_vlm_strip(mc["frs"], mc["rbs"], dx_tgt, kind)
            picked.append({
                "id": f"{mk}_{tk}_s{sec:03d}",
                "event": ev, "match": mk, "robot": tk, "sec": sec,
                "kind": kind, "bucket": bname, "dx_sign": "right" if dx_tgt >= 0 else "left",
                "ax": round(mc["ax"], 2), "cl_shoot": round(mc["ms"], 3), "cl_pass": round(mc["mp"], 3),
                "gt": gt_sec_state.get((tk, sec), "idle") if gt_sec_state is not None else "unlabeled",
                "clip": clip, "scalars": sc_vec, "jpg": jpg,
            })
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_launch/vlm_pool"))
    ap.add_argument("--per-event", type=int, default=5, help="Unlabeled matches per event (x4 events = 20 matches)")
    ap.add_argument("--max-per-match", type=int, default=85)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    az = field_rules.auto_rules(2026).alliance_zone_x
    # Disable LaunchNet during mining so we use fast pure classical scores
    cfg = FuelLaunchConfig(use_net=False)

    from ultralytics import YOLO
    person_model = YOLO(str(REPO / "yolo26n.pt"))

    all_items = []

    # 1. Calibration set from 2026cur_qm84 (for measuring VLM teacher precision/recall!)
    gt84 = json.loads((REPO / "data/eval/fuel/firing_gt/2026cur_qm84.json").read_text())
    gt_sec = {}
    fps_gt = float(gt84["fps"])
    for team, ivs in gt84["robots"].items():
        for f0, f1, st in ivs:
            for s in range(int(f0 / fps_gt), int(f1 / fps_gt) + 1):
                if max(0.0, min(f1, (s + 1) * fps_gt) - max(f0, s * fps_gt)) / fps_gt >= 0.5:
                    gt_sec[(str(team), s)] = st
    v84 = ffr._resolve_video(gt84["replay_id"], REPO / "frc_scorer.db", None)
    cal_items = _mine_one_replay(
        gt84["replay_id"], "2026cur", "2026cur_qm84_cal", v84,
        cfg, fm, prisms, az, person_model, max_clips=130, gt_sec_state=gt_sec,
    )
    print(f"Calibration set (qm84): {len(cal_items)} clips", flush=True)
    all_items.extend(cal_items)

    # 2. Multi-event unlabeled pool (20 matches across 2026cur, 2026hop, 2026cabl, 2026cascmp)
    replays = _pick_replays(REPO / "frc_scorer.db", per_event=args.per_event)
    print(f"Mining {len(replays)} multi-event replays...", flush=True)
    for rid, ev, mk, vp in replays:
        t1 = time.perf_counter()
        its = _mine_one_replay(rid, ev, mk, vp, cfg, fm, prisms, az, person_model, max_clips=args.max_per_match)
        all_items.extend(its)
        print(f"  {mk} ({ev}): {len(its)} clips ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Save .npz (for LaunchNet distillation) + vlm_strips.tar (for fast upload to Vast.ai)
    npz_path = out_dir / "multievent_mined.npz"
    np.savez_compressed(
        npz_path,
        id=np.array([x["id"] for x in all_items]),
        event=np.array([x["event"] for x in all_items]),
        match=np.array([x["match"] for x in all_items]),
        robot=np.array([x["robot"] for x in all_items]),
        sec=np.array([x["sec"] for x in all_items], np.int32),
        kind=np.array([x["kind"] for x in all_items]),
        bucket=np.array([x["bucket"] for x in all_items]),
        gt=np.array([x["gt"] for x in all_items]),
        ax=np.array([x["ax"] for x in all_items], np.float32),
        cl_shoot=np.array([x["cl_shoot"] for x in all_items], np.float32),
        cl_pass=np.array([x["cl_pass"] for x in all_items], np.float32),
        clip=np.stack([x["clip"] for x in all_items], axis=0),
        scalars=np.stack([x["scalars"] for x in all_items], axis=0),
    )

    manifest = [
        {k: v for k, v in x.items() if k not in ("clip", "scalars", "jpg")}
        for x in all_items
    ]
    tar_path = out_dir / "vlm_strips.tar"
    import io
    with tarfile.open(tar_path, "w") as tf:
        mbytes = json.dumps(manifest, indent=1).encode("utf-8")
        ti = tarfile.TarInfo("manifest.json"); ti.size = len(mbytes)
        tf.addfile(ti, io.BytesIO(mbytes))
        for x in all_items:
            jb = x["jpg"]
            ti = tarfile.TarInfo(f"strips/{x['id']}.jpg"); ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))

    print(f"DONE in {time.perf_counter()-t0:.1f}s | {len(all_items)} total clips | "
          f"npz={npz_path.stat().st_size/1e6:.1f} MB | tar={tar_path.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
