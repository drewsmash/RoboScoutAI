#!/usr/bin/env python3
"""Build authentic wide-tile lineup-card training examples from stored replays.

Extracts real `web.field.window_crops.wide_tile` tiles from clean, non-GT
stored replays in `frc_scorer.db` (zero leakage: excludes all 4 hand-GT matches,
`2026cur_qm11`, all 26 `bumper_crop_bench` matches, `TEST_EVENTS`, and sim
matches).

Specifically targets the failure modes exposed by the 4-match GT A/B test:
  1. Real wide-context tiles (surrounding field + neighboring robots + ticks),
     closing the domain gap vs tight gray-padded YOLO crops.
  2. Missing-row hard negatives (4- or 5-row cards where the queried robot is
     the omitted 6th team -> target "none").
  3. Cross-alliance hard negatives:
     - Red robot queried against an all-Blue card (and vice versa) -> "none".
     - Crowded/neighbor hard negatives: a held-out robot within 2.2 m of an
       opposite-alliance robot that IS on the card -> "none" (forces strict
       center-tick grounding + bumper-color matching).
  4. Crowded-neighbor positives: center robot IS on the card while an
     opposite-alliance robot is visible nearby in the same wide tile.
  5. Empty/equipment spot negatives -> "none".

Processes one replay at a time and releases video/tile buffers immediately to
keep host RAM usage minimal.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import relabel_replay as rr  # noqa: E402
from scripts.frc_judge.build_dataset import load_bench_matches  # noqa: E402
from scripts.teacher.events import GT_EXCLUDE, TEST_EVENTS  # noqa: E402
from web import jev_reader as jr  # noqa: E402
from web.field import window_crops as wc  # noqa: E402
from web.field import window_labels as wl  # noqa: E402

HAND_GT_EXCLUDE = frozenset({
    "2026cur_qm8",
    "2026casnd_qm14",
    "2026hop_qm45",
    "2025hop_qm2",
    "2026cur_qm11",
})

EQUIP = REPO / "data/teacher/equipment_negs"


def is_clean_source_match(mk: str, bench_mks: set[str]) -> bool:
    if not mk or "manta" in mk:
        return False
    if mk in HAND_GT_EXCLUDE or mk in GT_EXCLUDE or mk in bench_mks:
        return False
    ev = mk.split("_", 1)[0]
    if ev in TEST_EVENTS:
        return False
    return True


def select_clean_replays(bench_mks: set[str], max_per_event: dict[str, int],
                         rng: random.Random) -> list[tuple[str, str]]:
    """Return [(match_key, replay_id)] balanced across available events."""
    con = sqlite3.connect(f"file:{REPO / 'frc_scorer.db'}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT id, match_key, meta_path, source_video_path "
            "FROM replays ORDER BY created_at DESC"
        ).fetchall()
    finally:
        con.close()

    by_ev: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen = set()
    for r in rows:
        mk = r["match_key"]
        if not is_clean_source_match(mk, bench_mks) or mk in seen:
            continue
        mp = Path(r["meta_path"]) if r["meta_path"] and Path(r["meta_path"]).exists() else (
            REPO / "web/replays" / r["id"] / "meta.json"
        )
        vp = Path(r["source_video_path"]) if r["source_video_path"] and Path(r["source_video_path"]).exists() else None
        if not (mp.exists() and vp):
            continue
        try:
            m = json.loads(mp.read_text())
        except Exception:
            continue
        s = m.get("summary") or {}
        wl_st = s.get("window_labels") or {}
        dc = s.get("window_labels_digit_calls") or {}
        if len(m.get("frames", [])) < 1200 or (wl_st.get("digit_named") or 0) < 120:
            continue
        if not dc.get("calls"):
            continue
        seen.add(mk)
        ev = mk.split("_", 1)[0]
        by_ev[ev].append((mk, r["id"]))

    picked = []
    for ev, cap in max_per_event.items():
        pool = list(by_ev.get(ev, []))
        rng.shuffle(pool)
        picked.extend(pool[:cap])
    return picked


def _has_opp_neighbor(frames: list, w, red_set: set[str], blue_set: set[str],
                      team: str, radius_m: float = 2.4) -> bool:
    """True if at any sample frame of window `w`, another robot from the
    opposite alliance is within `radius_m` meters."""
    my_al = "red" if team in red_set else "blue"
    opp_al = "blue" if my_al == "red" else "red"
    for fi in w.samples:
        robots = frames[fi].get("robots") or []
        me = next((r for r in robots if r.get("slot") == w.slot), None)
        if not me or not me.get("field_pos"):
            continue
        mx, my = me["field_pos"][0], me["field_pos"][1]
        for other in robots:
            if other.get("slot") == w.slot or not other.get("field_pos"):
                continue
            oal = other.get("alliance") or ("red" if str(other.get("slot", "")).startswith("R") else "blue")
            if oal != opp_al:
                continue
            ox, oy = other["field_pos"][0], other["field_pos"][1]
            if math.hypot(mx - ox, my - oy) <= radius_m:
                return True
    return False


def _load_equip_tiles(rng: random.Random, max_n: int = 200) -> list[np.ndarray]:
    if not (EQUIP / "manifest.jsonl").exists():
        return []
    paths = []
    for l in (EQUIP / "manifest.jsonl").open():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("split", "train") == "train":
            p = EQUIP / r["path"]
            if p.exists():
                paths.append(p)
    rng.shuffle(paths)
    out = []
    for p in paths[:max_n]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        s = max(h, w)
        sq = np.full((s, s, 3), (30, 30, 30), dtype=np.uint8)
        y0, x0 = (s - h) // 2, (s - w) // 2
        sq[y0:y0 + h, x0:x0 + w] = im
        tile = cv2.resize(sq, (wc.TILE_PX, wc.TILE_PX), interpolation=cv2.INTER_CUBIC)
        wc._ticks(tile, wc.TILE_PX // 2, wc.TILE_PX // 2)
        out.append(tile)
    return out


def extract_match_examples(
    mk: str,
    rid: str,
    n_target: int,
    img_out_dir: Path,
    card_counter: list[int],
    rng: random.Random,
    equip_tiles: list[np.ndarray],
    split_tag: str,
) -> list[dict]:
    try:
        row, meta, video, cal = rr.load_inputs(rid)
        fps = rr._probe_fps(video)
        if not fps:
            return []
        red, blue = rr.job_roster(mk)
        if not red or not blue:
            return []
        view = rr.load_layout(event_key=mk.split("_")[0])["main"].crop
    except Exception as e:
        print(f"  [skip {mk}] load error: {e}", flush=True)
        return []

    frames = meta["frames"]
    roster = [str(t) for t in red + blue]
    red_set, blue_set = set(str(t) for t in red), set(str(t) for t in blue)
    dc_raw = (meta.get("summary") or {}).get("window_labels_digit_calls")
    if not dc_raw or not dc_raw.get("calls"):
        return []
    dc = wl.load_digit_calls(dc_raw)

    windows = wl.build_windows(frames, fps)
    by_wid = {w.wid: w for w in windows}
    start_s = {w.wid: frames[w.idx[0]]["frame_num"] / float(fps) for w in windows}

    # High-confidence verified windows from s1_digits (digit_decision)
    verified: dict[str, list[tuple[int, float, float, bool]]] = defaultdict(list)
    for wid, calls in dc["calls"].items():
        if wid not in by_wid:
            continue
        dec = wl.digit_decision(calls, roster)
        if dec is None:
            continue
        team, prob = dec
        if prob < 0.85:
            continue
        w = by_wid[wid]
        crowded = _has_opp_neighbor(frames, w, red_set, blue_set, team, radius_m=2.4)
        verified[team].append((wid, start_s[wid], prob, crowded))

    # Keep teams with >= 4 verified windows spanning >= 15s
    usable_teams = []
    for t, items in verified.items():
        ts = [x[1] for x in items]
        if len(items) >= 4 and (max(ts) - min(ts)) >= 15.0:
            usable_teams.append(t)
    if len(usable_teams) < 4:
        return []

    # Collect frame_nums needed for ALL verified windows of usable teams
    gco = rr.provenance(meta.get("summary"))["centre_offset_applied_m"]  # in-tracker + output push
    view_wh = (view[2], view[3])
    want: dict[int, list] = defaultdict(list)
    wanted_wids = {wid for t in usable_teams for wid, _, _, _ in verified[t]}
    for wid in wanted_wids:
        w = by_wid[wid]
        for k, fi in enumerate(w.samples, 1):
            r = next((rb for rb in frames[fi]["robots"] if rb.get("slot") == w.slot), None)
            if r is None or not r.get("field_pos"):
                continue
            c = cal(int(frames[fi]["frame_num"])) if callable(cal) else cal
            if c is None:
                continue
            tg = wc.target(c, r["field_pos"], gco)
            if tg is None or not wc.in_view(tg[0], tg[1], view_wh):
                continue
            want[int(frames[fi]["frame_num"])].append((wid, k) + tg)

    if not want:
        return []

    # One fast sequential video pass -> cut exact wide_tile(deinterlace=True)
    tiles: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    empty_bg_tiles: list[np.ndarray] = []
    src = wc.iter_view_frames(str(video), list(want), view)
    try:
        for fnum, img in src:
            for wid, k, u, v, side in want.get(fnum, ()):
                tile, _, _ = wc.wide_tile(img, u, v, side, deinterlace=True)
                tiles[wid][k] = tile
            # Occasionally grab an empty-field patch far from all robots as a real bg negative
            if len(empty_bg_tiles) < 24 and rng.random() < 0.08:
                h, w_img = img.shape[:2]
                if h >= 300 and w_img >= 400:
                    eu = rng.uniform(w_img * 0.15, w_img * 0.85)
                    ev_y = rng.uniform(h * 0.25, h * 0.85)
                    # Check it's >= 180px from every tracked robot on this frame
                    pts = [(u, v) for _, _, u, v, _ in want.get(fnum, ())]
                    if pts and min(math.hypot(eu - px, ev_y - py) for px, py in pts) >= 180.0:
                        bt, _, _ = wc.wide_tile(img, eu, ev_y, 200, deinterlace=True)
                        empty_bg_tiles.append(bt)
    finally:
        if hasattr(src, "close"):
            src.close()

    # Filter verified windows to those that actually produced tiles
    team_wins: dict[str, list[tuple[int, float, float, bool]]] = {}
    for t in usable_teams:
        kept = [x for x in verified[t] if len(tiles.get(x[0], {})) >= 1]
        if len(kept) >= 4:
            team_wins[t] = kept
    teams_all = sorted(team_wins.keys())
    if len(teams_all) < 4:
        return []
    red_u = [t for t in teams_all if t in red_set]
    blue_u = [t for t in teams_all if t in blue_set]

    examples: list[dict] = []
    # Mix of example types:
    #   55% pos (mixed-alliance 5-6 row & single-alliance 2-3 row; prioritize crowded windows)
    #   22% missing_row (4-5 row mixed card missing 1-2 teams, query omitted team -> "none")
    #   15% cross_alliance (all-red card + blue query, OR all-blue card + red query,
    #                       OR missing-row card with crowded opposite-alliance neighbor -> "none")
    #    8% non_robot (empty field or equipment tile -> "none")
    for _ in range(n_target * 2):
        if len(examples) >= n_target:
            break
        u_draw = rng.random()
        if u_draw < 0.55:
            kind = "pos"
        elif u_draw < 0.77:
            kind = "missing_row"
        elif u_draw < 0.92:
            kind = "cross_alliance"
        else:
            kind = "non_robot"

        row_teams: list[str]
        q_team: Optional[str] = None
        prefer_crowded = False

        if kind == "pos":
            if rng.random() < 0.35 and (len(red_u) >= 2 or len(blue_u) >= 2):
                cand_lists = [c for c in (red_u, blue_u) if len(c) >= 2]
                row_teams = list(rng.choice(cand_lists))
            else:
                # 5 or 6 row full-match mixed card (matching real default!)
                row_teams = list(teams_all)
                if len(row_teams) >= 6 and rng.random() < 0.30:
                    rng.shuffle(row_teams)
                    row_teams = row_teams[:5]
            q_team = rng.choice(row_teams)
            prefer_crowded = rng.random() < 0.65

        elif kind == "missing_row":
            if len(teams_all) < 4:
                continue
            row_teams = list(teams_all)
            rng.shuffle(row_teams)
            q_team = row_teams.pop()  # omit 1 team -> 5-row (or 4-row) card like 2026cur_qm8!
            if len(row_teams) >= 5 and rng.random() < 0.25:
                row_teams.pop()
            prefer_crowded = rng.random() < 0.70

        elif kind == "cross_alliance":
            if len(red_u) < 2 or len(blue_u) < 2:
                continue
            if rng.random() < 0.55:
                # Pure cross-alliance: all-Red card + Blue query (or all-Blue + Red)
                if rng.random() < 0.5:
                    row_teams = list(red_u)
                    q_team = rng.choice(blue_u)
                else:
                    row_teams = list(blue_u)
                    q_team = rng.choice(red_u)
                prefer_crowded = rng.random() < 0.5
            else:
                # Crowded mixed-card trap: hold out a team that HAS a crowded opp-alliance window!
                crowded_teams = [t for t in teams_all if any(x[3] for x in team_wins[t])]
                if not crowded_teams:
                    continue
                q_team = rng.choice(crowded_teams)
                row_teams = [t for t in teams_all if t != q_team]
                prefer_crowded = True

        else:  # non_robot
            row_teams = list(teams_all)
            if len(row_teams) >= 6 and rng.random() < 0.3:
                rng.shuffle(row_teams)
                row_teams = row_teams[:5]
            q_team = None

        rng.shuffle(row_teams)
        letters = [chr(ord("A") + i) for i in range(len(row_teams))]
        row_colors = ["red" if t in red_set else "blue" for t in row_teams]
        use_colour_bar = rng.random() < 0.25  # live default event_lineup=False has NO colour bar!

        # Pick query window & ensure anchor windows for q_team are >= 10s away
        if q_team is not None:
            pool_w = team_wins[q_team]
            crowded_w = [x for x in pool_w if x[3]]
            if prefer_crowded and crowded_w:
                q_wid, q_t, _, q_is_cr = rng.choice(crowded_w)
            else:
                q_wid, q_t, _, q_is_cr = rng.choice(pool_w)
            q_tiles_dict = tiles[q_wid]
            q_tiles = [q_tiles_dict[j] for j in sorted(q_tiles_dict)]
            target = letters[row_teams.index(q_team)] if kind == "pos" else "none"
        else:
            q_wid, q_t, q_is_cr = -1, -999.0, False
            bg_pool = empty_bg_tiles if (empty_bg_tiles and rng.random() < 0.65) else equip_tiles
            if not bg_pool:
                continue
            n_q = rng.choice([2, 3, 4])
            q_tiles = [rng.choice(bg_pool) for _ in range(n_q)]
            target = "none"

        # Build anchor rows (exact `ANCHORS_PER_TEAM=6` tiles per row, temporally separated from query!)
        per_row = wl.ANCHORS_PER_TEAM
        rows_imgs = []
        ok_card = True
        for ltr, t in zip(letters, row_teams):
            cands = [
                (wid, ts, pr) for wid, ts, pr, _ in team_wins[t]
                if not (t == q_team and abs(ts - q_t) < 10.0)
            ]
            if len(cands) < 2:
                ok_card = False
                break
            cands.sort(key=lambda x: x[1])
            if len(cands) > per_row:
                # Even spread + slight jitter
                picks = rng.sample(cands, per_row)
                picks.sort(key=lambda x: x[1])
            else:
                picks = cands
            row_t_imgs = []
            for wid, _, _ in picks:
                td = tiles[wid]
                row_t_imgs.append(td[rng.choice(list(td.keys()))])
            rows_imgs.append((ltr, row_t_imgs))
        if not ok_card:
            continue

        card_bgr = wc.lineup_card(rows_imgs, per_row=per_row,
                                  colors=row_colors if use_colour_bar else None)
        grid_bgr = wc.grid_image(q_tiles)

        # Match jev_image() scaling (max side 1568)
        ch, cw = card_bgr.shape[:2]
        if max(ch, cw) > jr.JEV_MAX_SIDE:
            sc = jr.JEV_MAX_SIDE / max(ch, cw)
            card_bgr = cv2.resize(card_bgr, (int(round(cw * sc)), int(round(ch * sc))),
                                  interpolation=cv2.INTER_AREA)

        idx = card_counter[0]
        card_counter[0] += 1
        card_p = img_out_dir / f"wcard_{idx:05d}.jpg"
        grid_p = img_out_dir / f"wgrid_{idx:05d}.jpg"
        cv2.imwrite(str(card_p), card_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(grid_p), grid_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Exact production prompt from web/jev_reader.py:build_jev_lineup_payload
        criteria = {l: f"The robot in lineup row {l}" for l in letters}
        criteria["none"] = "No robot at the marked spot, or a robot that is not in the lineup"
        criteria["unsure"] = "A lineup robot may be there but it is not clear which one"
        context = (
            f"`lineup` shows {len(letters)} FRC robots, one per row, labelled A to {letters[-1]} at "
            "the left; each row shows the SAME robot at six different moments (its bumper colour and "
            "team number are often visible). `crops` is a 2x2 grid of up to four query crops of one "
            "tracked spot, about a second apart. " + jr.WINDOW_MARK
            + (jr.LINEUP_COLOUR_NOTE if use_colour_bar else "") + jr.BALL_NOTE_2026
        )
        state = {"lineup": "lineup_image", "crops": "crops_image", "context": context}
        question = {"type": "choice", "instructions": jr.LINEUP_QUESTION, "criteria": criteria}

        # Weight hard negatives slightly higher so cross-alliance / missing-row calibration is rock solid
        w_ex = 1.6 if kind in ("cross_alliance", "missing_row") else 1.4
        examples.append({
            "task": "lineup",
            "images": {
                "lineup_image": str(card_p.relative_to(REPO)),
                "crops_image": str(grid_p.relative_to(REPO)),
            },
            "state": state,
            "question": question,
            "target": target,
            "soft_probs": None,
            "weight": w_ex,
            "meta": {
                "source": f"wide_lineup_{split_tag}",
                "mk": mk,
                "kind": kind,
                "n_rows": len(letters),
                "neg": target == "none",
                "crowded": q_is_cr,
            },
        })

    del frames, tiles, meta
    gc.collect()
    return examples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="output directory (e.g. data/frc_judge_v3/wide_lineup)")
    ap.add_argument("--n-train", type=int, default=3200)
    ap.add_argument("--n-val", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out = args.out.resolve()
    (args.out / "train").mkdir(parents=True, exist_ok=True)
    (args.out / "val").mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    bench_mks = load_bench_matches()
    equip_tiles = _load_equip_tiles(rng)

    # Pick diverse clean matches: 4 from 2026cur, 14 from 2026cabl, 14 from 2026cascmp (32 matches total!)
    picked = select_clean_replays(bench_mks, {"2026cur": 4, "2026cabl": 14, "2026cascmp": 14}, rng)
    rng.shuffle(picked)
    val_matches = picked[:4]
    train_matches = picked[4:]
    print(f"Selected {len(train_matches)} train + {len(val_matches)} val clean replays "
          f"(equip_tiles={len(equip_tiles)})", flush=True)

    tr_counter, va_counter = [0], [0]
    tr_ex, va_ex = [], []
    per_tr = max(1, (args.n_train + len(train_matches) - 1) // len(train_matches))
    for i, (mk, rid) in enumerate(train_matches, 1):
        if len(tr_ex) >= args.n_train:
            break
        need = min(per_tr, args.n_train - len(tr_ex))
        got = extract_match_examples(mk, rid, need, args.out / "train", tr_counter, rng, equip_tiles, "train")
        tr_ex.extend(got)
        print(f"  [train {i}/{len(train_matches)}] {mk}: +{len(got)} (total={len(tr_ex)})", flush=True)

    per_va = max(1, (args.n_val + len(val_matches) - 1) // len(val_matches))
    for i, (mk, rid) in enumerate(val_matches, 1):
        if len(va_ex) >= args.n_val:
            break
        need = min(per_va, args.n_val - len(va_ex))
        got = extract_match_examples(mk, rid, need, args.out / "val", va_counter, rng, equip_tiles, "val")
        va_ex.extend(got)
        print(f"  [val   {i}/{len(val_matches)}] {mk}: +{len(got)} (total={len(va_ex)})", flush=True)

    for split_lbl, rows in (("train", tr_ex), ("val", va_ex)):
        p = args.out / f"{split_lbl}.jsonl"
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by_kind = Counter(r["meta"]["kind"] for r in rows)
        print(f"Wrote {p}: {len(rows)} rows | kinds={dict(by_kind)}", flush=True)


if __name__ == "__main__":
    main()
