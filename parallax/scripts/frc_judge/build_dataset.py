#!/usr/bin/env python3
"""Build the zero-leakage multi-task FRC Judge dataset for Gemma 4 fine-tuning.

Tasks included (all using the exact SystemOne choice schemas from web/jev_reader.py
and scripts/audit_replay.py):
  1. bumper   : Single-crop bumper team reading + escapes (not_robot/unreadable/printed/other)
                - harvest_v2 Jev calls (with FULL soft probability distributions for KL loss!)
                - Claude-judged gold/b1 + gold/b3 train items (upweighted, hard consensus labels)
                - equipment_negs train split (-> not_robot)
                - missing-true augmentation (drop true team from offered options -> target "other")
                - mixed 6-team full-roster & 3-team alliance-only prompts, shuffled options
  2. lineup   : 2-image lineup-card matching (lineup card + 2x2 query grid -> row letter or none)
                - built from harvest_v2 verified whole-robot tracklets (labels_robot.jsonl)
                - query crops ALWAYS come from a different tracklet (or >=10s away) than anchor tiles
                - ~20% negatives (unlisted robot or equipment/background crop -> "none")
  3. audit    : Multi-view tick-marked replay audit crops (1-3 camera views -> team or escape)
                - from data/eval/audit/*/answers_jev_multi.jsonl (full soft Jev probs)
  4. classify : Object adjudication (robot / equipment / person / unclear)
                - from gold/b1 + gold/b3 + equipment_negs (train split)

Zero-leakage split guarantees:
  - TEST_EVENTS ("2026alhu", "2025casd") and gold/b2 NEVER appear in train or val.
  - GT_EXCLUDE ("2026cur_qm8", "2026cur_qm11") NEVER appear in train or val.
  - ALL 26 matches in data/eval/bumper_crop_bench/manifest.jsonl NEVER appear in train or val.

Outputs (under data/frc_judge/):
  - train.jsonl       : multi-task training examples
  - val.jsonl         : multi-task validation examples (val split matches)
  - test_gold.jsonl   : held-out unseen-event Claude gold/b2 evaluation set
  - test_lineup.jsonl : held-out unseen-event (2026alhu + 2025casd) lineup matching set
  - lineup_imgs/      : synthesized lineup cards and query grids
  - summary.json      : exact counts & leakage verification report
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.teacher.events import GT_EXCLUDE, TEST_EVENTS, split_of  # noqa: E402
from scripts.teacher.gold import _answers, gold_team  # noqa: E402
from web import clef_reader, jev_reader as jr  # noqa: E402
from web.field import window_crops as wc  # noqa: E402

DATA_TEACHER = REPO / "data/teacher"
HARVEST = DATA_TEACHER / "harvest_v2"
GOLD = DATA_TEACHER / "gold"
EQUIP = DATA_TEACHER / "equipment_negs"
AUDIT = REPO / "data/eval/audit"
BENCH_MANIFEST = REPO / "data/eval/bumper_crop_bench/manifest.jsonl"
OUT_DIR = REPO / "data/frc_judge"


def load_bench_matches() -> set[str]:
    if not BENCH_MANIFEST.exists():
        return set()
    return {json.loads(l)["match_key"] for l in BENCH_MANIFEST.open() if l.strip()}


HAND_GT_EXCLUDE = frozenset({
    "2026cur_qm8",
    "2026casnd_qm14",
    "2026hop_qm45",
    "2025hop_qm2",
    "2026cur_qm11",
})


def is_excluded(match_key: str, bench_mks: set[str]) -> bool:
    if not match_key:
        return True
    if match_key in GT_EXCLUDE or match_key in HAND_GT_EXCLUDE or match_key in bench_mks:
        return True
    ev = match_key.split("_", 1)[0]
    if ev in TEST_EVENTS:
        return True
    return False


def make_bumper_example(
    img_path: str,
    roster: dict,
    expected_alliance: str,
    target_id: str,
    soft_probs: Optional[dict[str, float]],
    rng: random.Random,
    *,
    alliance_only: bool = False,
    missing_true: bool = False,
    weight: float = 1.0,
    meta: Optional[dict] = None,
) -> Optional[dict]:
    """Build one SystemOne bumper-read example (exact web/jev_reader.py schema)."""
    red = [str(t) for t in (roster.get("red") or [])]
    blue = [str(t) for t in (roster.get("blue") or [])]
    if not red and not blue:
        return None

    exp = expected_alliance if expected_alliance in ("red", "blue") else "unknown"
    if missing_true and target_id in (red + blue):
        red = [t for t in red if t != target_id]
        blue = [t for t in blue if t != target_id]
        target_id = "other"
        soft_probs = None  # hard target = "other"

    if alliance_only and exp in ("red", "blue"):
        red_o = red if exp == "red" else []
        blue_o = blue if exp == "blue" else []
        if not red_o and not blue_o:
            red_o, blue_o = red, blue
    else:
        red_o, blue_o = red, blue

    opts = [
        o for o in clef_reader.roster_options(red_o, blue_o) if o["kind"] == "team"
    ] + [
        {"id": e, "kind": "escape", "text": jr.JEV_ESCAPE_TEXT[e]} for e in jr.JEV_ESCAPES
    ]
    opt_ids = {o["id"] for o in opts}
    if target_id not in opt_ids:
        # e.g. alliance_only offered blue teams but true team is red -> skip or map to other
        if target_id in (red + blue):
            target_id = "other"
            soft_probs = None
        else:
            return None

    rng.shuffle(opts)
    state = jr.jev_state(opts, exp if alliance_only else "unknown")
    question = jr.jev_questions(opts)["team"]

    # Map soft probs onto offered options cleanly
    clean_probs = None
    if soft_probs:
        mapped = {o["id"]: max(0.0, float(soft_probs.get(o["id"], 0.0))) for o in opts}
        tot = sum(mapped.values())
        if tot > 0.25:
            clean_probs = {k: round(v / tot, 6) for k, v in mapped.items()}
            # Ensure target_id matches argmax when using soft probs
            target_id = max(clean_probs, key=clean_probs.get)

    return {
        "task": "bumper",
        "images": {"crop_image": img_path},
        "state": state,
        "question": question,
        "target": target_id,
        "soft_probs": clean_probs,
        "weight": weight,
        "meta": meta or {},
    }


def collect_bumper_harvest(bench_mks: set[str], rng: random.Random,
                           max_train_team: int = 4200,
                           max_train_unreadable: int = 2400,
                           max_train_notrobot: int = 1600,
                           max_val_per_cat: int = 250,
                           missing_true_rate: float = 0.22) -> tuple[list[dict], list[dict]]:
    pools_tr: dict[str, list[dict]] = defaultdict(list)
    pools_va: dict[str, list[dict]] = defaultdict(list)

    for lf in sorted(HARVEST.glob("*/*/labels_jev.jsonl")):
        mk = lf.parent.name
        if is_excluded(mk, bench_mks):
            continue
        sp = split_of(mk)
        if sp not in ("train", "val"):
            continue
        man_p = lf.parent / "manifest.jsonl"
        if not man_p.exists():
            continue
        man = {}
        for l in man_p.open():
            if l.strip():
                r = json.loads(l)
                man[r["path"]] = r
        for l in lf.open():
            if not l.strip():
                continue
            t = json.loads(l)
            if t.get("detector") != "bumper":
                continue
            for c in t.get("calls", []):
                rel = c.get("path")
                m = man.get(rel)
                if m is None:
                    continue
                full = HARVEST / rel
                if not full.exists():
                    continue
                top = c.get("top")
                p = float(c.get("top_p") or 0.0)
                if not top or p < 0.45:
                    continue
                roster = m["roster"]
                teams = set(roster.get("red", [])) | set(roster.get("blue", []))
                if top in teams:
                    cat = "team"
                elif top in ("unreadable", "not_robot", "printed", "other"):
                    cat = top
                else:
                    continue
                rec = {
                    "img": str(full.relative_to(REPO)),
                    "roster": roster,
                    "colour": m.get("alliance_colour") or c.get("expected_alliance") or "unknown",
                    "top": top,
                    "p": p,
                    "probs": c.get("probs"),
                    "mk": mk,
                    "ev": m.get("event", mk.split("_")[0]),
                    "px_w": int(m.get("px_w") or 0),
                }
                (pools_tr if sp == "train" else pools_va)[cat].append(rec)

    def _stratified_sample(rows: list[dict], n: int) -> list[dict]:
        if len(rows) <= n:
            out = list(rows)
            rng.shuffle(out)
            return out
        # Stratify by event so smaller events aren't drowned out by huge ones
        by_ev = defaultdict(list)
        for r in rows:
            by_ev[r["ev"]].append(r)
        for v in by_ev.values():
            rng.shuffle(v)
        evs = sorted(by_ev.keys())
        out = []
        i = 0
        while len(out) < n and any(by_ev[e] for e in evs):
            e = evs[i % len(evs)]
            if by_ev[e]:
                out.append(by_ev[e].pop())
            i += 1
        return out

    train_ex, val_ex = [], []
    # Train sampling
    picked_team = _stratified_sample(pools_tr["team"], max_train_team)
    picked_unr = _stratified_sample(pools_tr["unreadable"], max_train_unreadable)
    picked_nr = _stratified_sample(pools_tr["not_robot"], max_train_notrobot)
    picked_other = list(pools_tr["other"]) + list(pools_tr["printed"])

    for r in picked_team:
        alliance_only = rng.random() < 0.40
        missing_true = (r["p"] >= 0.85) and (rng.random() < missing_true_rate)
        ex = make_bumper_example(
            r["img"], r["roster"], r["colour"], r["top"], r["probs"], rng,
            alliance_only=alliance_only, missing_true=missing_true, weight=1.0,
            meta={"source": "harvest_jev", "mk": r["mk"], "cat": "other_synth" if missing_true else "team"},
        )
        if ex:
            train_ex.append(ex)

    for cat, rows in (("unreadable", picked_unr), ("not_robot", picked_nr), ("other_printed", picked_other)):
        for r in rows:
            alliance_only = rng.random() < 0.40
            ex = make_bumper_example(
                r["img"], r["roster"], r["colour"], r["top"], r["probs"], rng,
                alliance_only=alliance_only, weight=1.0,
                meta={"source": "harvest_jev", "mk": r["mk"], "cat": cat},
            )
            if ex:
                train_ex.append(ex)

    # Val sampling (clean, balanced, incl. missing-true slice)
    for cat in ("team", "unreadable", "not_robot", "other", "printed"):
        for r in _stratified_sample(pools_va[cat], max_val_per_cat):
            mt = (cat == "team") and (r["p"] >= 0.85) and (rng.random() < 0.20)
            ex = make_bumper_example(
                r["img"], r["roster"], r["colour"], r["top"], r["probs"], rng,
                alliance_only=(rng.random() < 0.40), missing_true=mt, weight=1.0,
                meta={"source": "harvest_jev_val", "mk": r["mk"], "cat": "other_synth" if mt else cat},
            )
            if ex:
                val_ex.append(ex)

    return train_ex, val_ex


def _gold_bumper_target(ans: dict, roster: dict) -> Optional[str]:
    kind = ans.get("kind")
    if kind not in ("bumper", "robot"):
        return "not_robot"
    t = gold_team(ans)
    teams = set(roster.get("red", [])) | set(roster.get("blue", []))
    if t is not None:
        return t if t in teams else "other"
    if ans.get("legible") == "none":
        return "unreadable"
    return None


def _gold_classify_target(ans: dict) -> Optional[str]:
    kind = ans.get("kind")
    if kind in ("bumper", "robot"):
        return "robot"
    if kind == "person":
        return "person"
    if kind in ("field", "equipment", "game_piece", "graphic", "other"):
        return "equipment"
    return None


def collect_gold_and_equipment(bench_mks: set[str], rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    """Collect Claude-judged gold/b1, b3 (train/val), gold/b2 (TEST), and equipment_negs."""
    train_ex, val_ex, test_gold_ex = [], [], []
    # Collect rosters from harvest_v2 for synthetic equipment negs
    sample_rosters = []
    for p in sorted(HARVEST.glob("*/*/manifest.jsonl"))[:60]:
        first = p.open().readline().strip()
        if first:
            sample_rosters.append(json.loads(first)["roster"])

    for batch in ("b1", "b2", "b3"):
        gdir = GOLD / batch
        if not gdir.exists():
            continue
        ans_map = _answers(gdir)
        items_map = {json.loads(l)["id"]: json.loads(l) for l in (gdir / "items.jsonl").open() if l.strip()}
        for l in (gdir / "key.jsonl").open():
            if not l.strip():
                continue
            k = json.loads(l)
            mk = k["match_key"]
            is_test_batch = (batch == "b2")
            if not is_test_batch and is_excluded(mk, bench_mks):
                continue
            js = list(ans_map.get(k["id"], {}).values())
            if not js:
                continue
            it = items_map.get(k["id"])
            if not it:
                continue
            # Use the original crop from harvest_v2 (matches runtime crop quality)
            orig_p = HARVEST / k["path"]
            img_p = orig_p if orig_p.exists() else (gdir / it["image"])
            if not img_p.exists():
                continue
            rel_img = str(img_p.relative_to(REPO))
            roster = it["roster"]

            targets = [_gold_bumper_target(a, roster) for a in js]
            targets = [t for t in targets if t is not None]
            if targets and len(set(targets)) == 1:
                tgt = targets[0]
                sp = "test" if is_test_batch else split_of(mk)
                if sp == "test":
                    ex = make_bumper_example(
                        rel_img, roster, k.get("colour") or "unknown", tgt, None, rng,
                        alliance_only=False, weight=1.0,
                        meta={"source": f"gold_{batch}", "mk": mk, "id": k["id"], "detector": k.get("detector")},
                    )
                    if ex:
                        test_gold_ex.append(ex)
                elif sp == "val":
                    ex = make_bumper_example(
                        rel_img, roster, k.get("colour") or "unknown", tgt, None, rng,
                        alliance_only=False, weight=1.0,
                        meta={"source": f"gold_{batch}", "mk": mk, "id": k["id"]},
                    )
                    if ex:
                        val_ex.append(ex)
                elif sp == "train":
                    # Upweight Claude gold 2x (one full-roster, one alliance-only)
                    for a_only in (False, True):
                        ex = make_bumper_example(
                            rel_img, roster, k.get("colour") or "unknown", tgt, None, rng,
                            alliance_only=a_only, weight=1.5,
                            meta={"source": f"gold_{batch}", "mk": mk, "id": k["id"]},
                        )
                        if ex:
                            train_ex.append(ex)

            # Task 4: object classification (robot / equipment / person / unclear)
            ctgts = [_gold_classify_target(a) for a in js]
            ctgts = [c for c in ctgts if c is not None]
            if not is_test_batch and ctgts and len(set(ctgts)) == 1:
                sp = split_of(mk)
                if sp in ("train", "val"):
                    crit = dict(clef_reader._CLASSIFY_CRITERIA)
                    keys = list(crit.keys())
                    rng.shuffle(keys)
                    ex_c = {
                        "task": "classify",
                        "images": {"crop_image": rel_img},
                        "state": {"crop": "crop_image", "context": jr._CLASSIFY_CONTEXT},
                        "question": {
                            "type": "choice",
                            "instructions": "What is the object in `crop`?",
                            "criteria": {ck: crit[ck] for ck in keys},
                        },
                        "target": ctgts[0],
                        "soft_probs": None,
                        "weight": 1.0,
                        "meta": {"source": f"gold_{batch}_classify", "mk": mk},
                    }
                    (train_ex if sp == "train" else val_ex).append(ex_c)

    # Equipment hard negatives (train split only -> not_robot for bumper + equipment for classify)
    eq_man = EQUIP / "manifest.jsonl"
    if eq_man.exists() and sample_rosters:
        for l in eq_man.open():
            if not l.strip():
                continue
            r = json.loads(l)
            mk = r.get("source") or ""
            if r.get("split") != "train" or is_excluded(mk, bench_mks):
                continue
            img_p = EQUIP / r["path"]
            if not img_p.exists():
                continue
            rel_img = str(img_p.relative_to(REPO))
            roster = rng.choice(sample_rosters)
            ex_b = make_bumper_example(
                rel_img, roster, rng.choice(["red", "blue", "unknown"]), "not_robot", None, rng,
                alliance_only=(rng.random() < 0.35), weight=1.2,
                meta={"source": "equipment_negs", "mk": mk, "label": r.get("label")},
            )
            if ex_b:
                train_ex.append(ex_b)
            crit = dict(clef_reader._CLASSIFY_CRITERIA)
            keys = list(crit.keys())
            rng.shuffle(keys)
            train_ex.append({
                "task": "classify",
                "images": {"crop_image": rel_img},
                "state": {"crop": "crop_image", "context": jr._CLASSIFY_CONTEXT},
                "question": {
                    "type": "choice",
                    "instructions": "What is the object in `crop`?",
                    "criteria": {ck: crit[ck] for ck in keys},
                },
                "target": "equipment",
                "soft_probs": None,
                "weight": 1.0,
                "meta": {"source": "equipment_negs_classify", "mk": mk},
            })

    return train_ex, val_ex, test_gold_ex


def _load_tile_240(img_path: Path, draw_ticks: bool = True) -> Optional[np.ndarray]:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    # Center-pad to square so aspect ratio stays faithful, then resize to 240x240
    s = max(h, w)
    sq = np.full((s, s, 3), (30, 30, 30), dtype=np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = img
    tile = cv2.resize(sq, (wc.TILE_PX, wc.TILE_PX), interpolation=cv2.INTER_CUBIC)
    if draw_ticks:
        wc._ticks(tile, wc.TILE_PX // 2, wc.TILE_PX // 2)
    return tile


def build_lineup_split(
    split_name: str,
    bench_mks: set[str],
    rng: random.Random,
    n_target: int,
    img_out_dir: Path,
    neg_rate: float = 0.18,
) -> list[dict]:
    """Synthesize authentic 2-image lineup-card matching examples from harvest_v2."""
    img_out_dir.mkdir(parents=True, exist_ok=True)
    # Collect verified robot crops per match -> team -> tracklet_id -> [paths]
    matches = []
    equip_neg_paths = []
    if (EQUIP / "manifest.jsonl").exists():
        for l in (EQUIP / "manifest.jsonl").open():
            if not l.strip():
                continue
            r = json.loads(l)
            sp_eq = r.get("split", "train")
            if (split_name == "test" and sp_eq == "test") or (split_name != "test" and sp_eq == "train"):
                p = EQUIP / r["path"]
                if p.exists():
                    equip_neg_paths.append(p)

    for lf in sorted(HARVEST.glob("*/*/labels_robot.jsonl")):
        mk = lf.parent.name
        sp = split_of(mk)
        if split_name == "test":
            if sp != "test":
                continue
        else:
            if sp != split_name or is_excluded(mk, bench_mks):
                continue
        man_p = lf.parent / "manifest.jsonl"
        if not man_p.exists():
            continue
        first_line = man_p.open().readline().strip()
        if not first_line:
            continue
        roster = json.loads(first_line)["roster"]
        red_set = set(str(t) for t in roster.get("red", []))
        blue_set = set(str(t) for t in roster.get("blue", []))

        by_team_tr = defaultdict(lambda: defaultdict(list))
        for l in lf.open():
            if not l.strip():
                continue
            r = json.loads(l)
            t = str(r.get("team") or "")
            if not t or r.get("conflict") or r.get("off_alliance"):
                continue
            if t not in red_set and t not in blue_set:
                continue
            p = HARVEST / r["path"]
            if not p.exists():
                continue
            by_team_tr[t][r["tracklet_id"]].append((float(r.get("t_sec") or 0.0), p))

        # Keep teams with >= 2 distinct tracklets (or >= 4 crops spanning >= 12s)
        usable = {}
        for t, trs in by_team_tr.items():
            if len(trs) >= 2:
                usable[t] = trs
        if len(usable) >= 3:
            matches.append((mk, roster, red_set, blue_set, usable))

    if not matches:
        return []

    examples = []
    # Distribute target examples across matches
    per_match = max(1, (n_target + len(matches) - 1) // len(matches))
    card_idx = 0
    for mk, roster, red_set, blue_set, usable in matches:
        teams_all = sorted(usable.keys())
        for m_i in range(per_match):
            if len(examples) >= n_target:
                break
            # Choose alliance-only (3 teams, 55%) or full match (up to 6 teams, 45%)
            red_u = [t for t in teams_all if t in red_set]
            blue_u = [t for t in teams_all if t in blue_set]
            if rng.random() < 0.55 and (len(red_u) >= 2 or len(blue_u) >= 2):
                cand_lists = [c for c in (red_u, blue_u) if len(c) >= 2]
                row_teams = list(rng.choice(cand_lists))
            else:
                row_teams = list(teams_all[:6])

            # Decide positive vs negative ("none")
            is_neg = rng.random() < neg_rate
            held_out_team = None
            neg_kind = None
            if is_neg:
                r_neg = rng.random()
                if r_neg < 0.35 and len(red_u) >= 2 and len(blue_u) >= 2:
                    # Cross-alliance hard negative: all-red card + blue query, or all-blue + red!
                    if rng.random() < 0.5:
                        row_teams = list(red_u)
                        held_out_team = rng.choice(blue_u)
                    else:
                        row_teams = list(blue_u)
                        held_out_team = rng.choice(red_u)
                    neg_kind = "cross_alliance"
                elif r_neg < 0.85 and len(row_teams) >= 3:
                    # Missing-row hard negative: hold out 1 robot (e.g. 5-row mixed card) & query it!
                    if len(teams_all) >= 5 and rng.random() < 0.7:
                        row_teams = list(teams_all[:6])
                    rng.shuffle(row_teams)
                    held_out_team = row_teams.pop()
                    neg_kind = "missing_row"
                elif equip_neg_paths:
                    neg_kind = "equip"
                else:
                    is_neg = False

            rng.shuffle(row_teams)
            letters = [chr(ord("A") + i) for i in range(len(row_teams))]
            row_colors = ["red" if t in red_set else "blue" for t in row_teams]
            use_colour_bar = rng.random() < 0.5

            # Pick query team & hold out its query tracklet so anchor rows NEVER share that tracklet!
            if not is_neg:
                q_idx = rng.randrange(len(row_teams))
                q_team = row_teams[q_idx]
                q_letter = letters[q_idx]
                tr_ids = list(usable[q_team].keys())
                q_tr = rng.choice(tr_ids)
                q_pool = [p for _, p in usable[q_team][q_tr]]
                anchor_exclude = {q_team: q_tr}
            else:
                q_letter = "none"
                anchor_exclude = {}
                if held_out_team is not None:
                    tr_ids = list(usable[held_out_team].keys())
                    q_tr = rng.choice(tr_ids)
                    q_pool = [p for _, p in usable[held_out_team][q_tr]]
                else:
                    q_pool = rng.sample(equip_neg_paths, min(4, len(equip_neg_paths)))

            # Render lineup card (up to 4 or 6 tiles per row)
            per_row = rng.choice([4, 6])
            rows_imgs = []
            ok_card = True
            for ltr, t in zip(letters, row_teams):
                excl = anchor_exclude.get(t)
                cand_paths = [
                    p for tr_id, items in usable[t].items()
                    if tr_id != excl
                    for _, p in items
                ]
                if not cand_paths:
                    ok_card = False
                    break
                picks = rng.sample(cand_paths, min(per_row, len(cand_paths)))
                tiles = []
                for p in picks:
                    im = _load_tile_240(p, draw_ticks=True)
                    if im is not None:
                        tiles.append(im)
                if not tiles:
                    ok_card = False
                    break
                rows_imgs.append((ltr, tiles))
            if not ok_card:
                continue

            # Render 2x2 query grid (1-4 tiles)
            n_q = rng.choice([1, 2, 3, 4]) if len(q_pool) >= 4 else len(q_pool)
            q_picks = rng.sample(q_pool, min(n_q, len(q_pool)))
            q_tiles = [im for p in q_picks if (im := _load_tile_240(p, draw_ticks=True)) is not None]
            if not q_tiles:
                continue

            card_bgr = wc.lineup_card(rows_imgs, per_row=per_row,
                                      colors=row_colors if use_colour_bar else None)
            grid_bgr = wc.grid_image(q_tiles)

            # Downscale lineup card slightly if very wide so it fits neatly in 1568px (like jev_image)
            ch, cw = card_bgr.shape[:2]
            if max(ch, cw) > 1536:
                sc = 1536.0 / max(ch, cw)
                card_bgr = cv2.resize(card_bgr, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)

            card_p = img_out_dir / f"card_{card_idx:05d}.jpg"
            grid_p = img_out_dir / f"grid_{card_idx:05d}.jpg"
            cv2.imwrite(str(card_p), card_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(grid_p), grid_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            card_idx += 1

            criteria = {l: f"The robot in lineup row {l}" for l in letters}
            criteria["none"] = "No robot at the marked spot, or a robot that is not in the lineup"
            criteria["unsure"] = "A lineup robot may be there but it is not clear which one"
            context = (
                f"`lineup` shows {len(letters)} FRC robots, one per row, labelled A to {letters[-1]} at "
                "the left; each row shows the SAME robot at several different moments (its bumper colour and "
                "team number are often visible). `crops` is a 2x2 grid of up to four query crops of one "
                "tracked spot, about a second apart. " + jr.WINDOW_MARK
                + (jr.LINEUP_COLOUR_NOTE if use_colour_bar else "") + jr.BALL_NOTE_2026
            )
            examples.append({
                "task": "lineup",
                "images": {
                    "lineup_image": str(card_p.relative_to(REPO)),
                    "crops_image": str(grid_p.relative_to(REPO)),
                },
                "state": {"lineup": "lineup_image", "crops": "crops_image", "context": context},
                "question": {
                    "type": "choice",
                    "instructions": jr.LINEUP_QUESTION,
                    "criteria": criteria,
                },
                "target": q_letter,
                "soft_probs": None,
                "weight": 1.25,
                "meta": {"source": f"lineup_{split_name}", "mk": mk, "n_rows": len(letters), "neg": is_neg},
            })

    return examples


def collect_audit_examples(bench_mks: set[str], rng: random.Random,
                           max_train: int = 1800, max_val: int = 220) -> tuple[list[dict], list[dict]]:
    """Collect multi-view replay audit items with full Jev soft probability targets."""
    names = {"main": "main_view", "corner_left": "left_corner_view",
             "corner_right": "right_corner_view"}
    pool_tr, pool_va = [], []

    if not AUDIT.exists():
        return [], []
    for d in sorted(AUDIT.iterdir()):
        if not d.is_dir():
            continue
        ans_p, items_p, audit_p = d / "answers_jev_multi.jsonl", d / "items.jsonl", d / "audit.json"
        if not (ans_p.exists() and items_p.exists() and audit_p.exists()):
            continue
        mk = json.loads(audit_p.read_text()).get("match_key", d.name.rsplit("_", 1)[0])
        if is_excluded(mk, bench_mks):
            continue
        sp = split_of(mk)
        if sp not in ("train", "val"):
            continue
        items = {json.loads(l)["sample_id"]: json.loads(l) for l in items_p.open() if l.strip()}
        for l in ans_p.open():
            if not l.strip():
                continue
            r = json.loads(l)
            probs = r.get("probs")
            if not probs:
                continue
            it = items.get(r["sample_id"])
            if not it:
                continue
            img_map = {}
            ok = True
            for vn, rel in it["images"].items():
                fp = d / rel
                if not fp.exists():
                    ok = False
                    break
                img_map[vn] = str(fp.relative_to(REPO))
            if not ok or not img_map:
                continue
            top = max(probs, key=probs.get)
            top_p = float(probs[top])
            if top_p < 0.5:
                continue
            rec = {
                "imgs": img_map,
                "roster": it["roster"],
                "probs": probs,
                "top": top,
                "mk": mk,
                "n_views": len(img_map),
            }
            (pool_tr if sp == "train" else pool_va).append(rec)

    def _convert(recs: list[dict], limit: int) -> list[dict]:
        # Prefer multi-view (2-3 views) items first, then balance team vs escape
        mv = [r for r in recs if r["n_views"] >= 2]
        sv = [r for r in recs if r["n_views"] == 1]
        rng.shuffle(mv)
        rng.shuffle(sv)
        picked = mv[: int(limit * 0.75)] + sv[: limit - min(len(mv), int(limit * 0.75))]
        out = []
        for r in picked:
            red = [str(t) for t in r["roster"].get("red", [])]
            blue = [str(t) for t in r["roster"].get("blue", [])]
            state, images = {}, {}
            for vn, path in r["imgs"].items():
                vname = names.get(vn, vn)
                ref = f"{vname}_image"
                state[vname] = ref
                images[ref] = path
            views_txt = ", ".join(f"`{names.get(vn, vn)}`" for vn in r["imgs"])
            context = (
                f"{views_txt} {'are crops' if len(r['imgs']) > 1 else 'is a crop'} cut at the SAME moment "
                "from different cameras filming an FRC (FIRST Robotics Competition) match, around the "
                "spot where a tracker believes one robot is; every crop shows that same spot from its "
                "own camera (the side-camera spots can be off by up to a robot's width). "
                + jr.WINDOW_MARK + jr.WINDOW_BUMPER + jr._window_teams_line(red, blue)
            )
            state["context"] = context
            crit = {t: f"Team {t} (red bumper)" for t in red}
            crit.update({t: f"Team {t} (blue bumper)" for t in blue})
            crit["not_robot"] = jr.WINDOW_NOT_ROBOT
            crit.update({e: jr.JEV_ESCAPE_TEXT[e] for e in ("unreadable", "printed", "other")})
            keys = list(crit.keys())
            rng.shuffle(keys)
            crit_shuf = {k: crit[k] for k in keys}
            mapped = {k: max(0.0, float(r["probs"].get(k, 0.0))) for k in keys}
            tot = sum(mapped.values())
            if tot <= 0.25:
                continue
            clean_p = {k: round(v / tot, 6) for k, v in mapped.items()}
            tgt = max(clean_p, key=clean_p.get)
            q_inst = (
                "Which option matches the white team-number digits on the bumper of the robot at the "
                "marked spot, using every crop? Choose an escape option unless you can actually see a "
                "listed team's digits on that robot's bumper in at least one crop."
            )
            out.append({
                "task": "audit",
                "images": images,
                "state": state,
                "question": {"type": "choice", "instructions": q_inst, "criteria": crit_shuf},
                "target": tgt,
                "soft_probs": clean_p,
                "weight": 1.0,
                "meta": {"source": "audit_jev", "mk": r["mk"], "n_views": r["n_views"]},
            })
        return out

    return _convert(pool_tr, max_train), _convert(pool_va, max_val)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--max-train-team", type=int, default=4200)
    ap.add_argument("--max-train-unreadable", type=int, default=2400)
    ap.add_argument("--max-train-notrobot", type=int, default=1600)
    ap.add_argument("--missing-true-rate", type=float, default=0.22)
    ap.add_argument("--lineup-train", type=int, default=2400)
    ap.add_argument("--lineup-val", type=int, default=250)
    ap.add_argument("--lineup-test", type=int, default=300)
    ap.add_argument("--lineup-neg-rate", type=float, default=0.18)
    ap.add_argument("--audit-train", type=int, default=1800)
    ap.add_argument("--extra-lineup-train", type=Path, default=None,
                    help="optional extra lineup JSONL (e.g. authentic wide-tile lineup cards)")
    ap.add_argument("--extra-lineup-val", type=Path, default=None)
    args = ap.parse_args()
    args.out = args.out.resolve()

    rng = random.Random(args.seed)
    bench_mks = load_bench_matches()
    print(f"Excluding {len(bench_mks)} bench matches, {len(GT_EXCLUDE)} GT matches, "
          f"and test events {sorted(TEST_EVENTS)}", flush=True)

    tr_b, va_b = collect_bumper_harvest(
        bench_mks, rng,
        max_train_team=args.max_train_team,
        max_train_unreadable=args.max_train_unreadable,
        max_train_notrobot=args.max_train_notrobot,
        missing_true_rate=args.missing_true_rate,
    )
    print(f"[1/4 bumper harvest] train={len(tr_b)} val={len(va_b)}", flush=True)

    tr_g, va_g, te_gold = collect_gold_and_equipment(bench_mks, rng)
    print(f"[2/4 gold+equip]     train={len(tr_g)} val={len(va_g)} test_gold(b2)={len(te_gold)}", flush=True)

    tr_l = build_lineup_split("train", bench_mks, rng, args.lineup_train, args.out / "lineup_imgs/train", neg_rate=args.lineup_neg_rate)
    va_l = build_lineup_split("val", bench_mks, rng, args.lineup_val, args.out / "lineup_imgs/val", neg_rate=args.lineup_neg_rate)
    te_l = build_lineup_split("test", bench_mks, rng, args.lineup_test, args.out / "lineup_imgs/test", neg_rate=0.18) if args.lineup_test > 0 else []
    print(f"[3/4 lineup cards]   train={len(tr_l)} val={len(va_l)} test(unseen)={len(te_l)}", flush=True)

    tr_a, va_a = collect_audit_examples(bench_mks, rng, max_train=args.audit_train)
    print(f"[4/4 multi-view aud] train={len(tr_a)} val={len(va_a)}", flush=True)

    tr_wl, va_wl = [], []
    if args.extra_lineup_train and args.extra_lineup_train.exists():
        tr_wl = [json.loads(l) for l in args.extra_lineup_train.open() if l.strip()]
    if args.extra_lineup_val and args.extra_lineup_val.exists():
        va_wl = [json.loads(l) for l in args.extra_lineup_val.open() if l.strip()]
    if tr_wl or va_wl:
        print(f"[+   wide lineup]    train={len(tr_wl)} val={len(va_wl)}", flush=True)

    train_all = tr_b + tr_g + tr_l + tr_wl + tr_a
    val_all = va_b + va_g + va_l + va_wl + va_a
    rng.shuffle(train_all)
    rng.shuffle(val_all)

    # Leakage assertion: ZERO overlap with bench, GT, or TEST_EVENTS in train/val!
    for split_lbl, rows in (("train", train_all), ("val", val_all)):
        for r in rows:
            mk = r.get("meta", {}).get("mk", "")
            assert not is_excluded(mk, bench_mks), f"LEAK in {split_lbl}: {mk}"

    write_jsonl(args.out / "train.jsonl", train_all)
    write_jsonl(args.out / "val.jsonl", val_all)
    write_jsonl(args.out / "test_gold.jsonl", te_gold)
    write_jsonl(args.out / "test_lineup.jsonl", te_l)

    summary = {
        "train_total": len(train_all),
        "val_total": len(val_all),
        "test_gold_total": len(te_gold),
        "test_lineup_total": len(te_l),
        "train_by_task": dict(Counter(r["task"] for r in train_all)),
        "val_by_task": dict(Counter(r["task"] for r in val_all)),
        "excluded_bench_matches": len(bench_mks),
        "excluded_test_events": sorted(TEST_EVENTS),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nDataset summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
