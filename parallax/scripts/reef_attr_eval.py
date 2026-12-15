#!/usr/bin/env python3
"""Tests of the robot-following CORAL scorer attribution on 2025hop qm2-4
(web/field/reef_attribution.py vs the old "who is at the face" rule).

hide   Simulated hiding on real data: events the old rule attributes
       confidently with the scorer clearly at the face; every robot's track
       samples within +-H s of the fill are deleted (or turned into coasting
       predictions); the alliance is re-solved and we count how often the
       original scorer comes back. Precision vs coverage over thresholds.
gt     qm2: attribution from hand-GT robot positions vs from tracker positions.
ident  Identity step (web/field/reef_identity.py): per match the share of
       track-seconds resolved to a team at >= 0.8; qm2 hand GT: the team at
       each GT sample (nearest tracklet within 1 m) raw label vs resolved;
       qm3/qm4: tracklets carrying other-alliance labels and what they became.
sheet  Contact sheet of the attributions that changed (vs --before, a
       directory of earlier <match>.json, else vs the old rule) plus the
       guesses: main view at the fill with each tracklet's path over the
       preceding 6 s in its resolved team's colour (label "team p"; dashed
       when coasting or the identity is below 0.8) and the evidence.

IDENT=0 runs hide / gt on the tracker's own labels (no identity step).

  .venv/bin/python scripts/reef_attr_eval.py hide
  .venv/bin/python scripts/reef_attr_eval.py gt
  .venv/bin/python scripts/reef_attr_eval.py sheet 2025hop_qm3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import reef_attribution as ra  # noqa: E402
from web.field import reef_timeline as rt  # noqa: E402

THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
REAL = ("2025hop_qm2", "2025hop_qm3", "2025hop_qm4")
OUT_DIR = E.OUT / "attribution"


def precision_coverage(rows: list, key_conf: str = "conf", key_ok: str = "ok") -> dict:
    """rows: dicts with a confidence and a correct flag (None = abstained)."""
    out = {}
    n = len(rows)
    for th in THRESHOLDS:
        sel = [r for r in rows if r[key_conf] is not None and r[key_conf] >= th]
        out[th] = {"coverage": round(len(sel) / n, 3) if n else None,
                   "precision": round(sum(r[key_ok] for r in sel) / len(sel), 3) if sel else None,
                   "n": len(sel)}
    return out


def match_inputs(match: str) -> tuple:
    d = json.loads((E.OUT / f"{match}.json").read_text())
    gt = E.load_gt(match)
    lineups = {al: [t.replace("frc", "") for t in gt["teams"][al]] for al in ("blue", "red")}
    tracks = E.replay_tracks(E.load_replay(match))
    return d, gt, lineups, tracks


def rows_of(tracks: rt.RobotTracks) -> list:
    rows = []
    for tid, tr in tracks.tracks.items():
        cf = tr.get("confirmed") or [None] * len(tr["f"])
        for f, team, xy, st, c in zip(tr["f"], tr["team"], tr["xy"], tr["state"], cf):
            rows.append([float(f), tid, tr["alliance"], team, float(xy[0]), float(xy[1]), st, c])
    return rows


def use_identity() -> bool:
    return os.environ.get("IDENT", "1") != "0"


def hide(rows: list, t: float, half: float, fps: float, mode: str) -> list:
    """Every robot unseen within +-half s of t: samples deleted, or replaced by
    constant-velocity "coasting" predictions from the last sample before."""
    f0, f1 = (t - half) * fps, (t + half) * fps
    if mode == "delete":
        return [r for r in rows if not (f0 <= r[0] <= f1)]
    out, by = [], {}
    for r in rows:
        by.setdefault(r[1], []).append(r)
    for tid, rs in by.items():
        rs.sort(key=lambda r: r[0])
        before = [r for r in rs if r[0] < f0]
        if len(before) >= 2:
            a, b = before[-1], next((r for r in reversed(before) if r[0] <= before[-1][0] - 0.5 * fps), before[0])
            dtf = max(a[0] - b[0], 1.0)
            vx, vy = (a[4] - b[4]) / dtf, (a[5] - b[5]) / dtf
        else:
            a, vx, vy = None, 0.0, 0.0
        for r in rs:
            if f0 <= r[0] <= f1:
                if a is None:
                    continue
                k = r[0] - a[0]
                out.append([r[0], r[1], r[2], r[3], a[4] + vx * k, a[5] + vy * k, "coasting"] + list(r[7:8]))
            else:
                out.append(r)
    return out


def events_for(d: dict, reefs: dict, back_keys: set) -> list:
    out = []
    for e in d["events"]:
        if e["t"] is None:
            continue
        reef = reefs[e["alliance"]]
        face = e["branch"] if e["level"] == "L1" else reef.face_of_branch(e["branch"])
        out.append(dict(e, face=face, back=e["slot"] in back_keys))
    return out


def context():
    slots, faces, _ = E.slots_and_faces()
    back_keys = {sl.key for sl, b in zip(slots, E.back_masks(slots)["fused"]) if b}
    cam = E.base_views()["main"].cam_pos
    reefs = {al: ra.Reef.from_faces(faces, al, cam) for al in ("blue", "red")}
    return slots, faces, back_keys, reefs


def old_attr(e, tracks, faces_by, lineup):
    f = faces_by[(e["alliance"], e["face"])]
    a = rt.attribute(e["t"], e["alliance"], f.center, f.normal, tracks, lineup=lineup)
    return a


def cmd_hide(args) -> dict:
    P = ra.Params(**json.loads(os.environ.get("PARAMS_JSON", "{}")))
    _, faces, back_keys, reefs = context()
    faces_by = {(f.alliance, f.letters): f for f in faces}
    results = {}
    for half in (2.0, 3.0):
        for mode in ("delete", "coast"):
            rows_new, rows_old = [], []
            for m in REAL:
                d, gt, lineups, tracks = match_inputs(m)
                evs = events_for(d, reefs, back_keys)
                base = rows_of(tracks)
                for i, e in enumerate(evs):
                    a = e.get("attr_old") or {"team": e.get("team"), "conf": e.get("attr_conf"),
                                              "candidates": e.get("attr_candidates", [])}
                    cands = a.get("candidates") or []
                    if (e["back"] or e["level"] == "L1" or e["conf_level"] != "high" or not a.get("team")
                            or (a.get("conf") or 0) < 0.6 or not cands or cands[0].get("min_dist_m", 9) > 1.0):
                        continue
                    truth = a["team"]
                    hid = hide(base, e["t"], half, tracks.fps, mode)
                    tt, _ = ra.team_tracks(rt.RobotTracks(hid, fps=tracks.fps), lineups, identity=use_identity())
                    sub = [x for x in evs if x["alliance"] == e["alliance"]]
                    res = ra.solve_alliance(sub, lineups[e["alliance"]], tt, reefs[e["alliance"]], P)
                    r = res[sub.index(e)]
                    rows_new.append({"match": m, "slot": e["slot"], "t": e["t"], "truth": truth,
                                     "guess": r["best_guess"], "conf": r["attr_conf"], "status": r["status"],
                                     "ok": r["best_guess"] == truth,
                                     "how": r["evidence"][r["best_guess"]]["how"]})
                    ho = rt.RobotTracks(hid, fps=tracks.fps)
                    o = old_attr(e, ho, faces_by, lineups[e["alliance"]])
                    rows_old.append({"conf": o["conf"] if o["team"] else None, "ok": o["team"] == truth})
            n = len(rows_new)
            results[f"+-{half:g}s {mode}"] = {
                "n": n,
                "new_recovered": round(sum(r["ok"] for r in rows_new) / n, 3) if n else None,
                "new_status": {s: sum(r["status"] == s for r in rows_new) for s in ("confident", "guess", "unknown")},
                "new_how": {h: sum(r["how"] == h for r in rows_new) for h in ("seen", "coasting", "bridged", "none")},
                "old_recovered": round(sum(r["ok"] for r in rows_old) / n, 3) if n else None,
                "new_pc": precision_coverage(rows_new), "old_pc": precision_coverage(rows_old),
                "misses": [(r["match"], r["slot"], r["t"], r["truth"], r["guess"], r["conf"]) for r in rows_new
                           if not r["ok"]][:12]}
            print(f"+-{half:g}s {mode}: n={n} new recovered {results[f'+-{half:g}s {mode}']['new_recovered']}"
                  f" old {results[f'+-{half:g}s {mode}']['old_recovered']}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "hide_test.json").write_text(json.dumps(results, indent=1))
    return results


def cmd_gt(args) -> dict:
    P = ra.Params(**json.loads(os.environ.get("PARAMS_JSON", "{}")))
    _, faces, back_keys, reefs = context()
    m = "2025hop_qm2"
    d, gt, lineups, tracks = match_inputs(m)
    gtr = E.gt_tracks(m)
    evs = events_for(d, reefs, back_keys)
    tt_trk, _ = ra.team_tracks(tracks, lineups, identity=use_identity())
    tt_gt = ra.TeamTracks.from_robot_tracks(gtr, lineups)
    rows = []
    for al in ("blue", "red"):
        sub = [e for e in evs if e["alliance"] == al]
        a = ra.solve_alliance(sub, lineups[al], tt_trk, reefs[al], P)
        g = ra.solve_alliance(sub, lineups[al], tt_gt, reefs[al], P)
        for e, x, y in zip(sub, a, g):
            rows.append({"slot": e["slot"], "t": e["t"], "trk": x["team"], "trk_status": x["status"],
                         "trk_conf": x["attr_conf"], "gt": y["team"], "gt_status": y["status"],
                         "gt_conf": y["attr_conf"]})
    both = [r for r in rows if r["trk"] and r["gt"]]
    conf = [r for r in both if r["trk_status"] == "confident" and r["gt_status"] == "confident"]
    res = {"events": len(rows), "both_named": len(both), "agree": sum(r["trk"] == r["gt"] for r in both),
           "both_confident": len(conf), "agree_confident": sum(r["trk"] == r["gt"] for r in conf),
           "gt_teams_annotated": sorted(tt_gt.teams),
           "disagreements": [(r["slot"], r["t"], r["trk"], r["trk_conf"], r["gt"], r["gt_conf"]) for r in both
                             if r["trk"] != r["gt"]]}
    print(json.dumps(res, indent=1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gt_agreement.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- sheet


def _draw_path(img, view, tr, t0, t1, col, label):
    """Team path t0..t1 on the main view; coasting / borrowed-label stretches dashed."""
    sel = (tr["t"] >= t0) & (tr["t"] <= t1)
    if sel.sum() < 2:
        return
    xy = tr["xy"][sel]
    trust = tr["trust"][sel]
    uv, ok = view.project(np.c_[xy, np.zeros(len(xy))])
    uv = uv - np.asarray(view.origin)
    for k in range(len(uv) - 1):
        if not (ok[k] and ok[k + 1]):
            continue
        p0, p1 = tuple(np.round(uv[k]).astype(int)), tuple(np.round(uv[k + 1]).astype(int))
        if trust[k] >= ra.TRUSTED and trust[k + 1] >= ra.TRUSTED:
            cv2.line(img, p0, p1, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(img, p0, p1, col, 2, cv2.LINE_AA)
        elif k % 2 == 0:
            cv2.line(img, p0, p1, col, 1, cv2.LINE_AA)
    if ok[-1]:
        p = tuple(np.round(uv[-1]).astype(int))
        cv2.circle(img, p, 5, col, -1, cv2.LINE_AA)
        cv2.putText(img, label, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def sheet_tiles(match: str, picks: list, path_s: float = 6.0) -> list:
    """picks: event dicts (from <match>.json, new attribution in place, old in attr_old)."""
    import reef_scoring_overlay as O
    st = O.MatchState(match)
    _, faces, back_keys, reefs = context()
    d, gt, lineups, tracks = match_inputs(match)
    from web.field import reef_identity as ri
    ident = ri.resolve(tracks, lineups)
    view = E.base_views()["main"]
    cap = cv2.VideoCapture(str(E.video_path(match)))
    tiles = []
    for e in picks:
        f = int(round(e["t"] * E.FPS))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        im = im[:723].copy()
        reef = reefs[e["alliance"]]
        face = e["branch"] if e["level"] == "L1" else reef.face_of_branch(e["branch"])
        P = reef.pose(face)
        uvp, okp = view.project(np.array([[P[0], P[1], 0.0]]))
        cx, cy = (uvp[0] - np.asarray(view.origin)) if okp.all() else (960, 360)
        for tk in ident.tracklets:
            if tk.alliance != e["alliance"] or tk.t1 < e["t"] - path_s or tk.t0 > e["t"] + 0.5:
                continue
            tm, pk = ident.map_team(tk.id)
            col = st.bgr(tm) if tm != ri.NONE else (160, 160, 160)
            sure = pk >= 0.8 and tm != ri.NONE
            st_ = [(s_ or "visible") for s_ in tk.state]
            tr = {"t": tk.t, "xy": tk.xy,
                  "trust": np.array([1.0 if (sure and s_ != "coasting") else 0.0 for s_ in st_])}
            _draw_path(im, view, tr, e["t"] - path_s, e["t"] + 0.5, col,
                       f"{tm if tm != ri.NONE else 'none'} {pk:.2f}" + ("" if tk.votes else " (no label)"))
        cv2.drawMarker(im, (int(cx), int(cy)), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        half = 260
        x0, y0 = int(np.clip(cx - half * 1.6, 0, im.shape[1] - 2 * half * 1.6)), int(np.clip(cy - half, 0, im.shape[0] - 2 * half))
        crop = im[y0:y0 + 2 * half, x0:x0 + int(2 * half * 1.6)]
        crop = cv2.resize(crop, (640, 400), interpolation=cv2.INTER_AREA)
        bar = np.full((92, 640, 3), 24, np.uint8)
        old = e.get("attr_before") or e.get("attr_old") or {}
        new_t = e.get("team") or e.get("attr_guess")
        l1 = (f"{e['slot']} t={e['t']:.1f}s ({e['clock']}) {'BACK ' if e['slot'] in back_keys else ''}"
              f"fill {e['conf_level']}")
        l2 = (f"old {old.get('team')} {old.get('conf')}  ->  new {new_t} {e.get('attr_conf')} "
              f"[{e.get('attr_status')}]  runner-up {e.get('runner_up')} {e.get('runner_up_conf')}")
        ev = e.get("attr_evidence") or {}
        l3 = "  ".join(f"{tm}: pose {v['pose']:.2f} brg {v['bridge']:.2f} app {v['approach']:.1f} "
                       f"{v['how'][:4]}" for tm, v in ev.items())
        cyc = e.get("attr_cycle") or {}
        l4 = f"cycle: {cyc.get('why')} ({cyc.get('penalty')})  prev {cyc.get('prev_t')}  {e.get('attr_note') or ''}"
        for k, (txt, col) in enumerate(((l1, (255, 255, 255)), (l2, st.bgr(new_t)),
                                        (l3, (200, 200, 200)), (l4, (200, 200, 200)))):
            cv2.putText(bar, txt, (6, 18 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42 if k == 2 else 0.47, col, 1,
                        cv2.LINE_AA)
        tiles.append(np.vstack([bar, crop]))
    cap.release()
    return tiles


def cmd_sheet(args) -> None:
    import reef_scoring_overlay as O
    for m in args.matches or REAL:
        d = json.loads((E.OUT / f"{m}.json").read_text())
        evs = [e for e in d["events"] if e["t"] is not None]
        if args.before:
            prev = {x["slot"]: x for x in json.loads((Path(args.before) / f"{m}.json").read_text())["events"]}
            for e in evs:
                b = prev.get(e["slot"]) or {}
                e["attr_before"] = {"team": b.get("attr_guess"), "conf": b.get("attr_conf"),
                                    "status": b.get("attr_status")}
            changed = [e for e in evs if (e["attr_before"]["team"], e["attr_before"]["status"])
                       != (e.get("attr_guess"), e.get("attr_status"))]
        else:
            changed = [e for e in evs if (e.get("attr_old") or {}).get("team") != (e.get("team") or e.get("attr_guess"))
                       and (e.get("team") or e.get("attr_guess"))]
        extra = []
        if args.auto_alliance and m == args.auto_match:
            extra = [e for e in evs if e["alliance"] == args.auto_alliance and e["period"] == "auto" and e not in changed]
        guesses = [e for e in evs if e.get("attr_status") == "guess" and e not in changed and e not in extra]
        picks = sorted(changed + guesses + extra, key=lambda e: e["t"])
        tiles = sheet_tiles(m, picks)
        if tiles:
            O._grid(tiles, OUT_DIR / f"{m}_attr_changes.jpg", cols=3)
        print(m, "changed", len(changed), "guesses", len(guesses), "auto extra", len(extra), "tiles", len(tiles))


def cmd_ident(args) -> dict:
    from web.field import reef_identity as ri
    out = {}
    for m in args.matches or REAL:
        d, gt, lineups, tracks = match_inputs(m)
        ident = ri.resolve(tracks, lineups)
        res = {"metrics": ident.metrics()}
        gtr = E.gt_tracks(m)
        if gtr is not None:
            res["gt"] = gt_identity(ident, gtr)
        wrong = []
        for tk in ident.tracklets:
            if tk.wrong_labels:
                tm, pk = ident.map_team(tk.id)
                wrong.append({"src": tk.src, "alliance": tk.alliance, "t0": round(tk.t0, 2), "t1": round(tk.t1, 2),
                              "wrong_labels": {k: round(v, 2) for k, v in tk.wrong_labels.items()},
                              "own_votes": {k: round(v, 2) for k, v in tk.votes.items()},
                              "resolved": tm, "p": round(pk, 3)})
        res["wrong_alliance_tracklets"] = wrong
        out[m] = res
        mm = res["metrics"]["all"]
        print(f"{m}: track {mm['track_s']} s, resolved >=0.8 {mm['resolved_frac']}, raw labelled "
              f"{mm['raw_labelled_frac']}, none {mm['none_frac']}; wrong-alliance tracklets {len(wrong)}")
        if "gt" in res:
            print("  GT:", res["gt"])
        for w in wrong:
            print("  ", w)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "identity.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def gt_identity(ident, gtr, max_d: float = 1.0) -> dict:
    """At each hand-GT sample: the nearest same-alliance tracklet sample within
    max_d m; its raw tracker label vs its resolved team."""
    from web.field import reef_identity as ri
    rows = []
    for team, tr in gtr.tracks.items():
        al = tr["alliance"]
        for f, xy in zip(tr["f"], tr["xy"]):
            t = f / gtr.fps
            best = None
            for tk in ident.tracklets:
                if tk.alliance != al or tk.t0 - 0.11 > t or tk.t1 + 0.11 < t:
                    continue
                j = int(np.argmin(np.abs(tk.t - t)))
                if abs(tk.t[j] - t) > 0.11:
                    continue
                dd = float(np.linalg.norm(tk.xy[j] - xy))
                if dd <= max_d and (best is None or dd < best[0]):
                    best = (dd, tk, j)
            if best is None:
                rows.append(None)
                continue
            _, tk, j = best
            k, pk = ident.map_team(tk.id)
            raw = tk.labels[j]
            rows.append((team, str(raw) if raw else None, k, pk))
    mt = [r for r in rows if r is not None]
    n = len(mt)

    def pct(x):
        return round(100.0 * x / n, 1) if n else None
    return {
        "gt_samples": len(rows), "matched_within_1m": n,
        "raw": {"labelled_pct": pct(sum(r[1] is not None for r in mt)),
                "right_pct": pct(sum(r[1] == r[0] for r in mt)),
                "wrong_pct": pct(sum(r[1] is not None and r[1] != r[0] for r in mt))},
        "resolved": {"right_pct": pct(sum(r[2] == r[0] for r in mt)),
                     "wrong_pct": pct(sum(r[2] not in (r[0], ri.NONE) for r in mt)),
                     "none_pct": pct(sum(r[2] == ri.NONE for r in mt))},
        "resolved_p08": {"covered_pct": pct(sum(r[3] >= 0.8 and r[2] != ri.NONE for r in mt)),
                         "right_pct": pct(sum(r[3] >= 0.8 and r[2] == r[0] for r in mt)),
                         "precision": round(sum(r[3] >= 0.8 and r[2] == r[0] for r in mt)
                                            / max(1, sum(r[3] >= 0.8 and r[2] != ri.NONE for r in mt)), 3)},
        "unlabelled_samples": {"n": sum(r[1] is None for r in mt),
                               "resolved_right": sum(r[1] is None and r[2] == r[0] for r in mt),
                               "resolved_wrong": sum(r[1] is None and r[2] not in (r[0], ri.NONE) for r in mt)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("hide", "gt", "ident", "sheet"))
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--before", default=None, help="sheet: directory of earlier <match>.json to diff against")
    ap.add_argument("--auto-match", default="2025hop_qm3", help="sheet: also show this match's AUTO fills ...")
    ap.add_argument("--auto-alliance", default=None, help="... of this alliance")
    args = ap.parse_args()
    {"hide": cmd_hide, "gt": cmd_gt, "ident": cmd_ident, "sheet": cmd_sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
