#!/usr/bin/env python3
"""Spot-check video for the 2025 REEF scoring events (scripts/reef_events.py).

Full match, 29.97 fps, H.264 through an ffmpeg pipe:

* every readable slot's projected CORAL silhouette on all three camera
  panels, coloured by its SOLVED state and SCORER: thin dark grey = empty;
  filled = the scorer's colour (three per alliance, TBA station order 1-2-3;
  light grey = filled but unattributed); a thick double outline for 1 s at
  the fill time; slots read through the REEF (back faces) are DASHED; a small
  red tick where the live raw read of that camera disagrees with the solved
  state; branch letters on L4 only;
* the scoring robot's SAM3 mask flashing in its colour for ~1 s at each
  attributed fill (masks cached by scripts/reef_scorer_masks.py; no mask, no
  flash: never a box or ring);
* attribution confidence (``--attr-min-conf``, default the reef_events
  value): a scorer at or above it is drawn solid; a best GUESS below it is
  striped (scorer colour / grey outline, hatched map cell, "2080?" in the
  ticker, dashed mask outline without fill); no usable evidence = grey;
* a scoring panel per alliance over the stands above each REEF: the REEF from
  above (faces as on the field, drivers' wall marked) with branches A-L x
  L2/L3/L4 cells filled in the scorer's colour, the L1 count, a running
  CORAL-points total vs the TBA final, a key (team colour, CORAL count,
  points; unattributed), the match clock and a ticker of the last placements
  in the scorers' colours.

Contact sheets per match: <match>_sheet.jpg (12 events, 6 most / 6 least
confident: before / after crops from the best camera plus the main view at
the fill with the scorer's mask), <match>_back_sheet.jpg (back-face L2/L3
events only, crops from the camera with the most usable pixels) and
<match>_frames.jpg (four rendered frames: mask flashes and a late moment
with several scorers' colours).

  .venv/bin/python scripts/reef_scoring_overlay.py 2025hop_qm2
  .venv/bin/python scripts/reef_scoring_overlay.py --all            # 4 in parallel
  .venv/bin/python scripts/reef_scoring_overlay.py 2025hop_qm2 --sheet-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import reef_geometry as rgeo  # noqa: E402
from web.field import reef_gt  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402
from web.field import reef_timeline as rt  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

OUT_DIR = ROOT / f"data/prior_years/{E.EVENT}/reef_overlay"
FPS = E.FPS
ALLIANCE_BGR = {"blue": (235, 130, 25), "red": (50, 50, 235)}
ALLIANCE_RGB = {k: (v[2], v[1], v[0]) for k, v in ALLIANCE_BGR.items()}


def _hex(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# Scorer colours, TBA station order 1-2-3 (RGB). Each alliance reads as its
# own family; none is magenta (REEF pipe), teal (ALGAE), white (CORAL) or grey
# (carpet). Unattributed fills are a neutral light grey: "unknown".
SCORER_RGB = {"blue": [_hex("#5AC8FA"), _hex("#2F6BFF"), _hex("#8E8CFF")],
              "red": [_hex("#FF3B30"), _hex("#FF9F0A"), _hex("#FFD60A")]}
UNATTR_RGB = (200, 200, 200)
GREY = (150, 150, 150)
EMPTY_BGR = (95, 95, 95)
GUESS_GAP_BGR = (70, 70, 70)    # the grey between a GUESS outline's colour dashes
TICK = (0, 0, 255)
IMPROVED_RGB = (48, 209, 88)    # bright emerald green: stands out from blue/red scorers
IMPROVED_BGR = (88, 209, 48)
IMPROVED_CALLOUT_S = 4.5
IMPROVED_HALO_S = 3.5
FLASH_S = 1.0
MASK_BEFORE_S, MASK_AFTER_S = 0.2, 1.0
PANEL_W, PANEL_H = 440, 214
PANEL_POS = {"blue": (8, 8), "red": (1920 - 8 - PANEL_W, 8)}
LEVEL_ORDER = ("L2", "L3", "L4")


def _font(size, bold=False, mono=False):
    cands = (["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"] if mono else
             [f"/usr/share/fonts/truetype/noto/NotoSans-{'Bold' if bold else 'Regular'}.ttf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"])
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


FONTS = {}


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in FONTS:
        FONTS[k] = _font(size, bold, mono)
    return FONTS[k]


# ---------------------------------------------------------------- match state


def _build_improvements(new_doc: dict, prev_doc: dict) -> tuple:
    """Compare ``new_doc`` against ``prev_doc`` (e.g. --masks none) and return
    (improvements_by_slot, summary_dict)."""
    old_by = {e["slot"]: e for e in prev_doc.get("events", []) if e.get("level") != "L1"}
    new_by = {e["slot"]: e for e in new_doc.get("events", []) if e.get("level") != "L1"}
    rank = {"none": 0, "low": 1, "high": 2}
    imps = {}
    for sl, ne in new_by.items():
        oe = old_by.get(sl)
        if not oe or ne.get("t") is None:
            continue
        ot, nt = oe.get("t"), ne.get("t")
        oc, nc = oe.get("conf") or 0.0, ne.get("conf") or 0.0
        ol, nl = oe.get("conf_level") or "none", ne.get("conf_level") or "none"
        oteam, nteam = oe.get("team"), ne.get("team")
        opinned = "pinned" in (oe.get("note") or "")
        npinned = "pinned" in (ne.get("note") or "")
        dt = (nt - ot) if ot is not None else None

        kind = None
        if (opinned and not npinned) or (ol == "none" and nl in ("low", "high")):
            kind = "RECOVERED"
        elif dt is not None and abs(dt) >= 1.5 and (rank[nl] > rank[ol] or nc > oc + 0.15):
            kind = "RETIMED"
        elif rank[nl] > rank[ol] or (nc - oc) >= 0.15:
            kind = "CONF UP"
        elif not oteam and nteam:
            kind = "ATTRIBUTED"
        if not kind:
            continue

        al = ne["alliance"].upper()
        slot_lbl = f"{al} {ne['level']}-{ne['branch']}"
        o_clk = oe.get("clock") or (f"{ot:.1f}s" if ot is not None else "untimed")
        n_clk = ne.get("clock") or f"{nt:.1f}s"
        o_tm = str(oteam) if oteam else "?"
        n_tm = str(nteam) if nteam else "?"
        o_tag = f"{oc:.2f} {ol}" + (" pinned" if opinned else "")
        n_tag = f"{nc:.2f} {nl.upper()}"
        if kind in ("RECOVERED", "RETIMED"):
            prev_s = f"PREV: {o_tag} @ {o_clk} (#{o_tm})"
            new_s = f"NEW: {n_tag} @ {n_clk} (#{n_tm})"
            if "2/2 cameras agree" in (ne.get("note") or ""):
                new_s += " [2/2 cams]"
        elif kind == "CONF UP":
            o_note = f" ({oe['note']})" if oe.get("note") else ""
            prev_s = f"PREV: {o_tag}{o_note}"
            new_s = f"NEW: {n_tag} (#{n_tm})"
        else:
            prev_s = f"PREV: unattributed ({o_tag})"
            new_s = f"NEW: team #{n_tm} attributed"

        imps[sl] = {
            "slot": sl,
            "kind": kind,
            "t": float(nt),
            "old_t": float(ot) if ot is not None else None,
            "headline": f"NEW MASK {kind}  |  {slot_lbl}  (#{n_tm})",
            "detail": f"{prev_s}   ->   {new_s}",
        }

    ov = prev_doc.get("validation", {}).get("events", {})
    nv = new_doc.get("validation", {}).get("events", {})
    summary = {
        "total": len(imps),
        "old_high": ov.get("high"),
        "new_high": nv.get("high"),
        "old_none": ov.get("none"),
        "new_none": nv.get("none"),
        "old_pinned": len(ov.get("pinned_to_window_edge", ())),
        "new_pinned": len(nv.get("pinned_to_window_edge", ())),
        "old_attr": ov.get("attributed"),
        "new_attr": nv.get("attributed"),
    }
    return imps, summary


class MatchState:
    """Everything the renderer needs for one match."""

    def __init__(self, match: str, attr_min_conf: float = None, compare_path: Path = None):
        self.match = match
        self.doc = json.loads((E.OUT / f"{match}.json").read_text())
        self.attr_min_conf = (attr_min_conf if attr_min_conf is not None
                              else self.doc.get("attribution", {}).get("attr_min_conf", 0.6))
        mode = self.doc.get("offsets_mode", "loo")
        self.offsets = E.load_offsets(match, mode)
        self.reads = E.cached_reads(match, self.offsets)
        self.masks_mode = str(self.reads.get("masks_mode", "none"))
        self.emp_masks = E.load_emp_masks(self.masks_mode)
        self.replay = E.load_replay(match)
        self.periods, _ = E.match_periods(match, self.replay)
        self.tracks = E.replay_tracks(self.replay)
        self.gt = E.load_gt(match)
        self.post = E.final_post(self.reads, self.tracks, self.offsets, self.periods, self.gt,
                                 self.doc["slots"])
        self.views = E.base_views()
        reg = json.loads(str(self.reads["endgame_reg"]))
        self.egv = E.endgame_views(self.views, reg)
        self.slots, self.faces, _ = E.slots_and_faces()
        self.slot_idx = {s.key: i for i, s in enumerate(self.slots)}
        self.geo = {("std", c): E.geometry(self.views[c], self.slots, self.offsets)
                    for c in E.CAMERAS}
        for c, v in self.egv.items():
            self.geo[("eg", c)] = E.geometry(v, self.slots, self.offsets)
        self.viewobj = {("std", c): self.views[c] for c in E.CAMERAS}
        self.viewobj.update({("eg", c): v for c, v in self.egv.items()})
        # Layered slots (back-face L2/L3 + any empirical back-L4/front slots dropped by geo).
        self.back_geo = {}
        for key, v in self.viewobj.items():
            L = E.build_view_layers(v, self.slots, self.offsets, self.emp_masks)
            geo_keys = {g.key for g in self.geo.get(key, ())}
            has_emp = bool(self.emp_masks and v.camera in self.emp_masks)
            extra = []
            for g in L.geoms:
                sl = self.slots[g.idx]
                if E.is_back(v, sl):
                    extra.append(g)
                elif has_emp and g.key not in geo_keys:
                    # Include newly-recovered empirical slots (e.g. red_AL4/DL4/KL4 on corner_right)
                    extra.append(g)
            self.back_geo[key] = extra
        # Scorer colours: TBA station order.
        self.lineup = {al: [tm.replace("frc", "") for tm in self.gt["teams"][al]] for al in ("blue", "red")}
        self.team_rgb = {tm: SCORER_RGB[al][i] for al in self.lineup for i, tm in enumerate(self.lineup[al])}
        mp = E.OUT / "masks" / f"{match}.json"
        self.masks = json.loads(mp.read_text())["events"] if mp.exists() else {}
        self.sample_frames = self.reads["frames"]
        self.layout = self.reads["layout"]
        self.sol = {s["key"]: s for s in self.doc["slots"]}
        self.events = [e for e in self.doc["events"]]
        self.scorer = {e["slot"]: self.who(e) for e in self.events if e["level"] != "L1"}
        self.timed = sorted([e for e in self.events if e["t"] is not None], key=lambda e: e["t"])
        self.face_by = {(f.alliance, b): f for f in self.faces for b in f.letters}
        self.tba_points = {al: self._tba_points(al) for al in ("blue", "red")}
        self.l1 = self.doc.get("l1_trough", {}).get("by_alliance", {})
        self.improvements, self.compare_summary = ({}, None)
        if compare_path is not None and Path(compare_path).exists():
            prev_doc = json.loads(Path(compare_path).read_text())
            self.improvements, self.compare_summary = _build_improvements(self.doc, prev_doc)

    def who(self, e) -> tuple:
        """(team or None, "confident" | "guess" | "unknown") at this overlay's
        threshold: a best guess at or above ``attr_min_conf`` is confident."""
        if "attr_guess" not in e:                      # files from before the joint model
            return (e.get("team"), "confident" if e.get("team") else "unknown")
        g = e.get("attr_guess")
        if not g:
            return (None, "unknown")
        if e.get("attr_cap") == "guess":          # never more than a guess (unseen robot / double)
            return (g, "guess")
        return (g, "confident" if (e.get("attr_conf") or 0) >= self.attr_min_conf else "guess")

    def rgb(self, team) -> tuple:
        """Scorer colour (RGB); light grey when unattributed / not in the lineup."""
        return self.team_rgb.get(str(team), UNATTR_RGB) if team else UNATTR_RGB

    def bgr(self, team) -> tuple:
        r, g, b = self.rgb(team)
        return (b, g, r)

    def _tba_points(self, al: str) -> int:
        r = self.gt["reef"][al]
        pts = 0
        for lv in LEVEL_ORDER:
            a, f = set(r["auto"]["branches"][lv]), set(r["final"]["branches"][lv])
            pts += reef_gt.AUTO_POINTS[lv] * len(a & f) + reef_gt.TELEOP_POINTS[lv] * len(f - a)
        return pts + reef_gt.AUTO_POINTS["L1"] * r["auto"]["trough"] + reef_gt.TELEOP_POINTS["L1"] * r["final"]["trough"]

    def sample_at(self, frame: int) -> int:
        k = int(np.searchsorted(self.sample_frames, frame))
        k = min(max(k, 0), len(self.sample_frames) - 1)
        if k > 0 and abs(self.sample_frames[k - 1] - frame) < abs(self.sample_frames[k] - frame):
            k -= 1
        return k

    def state(self, key: str, t: float) -> str:
        """'empty' | 'full' | 'unknown' (TBA full at the end, never timed)."""
        s = self.sol.get(key)
        if s is None:
            return "empty"
        if s["case"] == "empty":
            return "empty"
        if s["fill_t"] is None:
            return "unknown"
        if t < s["fill_t"]:
            return "empty"
        if s["remove_t"] is not None and t >= s["remove_t"]:
            return "empty"
        return "full"

    def points_at(self, al: str, t: float) -> int:
        pts = 0
        for e in self.timed:
            if e["alliance"] == al and e["t"] <= t:
                pts += e["points"]
        p = self.periods
        if t >= p.match_end:
            pts += sum(e["points"] for e in self.events if e["alliance"] == al and e["t"] is None)
        if not self.l1.get(al, {}).get("clean"):
            # L1 is count-only: TBA's counts land at the end of each period.
            r = self.gt["reef"][al]
            if t >= p.auto_end + rt.AUTO_HOLD_S:
                pts += reef_gt.AUTO_POINTS["L1"] * r["auto"]["trough"]
            if t >= p.match_end:
                pts += reef_gt.TELEOP_POINTS["L1"] * r["final"]["trough"]
        return pts

    def l1_count(self, al: str, t: float) -> int:
        if self.l1.get(al, {}).get("clean"):
            return sum(1 for e in self.timed if e["alliance"] == al and e["level"] == "L1" and e["t"] <= t)
        r = self.gt["reef"][al]
        p = self.periods
        return ((r["auto"]["trough"] if t >= p.auto_end + rt.AUTO_HOLD_S else 0)
                + (r["final"]["trough"] if t >= p.match_end else 0))


# ---------------------------------------------------------------- drawing: cameras


def dashed_poly(img, poly, col, thick=1, dash=5, gap=4):
    """Closed polyline drawn dashed."""
    pts = np.vstack([poly, poly[:1]]).astype(float)
    carry = 0.0
    on = True
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        L = float(np.hypot(*seg))
        pos = 0.0
        while pos < L:
            step = (dash if on else gap) - carry
            end = min(L, pos + step)
            if on:
                p0 = a + seg * (pos / max(L, 1e-9))
                p1 = a + seg * (end / max(L, 1e-9))
                cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), col, thick,
                         cv2.LINE_AA)
            if end - pos < step:
                carry += end - pos
                break
            carry = 0.0
            pos = end
            on = not on


def draw_views(img: np.ndarray, st: MatchState, frame: int, t: float) -> None:
    k = st.sample_at(frame)
    lay = int(st.layout[k])
    if lay == 2:
        return
    for c in E.CAMERAS:
        key = ("std", c) if (lay == 0 or c == "main") else ("eg", c)
        if key not in st.geo:
            continue
        v = st.viewobj[key]
        ox, oy = v.origin
        sc = st.post["scores"][c][k]
        wt = st.post["weights"][c][k]
        items = [(g, False) for g in st.geo[key]] + [(g, True) for g in st.back_geo.get(key, ())]
        # Back faces first, so front outlines sit on top.
        for g, back in sorted(items, key=lambda it: not it[1]):
            s = st.slots[g.idx]
            state = st.state(s.key, t)
            sol = st.sol[s.key]
            poly = np.round(g.poly + [ox, oy]).astype(np.int32)
            fill_t = sol["fill_t"]
            team, status = st.scorer.get(s.key, (None, "unknown"))
            col = st.bgr(team)
            guess = status == "guess"
            flashing = fill_t is not None and 0 <= t - fill_t <= FLASH_S
            if flashing:
                cv2.polylines(img, [poly], True, (0, 0, 0), 6, cv2.LINE_AA)
                if guess:                                  # striped: scorer colour / grey
                    cv2.polylines(img, [poly], True, GUESS_GAP_BGR, 4, cv2.LINE_AA)
                    dashed_poly(img, poly, col, 4, dash=4, gap=4)
                else:
                    cv2.polylines(img, [poly], True, col, 4, cv2.LINE_AA)
                cv2.polylines(img, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
            elif state == "full":
                thick = 2 if sol["conf_level"] == "high" else 1
                if guess:
                    cv2.polylines(img, [poly], True, (0, 0, 0), thick + 2, cv2.LINE_AA)
                    cv2.polylines(img, [poly], True, GUESS_GAP_BGR, thick, cv2.LINE_AA)
                    dashed_poly(img, poly, col, thick, dash=3, gap=3)
                elif back:
                    dashed_poly(img, poly, (0, 0, 0), thick + 2)
                    dashed_poly(img, poly, col, thick)
                else:
                    cv2.polylines(img, [poly], True, (0, 0, 0), thick + 2, cv2.LINE_AA)
                    cv2.polylines(img, [poly], True, col, thick, cv2.LINE_AA)
            elif state == "unknown":
                if t >= st.periods.match_end:
                    cv2.polylines(img, [poly], True, (200, 200, 200), 1, cv2.LINE_AA)
            elif back:
                dashed_poly(img, poly, EMPTY_BGR, 1, dash=3, gap=5)
            else:
                cv2.polylines(img, [poly], True, EMPTY_BGR, 1, cv2.LINE_AA)
            # Highlight improved detections with an unmistakable emerald halo + tag.
            imp = st.improvements.get(s.key)
            if imp is not None and 0.0 <= t - imp["t"] <= IMPROVED_HALO_S:
                x0i, y0i = int(poly[:, 0].min()) - 6, int(poly[:, 1].min()) - 6
                x1i, y1i = int(poly[:, 0].max()) + 6, int(poly[:, 1].max()) + 6
                cv2.rectangle(img, (x0i, y0i), (x1i, y1i), (0, 0, 0), 5, cv2.LINE_AA)
                cv2.rectangle(img, (x0i, y0i), (x1i, y1i), IMPROVED_BGR, 2, cv2.LINE_AA)
                tag = f"+{s.level}-{s.branch} {imp['kind']}"
                ty = max(16, y0i - 5)
                cv2.putText(img, tag, (x0i, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, tag, (x0i, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, IMPROVED_BGR, 1, cv2.LINE_AA)
            # Raw read vs solved state.
            if wt[g.idx] > 0 and np.isfinite(sc[g.idx]) and state in ("full", "empty"):
                raw_full = sc[g.idx] >= rt.LLR_CENTER
                if raw_full != (state == "full"):
                    x1 = int(poly[:, 0].max()) + 2
                    y0 = int(poly[:, 1].min()) + 2
                    pts = np.array([[x1, y0 + 4], [x1 + 3, y0 + 7], [x1 + 8, y0]], np.int32)
                    cv2.polylines(img, [pts], False, TICK, 2, cv2.LINE_AA)
            if s.level == "L4" and g.facing > rr.FACING_MIN:
                x = int(poly[:, 0].mean()) - 4
                y = int(poly[:, 1].min()) - 4
                cv2.putText(img, s.branch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, s.branch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def mask_alpha(t: float, fill_t: float) -> float:
    """Flash envelope: up in 0.12 s from fill - 0.2 s, then decaying to ~0 at fill + 1 s."""
    u = t - (fill_t - MASK_BEFORE_S)
    if u < 0 or u > MASK_BEFORE_S + MASK_AFTER_S:
        return 0.0
    if u < 0.12:
        return 0.6 * u / 0.12
    return 0.6 * float(np.exp(-(u - 0.12) / 0.33))


def draw_masks(img: np.ndarray, st: MatchState, frame: int, t: float) -> None:
    """The scorer's SAM mask, flashing in its colour, at each attributed fill."""
    for e in st.timed:
        team, status = st.who(e)
        if not (e.get("attr_track") and team) or not (e["t"] - MASK_BEFORE_S <= t <= e["t"] + MASK_AFTER_S):
            continue
        m = st.masks.get(f"{e['slot']}@{e['t']:.2f}")
        polys = (m or {}).get("frames", {}).get(str(frame))
        if not polys:
            continue                               # no clean mask this frame: no flash
        a = mask_alpha(t, e["t"])
        col = st.bgr(team)
        guess = status == "guess"
        if guess:                                  # a GUESS: outline only, fading with the flash
            a = 0.0
        pts = [np.asarray(p, np.int32) for p in polys]
        x0 = min(int(p[:, 0].min()) for p in pts)
        x1 = max(int(p[:, 0].max()) for p in pts)
        y0 = min(int(p[:, 1].min()) for p in pts)
        y1 = max(int(p[:, 1].max()) for p in pts)
        x0c, y0c = max(0, x0 - 2), max(0, y0 - 2)
        roi = img[y0c:y1 + 3, x0c:x1 + 3]
        if roi.size and a > 0.01:
            m8 = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(m8, [p - [x0c, y0c] for p in pts], 1)
            sel = m8 > 0
            roi[sel] = (roi[sel] * (1 - a) + np.array(col, float) * a).astype(np.uint8)
        if guess:
            k = mask_alpha(t, e["t"]) / 0.6
            if k < 0.08:
                continue
            over = img.copy()
            cv2.polylines(over, pts, True, (0, 0, 0), 4, cv2.LINE_AA)
            for p in pts:
                dashed_poly(over, p, col, 2, dash=6, gap=5)
            cv2.addWeighted(over, k, img, 1 - k, 0, dst=img)
        else:
            cv2.polylines(img, pts, True, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(img, pts, True, col, 2, cv2.LINE_AA)
        label = f"{team}{'?' if guess else ''} {e['level']}-{e['branch']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = int((x0 + x1) / 2 - tw / 2)
        y = max(th + 4, y0 - 8)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


# ---------------------------------------------------------------- drawing: panel


class ReefDiagram:
    """Top-down REEF cell layout for one alliance, in panel pixels."""

    def __init__(self, st: MatchState, alliance: str, origin=(102, 120), apothem=24, cell=16):
        faces = [f for f in st.faces if f.alliance == alliance]
        c = np.mean([f.center[:2] for f in faces], axis=0)
        self.alliance = alliance
        self.O = np.asarray(origin, float)
        self.cells = {}
        self.labels = {}
        hexpts = []
        for f in faces:
            n = np.array([f.normal[0], -f.normal[1]])       # field +y up on screen
            l = np.array([f.left[0], -f.left[1]])
            half = apothem * np.tan(np.radians(30))
            hexpts += [self.O + n * apothem + l * half, self.O + n * apothem - l * half]
            for letter, side in zip(f.letters, (+1.0, -1.0)):
                for k, lv in enumerate(LEVEL_ORDER):
                    ctr = self.O + n * (apothem + 4 + (k + 0.5) * cell) + l * side * 0.56 * cell
                    h = 0.42 * cell
                    sq = np.array([ctr + n * h + l * h, ctr + n * h - l * h,
                                   ctr - n * h - l * h, ctr - n * h + l * h])
                    self.cells[f"{alliance}_{letter}{lv}"] = sq
                self.labels[letter] = self.O + n * (apothem + 4 + 3 * cell + 8) + l * side * 0.62 * cell
        hexpts = np.array(hexpts)
        ang = np.arctan2(hexpts[:, 1] - self.O[1], hexpts[:, 0] - self.O[0])
        self.hex = hexpts[np.argsort(ang)]
        # Drivers' wall: blue at -x (left on screen), red at +x (right).
        self.wall_left = alliance == "blue"


def draw_panel(img: np.ndarray, st: MatchState, al: str, t: float, diagram: ReefDiagram) -> None:
    x0, y0 = PANEL_POS[al]
    roi = img[y0:y0 + PANEL_H, x0:x0 + PANEL_W]
    dark = np.full_like(roi, (22, 20, 18))
    cv2.addWeighted(roi, 0.22, dark, 0.78, 0, dst=roi)
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    acol = ALLIANCE_RGB[al]
    # Header.
    d.rectangle([0, 0, PANEL_W, 3], fill=acol)
    d.text((10, 6), f"{al.upper()} REEF", font=font(17, bold=True), fill=acol)
    clock = st.periods.clock(t) if t >= st.periods.auto_start - 0.5 else "pre-match"
    if t > st.periods.match_end + rt.MATCH_HOLD_S:
        clock = "final"
    d.text((PANEL_W - 10, 6), clock, font=font(17, bold=True), fill=(255, 255, 255), anchor="ra")
    # REEF diagram: cells in the scorer's colour.
    hexpts = [tuple(p) for p in diagram.hex]
    d.polygon(hexpts, fill=(48, 44, 52), outline=(110, 100, 120))
    wx = 8 if diagram.wall_left else 196
    d.rectangle([wx - 3, 62, wx + 3, 182], fill=acol)
    d.text((wx, 186), "DS", font=font(10, bold=True), fill=acol, anchor="ma")
    for key, sq in diagram.cells.items():
        state = st.state(key, t)
        sol = st.sol[key]
        poly = [tuple(p) for p in sq]
        if state == "full":
            team, status = st.scorer.get(key, (None, "unknown"))
            fill = st.rgb(team)
            if sol["conf_level"] != "high":
                fill = tuple(int(0.6 * c + 0.4 * 60) for c in fill)        # dimmer: not high confidence
            just = sol["fill_t"] is not None and t - sol["fill_t"] <= 1.5
            if status == "guess":                    # hatched: a GUESS of the scorer
                d.polygon(poly, fill=(40, 40, 44), outline=fill)
                q = np.asarray(sq, float)
                for a in (0.2, 0.45, 0.7, 0.95):
                    p0 = q[0] + (q[1] - q[0]) * a
                    p1 = q[3] + (q[2] - q[3]) * a
                    d.line([tuple(p0), tuple(p1)], fill=fill, width=2)
                d.line([tuple(q[0]), tuple(q[3])], fill=fill, width=1)
            else:
                d.polygon(poly, fill=fill, outline=(255, 255, 255) if just else (20, 20, 24))
            if just:
                d.line(poly + [poly[0]], fill=(255, 255, 255), width=2)
            elif key in st.improvements:
                # Subtle emerald border on top-down REEF cells improved by the new masks
                d.line(poly + [poly[0]], fill=IMPROVED_RGB, width=2)
        elif state == "unknown":
            if t >= st.periods.match_end:
                d.polygon(poly, fill=(120, 120, 120), outline=(200, 200, 200))
            else:
                d.polygon(poly, fill=(40, 40, 44), outline=(95, 95, 105))
                cx, cy = np.mean(sq, axis=0)
                d.point([(cx, cy)], fill=(160, 160, 170))
        else:
            d.polygon(poly, fill=(34, 34, 38), outline=(80, 80, 88))
    for letter, p in diagram.labels.items():
        d.text(tuple(p), letter, font=font(10, bold=True), fill=(170, 170, 180), anchor="mm")
    # L1 count in the middle of the hexagon.
    l1 = st.l1.get(al, {})
    shown = st.l1_count(al, t)
    d.text(tuple(diagram.O + [0, -7]), "L1", font=font(10, bold=True), fill=(190, 190, 200), anchor="mm")
    d.text(tuple(diagram.O + [0, 7]), str(shown), font=font(13, bold=True), fill=(255, 255, 255), anchor="mm")
    # Right column: totals.
    xr = 214
    pts = st.points_at(al, t)
    d.text((xr, 28), "CORAL PTS", font=font(11, bold=True), fill=(170, 170, 180))
    d.text((xr, 39), f"{pts}", font=font(26, bold=True), fill=(255, 255, 255))
    w = d.textlength(f"{pts}", font=font(26, bold=True))
    d.text((xr + w + 6, 51), f"/ {st.tba_points[al]} TBA", font=font(13), fill=(170, 170, 180))
    n_timed = sum(1 for e in st.events if e["alliance"] == al and e["t"] is not None and e["level"] != "L1")
    n_all = sum(1 for e in st.events if e["alliance"] == al and e["level"] != "L1")
    l1_note = "L1 count only" if not l1.get("clean") else "L1 timed"
    l1_note = "L1 count" if not l1.get("clean") else "L1 timed"
    d.text((xr, 72), f"{n_timed}/{n_all} timed · {l1_note} · sure at {st.attr_min_conf:.2f}+",
           font=font(10), fill=(150, 150, 160))
    # Key: the three robots (station order) and unknown: CORAL so far as
    # confident+guess (hatched swatch half = guesses) and points.
    past_all = [e for e in st.timed if e["alliance"] == al and e["t"] <= t]
    entries = [(tm, st.rgb(tm)) for tm in st.lineup[al]] + [(None, UNATTR_RGB)]
    for i, (tm, rgb) in enumerate(entries):
        cx = xr + (i % 2) * 113
        cy = 88 + (i // 2) * 17
        d.rectangle([cx, cy + 2, cx + 10, cy + 12], fill=rgb, outline=(20, 20, 24))
        if tm:
            sure = [e for e in past_all if st.who(e) == (tm, "confident")]
            gs = [e for e in past_all if st.who(e) == (tm, "guess")]
            txt = f"{tm:>5} {len(sure)}+{len(gs)} {sum(e['points'] for e in sure + gs):>2}p"
        else:
            unk = [e for e in past_all if st.who(e)[0] is None]
            txt = f"{'?':>5} {len(unk):>2}  {sum(e['points'] for e in unk):>2}p"
        d.text((cx + 15, cy), txt, font=font(12, mono=True), fill=(225, 225, 230) if tm else (170, 170, 175))
    # Ticker: last four placements, newest first, in the scorer's colour.
    past = past_all[-4:][::-1]
    y = 126
    d.line([(xr, y - 3), (PANEL_W - 10, y - 3)], fill=(70, 70, 80))
    for i, e in enumerate(past):
        fresh = t - e["t"] <= 2.0
        tm, status = st.who(e)
        col = st.rgb(tm)
        if (not fresh and i > 0) or status == "guess":
            col = tuple(int(0.7 * c + 0.3 * 60) for c in col)
        conf = "" if e["conf"] is None else f"{e['conf']:.2f}"
        team = (tm + "?" if status == "guess" else tm) if tm else "  ?"
        clk = e["clock"].replace("A ", "A").replace("T ", "")
        f = font(13, bold=fresh, mono=True)
        imp = st.improvements.get(e["slot"])
        if imp is not None:
            d.text((xr, y), "+", font=font(13, bold=True, mono=True), fill=IMPROVED_RGB)
            d.text((xr + 10, y), f"{clk:>5} {team:>5} {e['level']}-{e['branch']} {conf}", font=f, fill=col)
        else:
            d.text((xr, y), f"{clk:>5} {team:>6} {e['level']}-{e['branch']} {conf}", font=f, fill=col)
        y += 20
    if not past:
        d.text((xr, y), "no CORAL yet", font=font(12), fill=(120, 120, 130))
    roi[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_improvement_banner(img: np.ndarray, st: MatchState, t: float) -> None:
    """When comparing against a previous run (--compare), draw a crisp emerald
    callout below the top scoreboard whenever an improved event fires, and a
    compact running summary pill between callouts."""
    if not st.improvements or st.compare_summary is None:
        return
    # Active callout: most recent improved event within IMPROVED_CALLOUT_S.
    active = [imp for imp in st.improvements.values()
              if 0.0 <= t - imp["t"] <= IMPROVED_CALLOUT_S]
    active.sort(key=lambda x: x["t"], reverse=True)
    seen_so_far = sum(1 for imp in st.improvements.values() if t >= imp["t"])
    cs = st.compare_summary
    W_img = img.shape[1]

    if active:
        imp = active[0]
        f1 = font(16, bold=True)
        f2 = font(14, mono=True)
        w1 = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(imp["headline"], font=f1)
        w2 = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(imp["detail"], font=f2)
        bw = int(min(W_img - 920, max(w1, w2) + 34))
        bh = 56
        x0 = (W_img - bw) // 2
        y0 = 132
        roi = img[y0:y0 + bh, x0:x0 + bw]
        dark = np.full_like(roi, (18, 28, 20))
        cv2.addWeighted(roi, 0.16, dark, 0.84, 0, dst=roi)
        pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.rectangle([0, 0, bw - 1, bh - 1], outline=IMPROVED_RGB, width=2)
        d.rectangle([0, 0, 5, bh - 1], fill=IMPROVED_RGB)
        d.text((16, 6), imp["headline"], font=f1, fill=IMPROVED_RGB)
        d.text((16, 30), imp["detail"], font=f2, fill=(240, 245, 240))
        roi[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    else:
        txt = (f"NEW MASKS vs PREV  |  +{seen_so_far}/{cs['total']} improved so far  |  "
               f"HIGH {cs['old_high']}->{cs['new_high']}  NONE {cs['old_none']}->{cs['new_none']}  "
               f"PINNED {cs['old_pinned']}->{cs['new_pinned']}")
        f0 = font(12, bold=True, mono=True)
        tw = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(txt, font=f0)
        bw = int(min(W_img - 920, tw + 24))
        bh = 26
        x0 = (W_img - bw) // 2
        y0 = 132
        roi = img[y0:y0 + bh, x0:x0 + bw]
        dark = np.full_like(roi, (20, 24, 22))
        cv2.addWeighted(roi, 0.25, dark, 0.75, 0, dst=roi)
        pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.rectangle([0, 0, bw - 1, bh - 1], outline=(70, 145, 90), width=1)
        d.text((12, 5), txt, font=f0, fill=(175, 235, 190))
        roi[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- video


def draw_frame(img: np.ndarray, st: MatchState, f: int, diagrams: dict) -> None:
    t = f / FPS
    draw_views(img, st, f, t)
    draw_masks(img, st, f, t)
    for al in ("blue", "red"):
        draw_panel(img, st, al, t, diagrams[al])
    draw_improvement_banner(img, st, t)


def render(match: str, out: Path, start_s: float = None, end_s: float = None,
           st: MatchState = None) -> dict:
    cv2.setNumThreads(2)
    st = st or MatchState(match)
    p = st.periods
    t0 = max(0.0, p.auto_start - 6.0) if start_s is None else start_s
    t1 = p.match_end + 6.0 if end_s is None else end_s
    cap = cv2.VideoCapture(str(E.video_path(match)))
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", "30000/1001", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    diagrams = {al: ReefDiagram(st, al) for al in ("blue", "red")}
    tic = time.time()
    n = 0
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        draw_frame(img, st, f, diagrams)
        ff.stdin.write(img.tobytes())
        n += 1
        if n % 1000 == 0:
            print(f"  {match}: {n}/{f1 - f0} frames, {n / (time.time() - tic):.0f} fps", flush=True)
    cap.release()
    ff.stdin.close()
    ff.wait()
    return {"frames": n, "seconds": round(time.time() - tic, 1), "out": str(out)}


# ---------------------------------------------------------------- contact sheet


def _grab(cap, frame: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, im = cap.read()
    return im if ok else None


def _crop(img, cx, cy, half, size=240):
    H, W = img.shape[:2]
    x0, y0 = int(cx - half), int(cy - half)
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    c = pad[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC)


def pick_sheet_events(st: MatchState, n_hi: int = 6, n_lo: int = 6) -> list:
    timed = [e for e in st.timed if e["conf"] is not None]
    hi = sorted([e for e in timed if e["conf_level"] == "high"], key=lambda e: -e["conf"])
    lo = sorted([e for e in timed if e["conf_level"] != "high"], key=lambda e: e["conf"])
    # Spread the confident picks over the match.
    hi_pick = []
    for e in sorted(hi, key=lambda e: e["t"]):
        if len(hi_pick) < n_hi and all(abs(e["t"] - h["t"]) > 6 for h in hi_pick):
            hi_pick.append(e)
    for e in hi:
        if len(hi_pick) < n_hi and e not in hi_pick:
            hi_pick.append(e)
    lo_pick = lo[:n_lo]
    extra = [e for e in hi if e not in hi_pick][: max(0, n_lo - len(lo_pick))]
    return [("HIGH", e) for e in sorted(hi_pick, key=lambda e: e["t"])] + \
           [("LOW", e) for e in lo_pick] + [("HIGH", e) for e in extra]


def best_camera(st: MatchState, e) -> tuple:
    """(layout key, geometry) of the camera with the most weight on the slot
    around the fill time (for back-face slots: the most usable pixels)."""
    i = st.slot_idx[e["slot"]]
    k0, k1 = st.sample_at(int((e["t"] - 3) * FPS)), st.sample_at(int((e["t"] + 3) * FPS))
    lay = int(st.layout[st.sample_at(int(e["t"] * FPS))])
    back = st.post.get("back") or {}
    best = None
    for c in E.CAMERAS:
        key = ("std", c) if (lay == 0 or c == "main") else ("eg", c)
        g = next((g for g in st.geo.get(key, ()) if g.idx == i), None)
        if g is not None:
            w = float(np.median(st.post["weights"][c][k0:k1 + 1, i])) if k1 >= k0 else 0.0
        else:
            g = next((g for g in st.back_geo.get(key, ()) if g.idx == i), None)
            if g is None:
                continue
            w = float(np.median(back["usable"][c][k0:k1 + 1, i])) / 1000.0 if back else 0.0
        if best is None or w > best[0]:
            best = (w, key, g)
    return (best[1], best[2]) if best else (None, None)


def mask_on(img, st: MatchState, e, frame: int) -> bool:
    """Draw the scorer's cached mask (nearest masked frame within 0.3 s) on a copy-in-place."""
    team, status = st.who(e)
    m = st.masks.get(f"{e['slot']}@{e['t']:.2f}") if (e.get("attr_track") and team) else None
    frames = {int(k): v for k, v in (m or {}).get("frames", {}).items()}
    if not frames:
        return False
    f = min(frames, key=lambda k: abs(k - frame))
    if abs(f - frame) > 0.3 * FPS:
        return False
    col = st.bgr(team)
    pts = [np.asarray(p, np.int32) for p in frames[f]]
    if status == "guess":
        cv2.polylines(img, pts, True, (0, 0, 0), 4, cv2.LINE_AA)
        for p in pts:
            dashed_poly(img, p, col, 2, dash=6, gap=5)
    else:
        over = img.copy()
        cv2.fillPoly(over, pts, col)
        cv2.addWeighted(over, 0.45, img, 0.55, 0, dst=img)
        cv2.polylines(img, pts, True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(img, pts, True, col, 2, cv2.LINE_AA)
    y0 = min(int(p[:, 1].min()) for p in pts)
    x0 = min(int(p[:, 0].min()) for p in pts)
    lab = f"{team}{'?' if status == 'guess' else ''}"
    cv2.putText(img, lab, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, lab, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return True


def event_tile(st: MatchState, cap, tag: str, e: dict, S: int = 240):
    key, g = best_camera(st, e)
    f = int(round(e["t"] * FPS))
    before = _grab(cap, f - int(1.5 * FPS))
    after = _grab(cap, f + int(1.0 * FPS))
    at = _grab(cap, f + int(0.1 * FPS))
    if before is None or after is None or at is None:
        return None
    crops = []
    if key is not None:
        v = st.viewobj[key]
        poly = g.poly + v.origin
        cx, cy = poly.mean(axis=0)
        half = int(max(45, 2.2 * max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))))
        back = any(gg is g for gg in st.back_geo.get(key, ()))
        for im, lbl in ((before, "-1.5 s"), (after, "+1.0 s")):
            im = im.copy()
            pi = np.round(poly).astype(np.int32)
            if back:
                dashed_poly(im, pi, (0, 230, 255), 1, dash=4, gap=3)
            else:
                cv2.polylines(im, [pi], True, (0, 230, 255), 1, cv2.LINE_AA)
            c = _crop(im, cx, cy, half, S)
            name = v.name + (" (back)" if back else "")
            cv2.putText(c, f"{lbl} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(c, f"{lbl} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            crops.append(c)
    else:
        crops += [np.zeros((S, S, 3), np.uint8)] * 2
    # Main view at the fill: the scorer's SAM mask; other robots of the alliance labelled.
    main = st.views["main"]
    face = st.face_by[(e["alliance"], e["branch"])]
    uvc, _ = main.project(np.array([[face.center[0] + face.normal[0] * 0.6,
                                     face.center[1] + face.normal[1] * 0.6, 0.6]]))
    im = at.copy()
    if st.tracks is not None:
        for tid, al, team, xy in st.tracks.at(float(f)):
            if al != e["alliance"] or tid == e.get("attr_track"):
                continue
            uv, ok = main.project(np.array([[xy[0], xy[1], 0.0]]))
            if ok.all():
                p = tuple(np.round(uv[0]).astype(int))
                cv2.putText(im, str(team or tid), p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(im, str(team or tid), p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    had_mask = mask_on(im, st, e, f + int(0.1 * FPS))
    i = st.slot_idx[e["slot"]]
    gm = next((gg for gg in st.geo[("std", "main")] if gg.idx == i), None)
    gb = next((gg for gg in st.back_geo[("std", "main")] if gg.idx == i), None)
    if gm is not None:
        cv2.polylines(im, [np.round(gm.poly).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    elif gb is not None:
        dashed_poly(im, np.round(gb.poly).astype(np.int32), (0, 255, 0), 1, dash=4, gap=3)
    crops.append(_crop(im, uvc[0, 0], uvc[0, 1] - 40, 150, S))
    row = np.hstack(crops)
    bar = np.full((44, row.shape[1], 3), 24, np.uint8)
    col = (90, 220, 90) if tag == "HIGH" else (60, 170, 255)
    conf = "-" if e["conf"] is None else f"{e['conf']:.2f}"
    l1 = f"{tag} {e['slot']}  t={e['t']:.1f}s ({e['clock']})  conf {conf} {e['conf_level']}  {e['note']}"
    tm, status = st.who(e)
    tcol = st.bgr(tm)
    l2 = (f"team {tm}{'?' if status == 'guess' else ''} ({status} {e.get('attr_conf')})  mask {'yes' if had_mask else 'no'}"
          f"  cams {','.join(e['cams'])}")
    cv2.putText(bar, l1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    cv2.rectangle(bar, (6, 27), (16, 37), tcol, -1)
    cv2.putText(bar, l2, (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def _grid(tiles: list, out: Path, cols: int = 2) -> None:
    gap = 8
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * (th + gap) + gap, cols * (tw + gap) + gap, 3), 40, np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = gap + r * (th + gap), gap + c * (tw + gap)
        sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def contact_sheet(match: str, out: Path, st: MatchState = None) -> dict:
    st = st or MatchState(match)
    cap = cv2.VideoCapture(str(E.video_path(match)))
    picks = pick_sheet_events(st)
    tiles = [t for t in (event_tile(st, cap, tag, e) for tag, e in picks) if t is not None]
    cap.release()
    if tiles:
        _grid(tiles, out)
    return {"tiles": len(tiles), "out": str(out), "events": [(tag, e["slot"], e["t"]) for tag, e in picks]}


def back_events(st: MatchState) -> list:
    """Timed events on slots no camera sees head-on (back-face L2/L3)."""
    bm = E.back_masks(st.slots)["fused"]
    keys = {sl.key for sl, b in zip(st.slots, bm) if b}
    return [e for e in st.timed if e["slot"] in keys]


def back_sheet(match: str, out: Path, st: MatchState = None, limit: int = 16) -> dict:
    st = st or MatchState(match)
    evs = back_events(st)
    if len(evs) > limit:
        # Keep every non-high one, then spread the high ones over the match.
        lo = [e for e in evs if e["conf_level"] != "high"]
        hi = [e for e in evs if e["conf_level"] == "high"]
        k = max(0, limit - len(lo))
        hi = [hi[int(i)] for i in np.linspace(0, len(hi) - 1, k)] if k and hi else []
        evs = sorted(lo[:limit] + hi, key=lambda e: e["t"])
    cap = cv2.VideoCapture(str(E.video_path(match)))
    tiles = [t for t in (event_tile(st, cap, "HIGH" if e["conf_level"] == "high" else "LOW", e) for e in evs)
             if t is not None]
    cap.release()
    if tiles:
        _grid(tiles, out)
    return {"tiles": len(tiles), "out": str(out)}


def frames_sheet(match: str, out: Path, st: MatchState = None) -> dict:
    """Four rendered frames at half size: two mask flashes (fill + 0.15 s), a
    late-match frame with many scorers' colours, and one more flash or the
    endgame layout."""
    st = st or MatchState(match)
    diagrams = {al: ReefDiagram(st, al) for al in ("blue", "red")}
    with_mask = [e for e in st.timed if st.who(e)[1] == "confident"
                 and st.masks.get(f"{e['slot']}@{e['t']:.2f}", {}).get("frames")]
    picks = []
    for e in sorted(with_mask, key=lambda e: -len(st.masks[f"{e['slot']}@{e['t']:.2f}"]["frames"])):
        if len(picks) < 3 and all(abs(e["t"] - p) > 10 for p in picks):
            picks.append(e["t"] + 0.15)
    picks = sorted(picks)[:2]
    picks.append(st.periods.match_end - 2.0)
    if with_mask:
        late = [e["t"] + 0.15 for e in with_mask if e["t"] > st.periods.match_end - 25]
        picks.append(late[-1] if late else (with_mask[-1]["t"] + 0.15))
    else:
        picks.append(st.periods.match_end - 10.0)
    cap = cv2.VideoCapture(str(E.video_path(match)))
    tiles = []
    for t in picks:
        f = int(round(t * FPS))
        im = _grab(cap, f)
        if im is None:
            continue
        draw_frame(im, st, f, diagrams)
        tiles.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
    cap.release()
    if tiles:
        _grid(tiles, out)
    return {"tiles": len(tiles), "out": str(out), "times": [round(t, 2) for t in picks]}


def _job(args):
    match, sheet_only, amc, compare = args
    st = MatchState(match, attr_min_conf=amc, compare_path=compare)
    res = {"match": match, "sheet": contact_sheet(match, OUT_DIR / f"{match}_sheet.jpg", st),
           "back_sheet": back_sheet(match, OUT_DIR / f"{match}_back_sheet.jpg", st),
           "frames": frames_sheet(match, OUT_DIR / f"{match}_frames.jpg", st)}
    if not sheet_only:
        res["video"] = render(match, OUT_DIR / f"{match}_reef.mp4", st=st)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sheet-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--start", type=float, default=None, help="render from this video second")
    ap.add_argument("--end", type=float, default=None, help="render to this video second")
    ap.add_argument("--out", default=None, help="single-match video path override")
    ap.add_argument("--compare", default=None,
                    help="previous reef_events JSON to diff against; highlights improved detections in green")
    ap.add_argument("--attr-min-conf", type=float, default=None,
                    help="scorer posterior shown as a confident attribution (below: a GUESS); "
                         "default: the value reef_events used")
    args = ap.parse_args()
    matches = list(E.MATCHES) if args.all else args.matches
    compare = Path(args.compare) if args.compare else None
    if args.start is not None or args.out:
        for m in matches:
            print(render(m, Path(args.out) if args.out else OUT_DIR / f"{m}_reef.mp4", args.start, args.end,
                         st=MatchState(m, attr_min_conf=args.attr_min_conf, compare_path=compare)))
        return
    jobs = [(m, args.sheet_only, args.attr_min_conf, compare) for m in matches]
    if len(jobs) > 1 and args.jobs > 1:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as ex:
            for r in ex.map(_job, jobs):
                print(r)
    else:
        for j in jobs:
            print(_job(j))


if __name__ == "__main__":
    main()
