"""F1 reel, chapters 5 and 6: the match-dependent tracking / identity chapters.

    ch5  bars 17-19  Boxes prompt masks       (BoxesPromptMasks)
    ch6  bars 20-25  Reading bumper numbers   (BumperNumbers)

Both take the loaded match (``sizzle_reel.Ctx``) and their ``reel.json``
``"chapters"`` options; every footage moment has an option and is otherwise
picked from the replay's own data, so another match needs config only.

Everything on screen is the job's own record:
  * mask windows = the replay draw lines that carry a ``mask_poly`` (the frames
    the job really ran SAM for that robot); the mask outline drawn is the x-ray
    cache's SAM mask of the same robot (30 fps), the replay's own when missing;
  * reader bars = ``summary.window_labels_digit_calls`` (S1's probabilities over
    the roster for each of a window's samples), the lock rule =
    ``window_labels.digit_decision`` and its constants;
  * lineup pick = a ``window_lineup`` row of ``match_robot_identity_segment``;
    the card is rebuilt with the stage's own ``pick_anchors`` / ``wide_tile`` /
    ``lineup_card`` (row order is not: the stage shuffles it with a seed).
"""
from __future__ import annotations

import sqlite3

import cv2
import numpy as np

import demo_reel as dr
import f1_chapters as fc
import sizzle_reel as sr

REPO = fc.REPO
W, H = fc.W, fc.H
AREA_H = H - 357                 # footage area (the 2026 composite's main view is 1920x723)
INK = (34, 28, 26)
CYAN = (255, 230, 60)
GREY = (150, 150, 158)
F_T, F_S, F_M, F_R = sr.F_TITLE, sr.F_SEMI, sr.F_MONO, sr.F_SUB


# ---------------------------------------------------------------- shared helpers

class Footage:
    """Main-view frames by replay time at any speed; reopens the decoder on jumps."""

    def __init__(self, ctx):
        self.ctx, self.rd = ctx, None

    def frame(self, c: int) -> np.ndarray:
        rd = self.rd
        if rd is None or (c not in rd.buf and (c < rd.next or c > rd.next + 90)):
            if rd is not None:
                rd.release()
            rd = self.rd = dr.SourceReader(self.ctx.rp.src, c)
        return rd.get(c)[:self.ctx.main_h]

    def at(self, t: float) -> tuple:
        c = int(round(dr.source_position(t, self.ctx.ts, self.ctx.fns)))
        return c, self.frame(c)

    def close(self) -> None:
        if self.rd is not None:
            self.rd.release()
            self.rd = None


ZOOM = (H - 190) / AREA_H        # footage pushed in until it reaches the title strip


def stage(main: np.ndarray, dim: float = 1.0, blur: float = 0.0, zoom: float = 1.0, fx=None) -> tuple:
    """The main view on a dark 1920x1080 frame. ``zoom`` 1 leaves the lower band
    free for graphics; ``ZOOM`` fills down to the title strip, cropping the sides
    around main-view x ``fx``. Returns (frame, to_frame, area height): to_frame
    maps main-view pixels to frame pixels."""
    f = np.full((H, W, 3), fc.BG, np.uint8)
    mh, mw = main.shape[:2]
    s = min(W / mw, AREA_H / mh) * zoom
    ah = min(H - 190, int(round(mh * s)))
    tx = (W - mw * s) / 2 if (fx is None or mw * s <= W) else min(0.0, max(W - mw * s, W / 2 - s * fx))
    view = cv2.warpAffine(main, np.array([[s, 0, tx], [0, s, 0]], np.float32), (W, ah),
                          flags=cv2.INTER_AREA if s < 0.9 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fc.BG)
    if blur > 0:
        view = cv2.GaussianBlur(view, (0, 0), blur)
    if dim < 1.0:
        view = (view.astype(np.float32) * dim).astype(np.uint8)
    f[:ah] = view
    return f, (lambda x, y: (int(tx + x * s), int(y * s))), ah


def card(frame: np.ndarray, x: int, y: int, w: int, h: int, col=(90, 90, 96), alpha: float = 0.86,
         thick: int = 2) -> None:
    x, y = max(0, x), max(0, y)
    roi = frame[y:y + h, x:x + w]
    roi[:] = (roi.astype(np.float32) * (1 - alpha) + np.array(INK, np.float32) * alpha).astype(np.uint8)
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), tuple(int(c) for c in col), thick, cv2.LINE_AA)


def put(frame: np.ndarray, text: str, x: int, y: int, size: int = 22, font: str = F_M, fill=(205, 210, 220),
        opacity: float = 1.0, right: bool = False, centre: bool = False) -> int:
    """Text with its top-left at (x, y) (or right / centre anchored); returns its width."""
    im = fc.txt(text, font, size, fill=tuple(int(c) for c in fill))
    px = x - im.width if right else (x - im.width // 2 if centre else x)
    sr.blend_rgba(frame, im, int(px), int(y), opacity)
    return im.width


def rgb(bgr) -> tuple:
    return tuple(int(c) for c in bgr[::-1])


def paste(frame: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    """Copy ``img`` into ``frame`` at (x, y), clipped to the frame."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 > x0 and y1 > y0:
        frame[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]


def fit(img: np.ndarray, w: int, h: int, interp=cv2.INTER_CUBIC) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=interp)


def tick(frame: np.ndarray, x: int, y: int, size: int, col, ok: bool = True, thick: int = 4) -> None:
    """A check mark (or a dash) in a ``size`` box at (x, y)."""
    if ok:
        pts = np.array([(x, y + size * 0.55), (x + size * 0.38, y + size * 0.9), (x + size, y + size * 0.1)], np.int32)
        cv2.polylines(frame, [pts], False, tuple(int(c) for c in col), thick, cv2.LINE_AA)
    else:
        cv2.line(frame, (x + int(size * 0.15), y + size // 2), (x + int(size * 0.85), y + size // 2),
                 tuple(int(c) for c in col), thick, cv2.LINE_AA)


def main_entries(line: dict) -> list:
    return [e for e in (line or {}).get("main") or [] if e.get("box") is not None and not e.get("ghost")]


def team_alliances(ctx, roster: list) -> dict:
    """team -> "red" / "blue" (a roster team the DB row lost goes to the short alliance)."""
    out = {str(t): a for t, a in (ctx.rp.ctx.roster_alliance or {}).items()}
    for t in roster:
        if t not in out:
            n_red = sum(1 for a in out.values() if a == "red")
            out[t] = "blue" if n_red >= 3 else "red"
    return out


# ---------------------------------------------------------------- chapter 5

def mask_runs(ctx) -> list:
    """[(slot, t_on, t_off)]: the stretches of the replay whose draw lines carry a
    mask for a slot, i.e. when the job had SAM running on that robot."""
    runs, live = [], {}
    for i, line in enumerate(ctx.rp.lines):
        on = {e["slot"] for e in main_entries(line) if e.get("mask_poly")}
        for s in [s for s in live if s not in on]:
            runs.append((s, live.pop(s), ctx.ts[i]))
        for s in on:
            live.setdefault(s, ctx.ts[i])
    runs += [(s, t0, ctx.ts[-1]) for s, t0 in live.items()]
    return sorted(runs, key=lambda r: r[1])


def mask_share(ctx) -> tuple:
    """(robot-frames with a mask, robot-frames) over the whole replay."""
    tot = m = 0
    for line in ctx.rp.lines:
        for e in main_entries(line):
            tot += 1
            m += e.get("mask_poly") is not None
    return m, tot


def selective_stats(replay_id: str):
    """The job's own selective-propagation summary for the main view, read from its
    log line ``[selective] view=main: frames= windows= sam_frames= outcomes={...}
    renames=``; None when the job's log is not on this machine."""
    import ast
    import re
    for d in (REPO / ".worktrees" / "main-server" / "web" / "logs", REPO / "web" / "logs"):
        for log in sorted(d.glob(f"*_{replay_id}.log")):
            for ln in log.read_text(errors="replace").splitlines():
                m = re.search(r"\[selective\] view=main: frames=(\d+) windows=(\d+) sam_frames=(\d+).*?"
                              r"outcomes=(\{[^}]*\}) renames=(\d+)", ln)
                if m:
                    oc = ast.literal_eval(m.group(4))
                    return {"frames": int(m.group(1)), "windows": int(m.group(2)), "sam_frames": int(m.group(3)),
                            "outcomes": oc, "swaps": int(oc.get("swap", 0)), "renames": int(m.group(5))}
    return None


class BoxesPromptMasks:
    """Bars 17-19. Bar 1: the tracker's boxes only, two robots closing in. Bar 2:
    the job's real SAM window opens on the downbeat, the mask blooms inside its
    box. Bar 3: the window closes on the downbeat, the mask drops away, and a
    strip of the whole match shows the few slices where a window's mask was kept
    (SAM itself runs in every window, see ``selective_stats``).

    opts: ``t_open`` / ``t_close`` (replay s of the window; default: the 0.8-3 s
    mask run inside the x-ray cache that opens nearest another robot)."""

    needs_ctx = True

    def __init__(self, ctx, opts: dict):
        self.ctx = ctx
        self.runs = mask_runs(ctx)
        keys = ctx.xray.keys
        tx0, tx1 = (float(np.interp(k, ctx.fns, ctx.ts)) for k in (keys[0], keys[-1]))
        self.slot = None
        if "t_open" in opts:
            self.t_open = float(opts["t_open"])
            self.t_close = float(opts.get("t_close", self.t_open + 1.2))
            self.slot = next((s for s, a, b in self.runs if a - 0.15 <= self.t_open < b), None)
        else:
            best = None
            for slot, a, b in self.runs:
                if not (0.8 <= b - a <= 3.0 and a - 1.6 >= tx0 and b + 1.6 <= tx1):
                    continue
                d = self._nearest_other(slot, a)
                if d is not None and (best is None or d < best[0]):
                    best = (d, a, b, slot)
            if best is None:
                raise SystemExit("ch5: no SAM mask window inside the x-ray cache; set chapters.ch5.t_open/t_close")
            _, self.t_open, self.t_close, self.slot = best
        self.m, self.tot = mask_share(ctx)
        self.sel = selective_stats(sr.REPLAY)
        # the push-in is centred on the robot the window opens on
        self.fx = None
        i = int(np.searchsorted(ctx.ts, self.t_open + 1e-6))
        for e in main_entries(ctx.rp.lines[min(i, len(ctx.rp.lines) - 1)]):
            if e["slot"] == self.slot:
                self.fx = (e["box"][0] + e["box"][2]) / 2
        print(f"[ch5] window replay t {self.t_open:.1f}..{self.t_close:.1f}; masks on {self.m} of "
              f"{self.tot} robot-frames; {len(self.runs)} mask runs; job log: {self.sel}", flush=True)

    def _nearest_other(self, slot: str, t: float):
        """Smallest centre distance (px) from ``slot`` to another robot in the 0.4 s after t."""
        best = None
        for i, ti in enumerate(self.ctx.ts):
            if not (t - 1e-6 <= ti <= t + 0.4):
                continue
            es = main_entries(self.ctx.rp.lines[i])
            me = next((e for e in es if e["slot"] == slot), None)
            if me is None:
                continue
            c = np.array([(me["box"][0] + me["box"][2]) / 2, (me["box"][1] + me["box"][3]) / 2])
            for e in es:
                if e is me:
                    continue
                d = float(np.hypot(*(np.array([(e["box"][0] + e["box"][2]) / 2, (e["box"][1] + e["box"][3]) / 2]) - c)))
                best = d if best is None else min(best, d)
        return best

    def _state(self, slot: str, t: float, speed: float) -> tuple:
        """(bloom 0..1, opacity 0..1) of the slot's mask at replay time t."""
        g = a = 0.0
        for s, t_on, t_off in self.runs:
            if s != slot:
                continue
            if t_on <= t < t_off:
                g, a = max(g, sr.ease((t - t_on) / speed / 0.30)), 1.0
            elif t >= t_off and (t - t_off) / speed < 0.40:
                g, a = 1.0, max(a, 1.0 - sr.ease((t - t_off) / speed / 0.40))
        return g, a

    def _strip(self, f: np.ndarray, t: float, reveal: float) -> None:
        """Whole match, one row per tracker slot: grey = tracked, cyan = SAM mask on."""
        ctx = self.ctx
        slots = sorted({e["slot"] for line in ctx.rp.lines for e in main_entries(line)})
        x0, x1, y0 = 56, W - 56, AREA_H + 46
        rh, gap = 14, 8
        T0, T1 = ctx.ts[0], ctx.ts[-1]
        X = lambda tt: int(x0 + (x1 - x0) * (tt - T0) / max(1e-6, T1 - T0))      # noqa: E731
        xr = int(x0 + (x1 - x0) * reveal)
        glow = np.zeros_like(f)
        w0 = put(f, "THE WHOLE MATCH, ONE ROW PER ROBOT", x0, AREA_H + 8, 20, F_M, fill=(150, 155, 170), opacity=reveal)
        cv2.rectangle(glow, (x0 + w0 + 30, AREA_H + 16), (x0 + w0 + 62, AREA_H + 30), CYAN, -1)
        put(f, "MASK OVERRULED THE BOXES", x0 + w0 + 76, AREA_H + 8, 20, F_M, fill=rgb(CYAN), opacity=reveal)
        for j, slot in enumerate(slots):
            y = y0 + j * (rh + gap)
            seg = None
            for i, line in enumerate(ctx.rp.lines):
                on = any(e["slot"] == slot for e in main_entries(line))
                if on and seg is None:
                    seg = ctx.ts[i]
                if seg is not None and (not on or i == len(ctx.rp.lines) - 1):
                    a, b = X(seg), min(X(ctx.ts[i]), xr)
                    if b > a:
                        cv2.rectangle(f, (a, y), (b, y + rh), (62, 58, 60), -1)
                    seg = None
            for s, t_on, t_off in self.runs:
                if s == slot:
                    a, b = X(t_on), min(max(X(t_off), X(t_on) + 3), xr)
                    if b > a:
                        cv2.rectangle(glow, (a, y - 2), (b, y + rh + 2), CYAN, -1)
        sr.glow_add(f, glow, sigma=5, gain=0.9)
        px = X(t)
        if px <= xr:
            cv2.line(f, (px, y0 - 6), (px, y0 + len(slots) * (rh + gap) - gap + 6), (255, 255, 255), 2, cv2.LINE_AA)

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx = self.ctx
        want = set(every) if every is not None else None
        speed = min(1.0, max(0.25, (self.t_close - self.t_open) / bar_s))
        beat = bar_s / 4.0
        foot = Footage(ctx)
        try:
            for k in range(n):
                if want is not None and k not in want:
                    continue
                tl = k / fps
                t = self.t_open + (tl - bar_s) * speed
                c, main = foot.at(t)
                main = main.copy()
                line, rows = ctx.line_at(c)
                layer = ctx.xray.at(c) or {}
                xmask = {m.get("slot"): m["poly"] for m in layer.get("masks") or [] if m.get("poly")}
                es = main_entries(line)
                # masks first (under the boxes)
                masked = {}
                for e in es:
                    g, a = self._state(e["slot"], t, speed)
                    poly = xmask.get(e["slot"]) or e.get("mask_poly")
                    if a <= 0 or not poly:
                        continue
                    p = np.asarray(poly, np.float32)
                    cen = p.mean(axis=0)
                    p = (cen + (p - cen) * (0.25 + 0.75 * g)).astype(np.int32)
                    col = sr.ALLY.get(ctx.alliance_of(e, rows), (200, 200, 200))
                    ov = main.copy()
                    cv2.fillPoly(ov, [p], col)
                    cv2.addWeighted(ov, 0.5 * a * g, main, 1 - 0.5 * a * g, 0, main)
                    edge = np.zeros_like(main)
                    cv2.polylines(edge, [p], True, tuple(min(255, int(v * 0.45 + 150)) for v in col), 2, cv2.LINE_AA)
                    sr.glow_add(main, (edge.astype(np.float32) * a).astype(np.uint8), sigma=4, gain=1.0 + 1.2 * (1 - g))
                    masked[e["slot"]] = (col, a, g)
                # the tracker's boxes: what prompts the mask
                for e in es:
                    x1, y1, x2, y2 = map(int, e["box"])
                    if e["slot"] in masked:
                        col, a, g = masked[e["slot"]]
                        if g < 1.0:                      # the prompt: the box flashes as the window opens
                            fl = main.copy()
                            cv2.rectangle(fl, (x1, y1), (x2, y2), (255, 255, 255), -1)
                            cv2.addWeighted(fl, 0.45 * (1 - g), main, 1 - 0.45 * (1 - g), 0, main)
                        cv2.rectangle(main, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                        sr.corner_brackets(main, (x1, y1, x2, y2), (255, 255, 255), 3)
                        if a > 0.5:
                            sr.chip(main, "SAM mask", x1, y1 - 4, col, size=22, fpath=F_T)
                    else:
                        cv2.rectangle(main, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
                        sr.corner_brackets(main, (x1, y1, x2, y2), (255, 255, 255), 3)
                        conf = (rows.get(e["slot"]) or {}).get("det_conf")
                        if conf is not None:
                            sr.chip(main, f"robot {conf:.2f}", x1, y1 - 3, (60, 60, 60), size=17)
                bar = int(tl / bar_s + 1e-6)
                z = 1.0                                  # one framing for the whole chapter: no zoom moves (Nick, Dec 6)
                f, _, _ = stage(main, zoom=z, fx=self.fx)
                value = label = None
                if bar == 1:
                    value, label = f"{self.t_close - self.t_open:.1f} s", "SAM window, one robot"
                elif bar >= 2:
                    tb = tl - 2 * bar_s
                    self._strip(f, t, sr.ease_io((tb - 0.3) / (1.5 * beat)))
                    if self.sel:                     # the job's own numbers, from its log
                        value = f"{self.sel['windows']}"
                        label = (f"SAM windows this match, {self.sel['swaps']} caught a robot swap"
                                 if self.sel["swaps"] else "SAM windows this match")
                    else:
                        value = f"{100.0 * self.m / max(1, self.tot):.1f}%"
                        label = "of robot-frames where the mask overruled the boxes"
                f = fc.settle(f, tl - min(bar, 1) * bar_s)        # the cut in, and the window opening
                fc.chapter_tag(f, 5, "Boxes prompt masks", accent=(255, 200, 90), t=tl)
                if value is not None:
                    fc.counter(f, value, label)
                yield k, f
        finally:
            foot.close()


# ---------------------------------------------------------------- chapter 6

def stage_windows(ctx, n_expected) -> list:
    """The window-label stage's windows, rebuilt from the replay frames with the
    stage's own ``build_windows`` (the frame rate that reproduces its count)."""
    from web.field import window_labels as wl
    d = np.diff(ctx.fns) / np.maximum(1e-6, np.diff(ctx.ts))
    cands = [float(round(float(np.median(d)))), 60.0, 59.94, 30.0, 29.97, float(ctx.vid_fps)]
    first = None
    for fps in cands:
        ws = wl.build_windows(ctx.rp.frames, fps)
        first = first or ws
        if n_expected and len(ws) == int(n_expected):
            return ws
    return first or []


class BumperNumbers:
    """Bars 20-25 (20-23 are the track's hits, 24 the lift).
      20  a bumper crop pops out of the frame
      21  the woven frame unzips into its two fields, they align and merge
      22  the digit reader over the lineup's teams, one sample of the window per beat
      23  enough agreeing reads: the number locks onto the robot
      24  every name the job gave, on the robots, full speed
      25  no number readable: the judge picks the robot from the lineup card

    opts: ``window`` (stage window id of the hero read), ``t_names`` (replay s for
    bar 24), ``lineup_window`` (stage window id for bar 25), ``judge`` (name shown
    for the lineup judge)."""

    needs_ctx = True

    def __init__(self, ctx, opts: dict):
        from web.field import window_labels as wl
        self.wl = wl
        self.ctx, self.opts = ctx, opts
        rp = ctx.rp
        dc = rp.summary.get("window_labels_digit_calls") or {}
        self.calls = dc.get("calls") or {}
        self.roster = [str(t) for t in dc.get("roster") or []]
        self.stats = rp.summary.get("window_labels") or {}
        self.windows = stage_windows(ctx, self.stats.get("windows"))
        self.by_wid = {w.wid: w for w in self.windows}
        self.ally = team_alliances(ctx, self.roster)
        self.digit = {}
        for w in self.windows:
            d = wl.digit_decision(self.calls.get(str(w.wid)) or [], self.roster)
            if d:
                self.digit[w.wid] = d
        self.deint = bool(ctx.reads_deint)
        self.hero = self._pick_hero(opts.get("window"))
        self._judge = False          # built on first use
        self._names_t = None
        print(f"[ch6] hero window {self.hero['wid']} slot {self.hero['slot']} -> {self.hero['team']} "
              f"({self.hero['p']:.4f}); samples {[(s['f'], s['top'], round(s['p'], 3)) for s in self.hero['samples']]}; "
              f"hero sample {self.hero['k']}", flush=True)

    # -- data -----------------------------------------------------------------
    def _bumper(self, i: int, slot: str):
        """The cached bumper read sitting on ``slot``'s box at replay frame index i."""
        f = self.ctx.fns[i]
        e = next((e for e in main_entries(self.ctx.rp.lines[i]) if e["slot"] == slot), None)
        if e is None:
            return None
        x1, y1, x2, y2 = e["box"]
        best = None
        for b in self.ctx.reads.get(f) or []:
            cx, cy = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
            if x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 30 and (best is None or b["conf"] > best["conf"]):
                best = b
        return best

    def _samples(self, w) -> list:
        out = []
        calls = self.calls.get(str(w.wid)) or []
        for j, i in enumerate(w.samples):
            call = calls[j] if j < len(calls) else None
            top = max(call, key=call.get) if call else None
            out.append({"i": i, "f": self.ctx.fns[i], "t": self.ctx.ts[i], "call": call, "top": top,
                        "p": float(call[top]) if call else 0.0, "b": self._bumper(i, w.slot)})
        return out

    def _pick_hero(self, wid) -> dict:
        """The window whose reads the chapter shows: named by digits, inside the read
        cache, its cached bumper crops the ones the stage read (same team named), big
        crops first. Strict first (3+ agreeing reads, every sample matched), then looser."""
        lo, hi = (min(self.ctx.reads), max(self.ctx.reads)) if self.ctx.reads else (0, -1)

        def area(s):
            return 0.0 if s["b"] is None else float((s["b"]["pad"][2] - s["b"]["pad"][0]) * (s["b"]["pad"][3] - s["b"]["pad"][1]))

        best = None
        for need, every in ((3, True), (2, True), (2, False)):
            for w in self.windows:
                if wid is not None and w.wid != int(wid):
                    continue
                d = self.digit.get(w.wid)
                if d is None or self.ctx.fns[w.idx[0]] < lo or self.ctx.fns[w.idx[-1]] > hi:
                    continue
                ss = self._samples(w)
                ok = [s for s in ss if s["b"] is not None and s["call"] is not None
                      and ((s["top"] == d[0]) == (s["b"].get("team") == d[0]))]
                agree = [s for s in ok if s["top"] == d[0]]
                if len(agree) < need or (every and len(ok) < len(ss)):
                    continue
                score = sum(np.sqrt(area(s)) for s in agree) * (1.25 if any(0.5 < s["p"] < 0.9 for s in agree) else 1.0)
                if best is None or score > best[0]:
                    k = max(range(len(ss)), key=lambda j: (ss[j]["top"] == d[0]) * ss[j]["p"] * np.sqrt(area(ss[j])))
                    best = (score, {"wid": w.wid, "slot": w.slot, "team": d[0], "p": float(d[1]), "samples": ss, "k": k})
            if best is not None:
                break
        if best is None:
            raise SystemExit("ch6: no digit-named window with cached bumper crops; set chapters.ch6.window")
        hero = best[1]
        foot = Footage(self.ctx)
        try:
            for s in hero["samples"]:
                s["raw"], s["de"] = self._crops(foot, s)
        finally:
            foot.close()
        return hero

    def _crops(self, foot: Footage, s: dict) -> tuple:
        """(the padded bumper crop as broadcast, the crop as the reader saw it)."""
        if s["b"] is None:
            return None, None
        x0, y0, x1, y1 = s["b"]["pad"]
        raw = foot.frame(s["f"])[y0:y1, x0:x1].copy()
        de = raw
        if self.deint:
            from web.bumper_register import deinterlace_crop
            de = deinterlace_crop(raw.copy())
        return raw, de

    def _col(self, team) -> tuple:
        return sr.ALLY.get(self.ally.get(str(team)), (170, 170, 170))

    def _names_time(self, bar_s: float) -> float:
        """Start of the ``bar_s`` stretch (inside the read cache) with the most robots named."""
        if "t_names" in self.opts:
            return float(self.opts["t_names"])
        if self._names_t is None:
            ctx = self.ctx
            lo, hi = (min(ctx.reads), max(ctx.reads)) if ctx.reads else (ctx.fns[0], ctx.fns[-1])
            cnt = []
            for i, line in enumerate(ctx.rp.lines):
                rows = {r.get("slot"): r for r in ctx.rp.frames[i].get("robots") or []}
                cnt.append(len({ctx.team_of(e["slot"], rows) for e in main_entries(line)} - {None}))
            cnt = np.array(cnt, float)
            n = max(1, int(round(bar_s / float(np.median(np.diff(ctx.ts))))))
            c = np.concatenate([[0.0], np.cumsum(cnt)])
            best, bi = -1.0, 0
            for i in range(len(cnt) - n):
                if ctx.fns[i] < lo or ctx.fns[i + n] > hi:
                    continue
                m = (c[i + n] - c[i]) / n
                if m > best + 1e-9:
                    best, bi = m, i
            self._names_t = ctx.ts[bi]
            self._names_peak = int(cnt[bi:bi + n].max())
            print(f"[ch6] names stretch from replay t {self._names_t:.1f}: mean {best:.2f} named, "
                  f"peak {self._names_peak}", flush=True)
        return self._names_t

    def _segments(self) -> list:
        db = sqlite3.connect(str(REPO / "frc_scorer.db"))
        try:
            return db.execute(
                "select slot_label, start_frame, end_frame, team_number, score, source "
                "from match_robot_identity_segment where job_id=? order by start_frame",
                (self.ctx.rp.row["id"],)).fetchall()
        finally:
            db.close()

    def _tile(self, foot: Footage, i: int, slot: str):
        """The stage's wide tile of ``slot`` at replay frame index i."""
        from web.field import window_crops as crops
        r = next((r for r in self.ctx.rp.frames[i].get("robots") or [] if r.get("slot") == slot), None)
        if r is None or not r.get("field_pos"):
            return None
        gco = float((self.ctx.rp.summary.get("config") or {}).get("ground_center_offset_m") or 0.0)
        tg = crops.target(self.ctx.cal, r["field_pos"], gco)
        if tg is None:
            return None
        tile, _, _ = crops.wide_tile(foot.frame(self.ctx.fns[i]), tg[0], tg[1], tg[2],
                                     deinterlace=bool(self.stats.get("tiles_deinterlaced")))
        return tile

    def judge(self):
        """The lineup beat's data, or None when this job named nothing by lineup."""
        if self._judge is not False:
            return self._judge
        wl, ctx = self.wl, self.ctx
        segs = [s for s in self._segments() if s[5] == "window_lineup" and s[3]]
        pick = None
        for slot, f0, f1, team, score, _ in segs:
            for w in self.windows:
                a, b = ctx.fns[w.idx[0]], ctx.fns[w.idx[-1]]
                if w.slot != slot or w.wid in self.digit or b < f0 or a > f1:
                    continue
                if "lineup_window" in self.opts and w.wid != int(self.opts["lineup_window"]):
                    continue
                key = (float(score or 0), len(w.samples), b - a)
                if pick is None or key > pick[0]:
                    pick = (key, w, str(team), float(score or 0))
        if pick is None:
            self._judge = None
            return None
        _, w, team, p = pick
        start_s = {x.wid: ctx.fns[x.idx[0]] / 60.0 for x in self.windows}
        anchors = wl.pick_anchors(self.digit, start_s)
        foot = Footage(ctx)
        try:
            query = [t for t in (self._tile(foot, i, w.slot) for i in w.samples) if t is not None]
            rows = []
            for tm in self.roster:
                tiles = []
                for wid in sorted(anchors.get(tm) or []):
                    aw = self.by_wid[wid]
                    calls = self.calls.get(str(wid)) or []
                    j = max(range(len(aw.samples)),
                            key=lambda j: float((calls[j] or {}).get(tm, 0.0)) if j < len(calls) else 0.0)
                    tile = self._tile(foot, aw.samples[j], aw.slot)
                    if tile is not None:
                        tiles.append(tile)
                if tiles:
                    rows.append((tm, tiles))
        finally:
            foot.close()
        if team not in [r[0] for r in rows] or not query:
            self._judge = None
            return None
        local = float(self.stats.get("cost_cents") or 0.0) == 0.0 and int(self.stats.get("requests") or 0) > 0
        name = self.opts.get("judge") or ("the Gemma 4 judge" if local else "the judge")
        self._judge = {"w": w, "team": team, "p": p, "query": query, "rows": rows, "name": name,
                       "t": ctx.ts[w.samples[len(w.samples) // 2]]}
        print(f"[ch6] lineup beat: window {w.wid} slot {w.slot} -> {team} p {p:.2f}; card rows "
              f"{[(t, len(x)) for t, x in rows]}; judge shown as '{name}'", flush=True)
        return self._judge

    # -- drawing ----------------------------------------------------------------
    def _hero_box(self, c: int, line: dict):
        """(robot entry, its bumper read) at source frame c."""
        e = next((e for e in main_entries(line) if e["slot"] == self.hero["slot"]), None)
        if e is None:
            return None, None
        x1, y1, x2, y2 = e["box"]
        best = None
        for b in self.ctx.reads.get(c) or self.ctx.reads.get(c - 1) or []:
            cx, cy = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
            if x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 30 and (best is None or b["conf"] > best["conf"]):
                best = b
        return e, best

    def _bar_pop(self, foot: Footage, tb: float, beat: float) -> tuple:
        """Bar 20: the bumper boxes on the frame, the hero's crop flies out."""
        ctx, s = self.ctx, self.hero["samples"][self.hero["k"]]
        col = self._col(self.hero["team"])
        c, main = foot.at(s["t"] + 0.3 * tb)
        main = main.copy()
        line, _ = ctx.line_at(c)
        _, hb = self._hero_box(c, line)
        for b in ctx.reads.get(c) or ctx.reads.get(c - 1) or []:
            x1, y1, x2, y2 = map(int, b["box"])
            cv2.rectangle(main, (x1, y1), (x2, y2), (190, 190, 196), 1, cv2.LINE_AA)
        box = (hb or s["b"])["box"]
        x1, y1, x2, y2 = map(int, box)
        ov = main.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), col, -1)
        cv2.addWeighted(ov, 0.25, main, 0.75, 0, main)
        cv2.rectangle(main, (x1, y1), (x2, y2), col, 3, cv2.LINE_AA)
        f, P, ah = stage(main, dim=1.0 - 0.45 * sr.ease(tb / 0.3), zoom=ZOOM, fx=(box[0] + box[2]) / 2)
        # the crop: from its place in the frame out to a big card on the other half
        raw = s["raw"]
        ch, cw = raw.shape[:2]
        S = min(760 / cw, 380 / ch)
        g = sr.ease(tb / 0.26)
        px0, py0 = P(s["b"]["pad"][0], s["b"]["pad"][1])
        bxp, byp = P((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        left = bxp > W / 2                       # the card takes the half the bumper is not in
        tx = (W * 0.27 if left else W * 0.73) - cw * S / 2
        ty = (ah - ch * S) / 2
        sc = ZOOM + (S - ZOOM) * g
        x, y = int(px0 + (tx - px0) * g), int(py0 + (ty - py0) * g)
        big = cv2.resize(raw, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_NEAREST if sc >= 2 else cv2.INTER_LINEAR)
        lead = np.zeros_like(f)
        near = (x + big.shape[1] if left else x, y + big.shape[0] // 2)
        cv2.line(lead, near, (bxp, byp), col, 2, cv2.LINE_AA)
        sr.glow_add(f, lead, sigma=3, gain=0.8)
        cv2.rectangle(f, (x - 6, y - 6), (x + big.shape[1] + 5, y + big.shape[0] + 5), INK, -1)
        paste(f, big, x, y)
        cv2.rectangle(f, (x - 6, y - 6), (x + big.shape[1] + 5, y + big.shape[0] + 5), col, 3, cv2.LINE_AA)
        if g > 0.9:
            put(f, f"BUMPER  {s['b']['conf']:.2f}", x - 4, y - 44, 24, F_M, fill=(215, 220, 230),
                opacity=sr.ease((tb - 0.26) / 0.15))
        n_crops = (self.stats.get("student") or {}).get("crops")
        return f, (f"{n_crops:,}" if n_crops else None), "bumper crops read, this match"

    def _backdrop(self, foot: Footage) -> np.ndarray:
        s = self.hero["samples"][self.hero["k"]]
        box = s["b"]["box"] if s["b"] is not None else None
        f, _, _ = stage(foot.frame(s["f"]).copy(), dim=0.28, blur=5, zoom=ZOOM,
                        fx=(box[0] + box[2]) / 2 if box else None)
        return f

    def _bar_fields(self, foot: Footage, tb: float, beat: float) -> tuple:
        """Bar 21: the woven crop unzips into its two fields; they align and merge."""
        from web.bumper_register import comb_ratio, split_fields
        s = self.hero["samples"][self.hero["k"]]
        col = self._col(self.hero["team"])
        f = self._backdrop(foot)
        raw, de = s["raw"], s["de"]
        ch, cw = raw.shape[:2]
        S = max(1, min(int(860 / cw), int(440 / ch)))
        bw, bh = cw * S, ch * S
        big = np.repeat(np.repeat(raw, S, 0), S, 1).astype(np.float32)
        fields = [cv2.resize(x, (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32) for x in split_fields(raw)]
        merged = cv2.resize(de, (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        own = ((np.arange(bh) // S) % 2)[:, None, None]
        cx, cy = W // 2, (H - 190) // 2 - 20
        sep = bw // 2 + 28
        a = sr.ease_io((tb - beat) / (beat * 0.7))                # unzip
        fill = sr.ease_io((tb - 1.5 * beat) / (beat * 0.5))       # each field resampled to full height
        back = sr.ease_io((tb - 3 * beat) / (beat * 0.55))        # aligned and merged
        dx = sep * a * (1 - back)
        pw = int(bw + 2 * dx + 56)
        card(f, cx - pw // 2, cy - bh // 2 - 28, pw, bh + 56, col=col, alpha=0.92)
        y = cy - bh // 2
        canvas = np.zeros((bh, int(bw + 2 * sep) + 4, 3), np.float32)
        for p in (0, 1):
            mine = np.where(own == p, big * (1 - fill) + fields[p] * fill, fields[p] * fill)
            mine = mine * (1 - back) + merged * back
            x = int(sep + (-dx if p == 0 else dx))
            canvas[:, x:x + bw] = np.maximum(canvas[:, x:x + bw], mine)
        x0 = cx - canvas.shape[1] // 2
        roi = f[y:y + bh, x0:x0 + canvas.shape[1]]
        m = canvas.max(axis=2, keepdims=True) > 0
        roi[:] = np.where(m, np.clip(canvas, 0, 255), roi).astype(np.uint8)
        if back > 0.5:
            fl = 1.0 - sr.ease((tb - 3 * beat - beat * 0.3) / 0.25)
            if fl > 0:
                glow = np.zeros_like(f)
                cv2.rectangle(glow, (cx - bw // 2 - 4, y - 4), (cx + bw // 2 + 4, y + bh + 4), col, 5, cv2.LINE_AA)
                sr.glow_add(f, glow, sigma=9, gain=1.6 * fl)
        ly = y + bh + 44
        if a < 0.5:
            put(f, f"ONE WOVEN FRAME  ·  COMB {comb_ratio(raw):.2f}", cx, ly, 24, F_M, centre=True)
        elif back < 0.5:
            o = sr.ease((a - 0.5) * 4)
            put(f, "FIELD 1", int(cx - dx), ly, 24, F_M, opacity=o, centre=True)
            put(f, "FIELD 2", int(cx + dx), ly, 24, F_M, opacity=o, centre=True)
        else:
            put(f, "ALIGNED + MERGED", cx, ly, 24, F_M, fill=rgb(col), opacity=sr.ease((back - 0.5) * 4), centre=True)
        td, tt = self.stats.get("tiles_deinterlaced"), self.stats.get("tiles")
        if td and tt:
            return f, f"{td:,} / {tt:,}", "robot crops deinterlaced, this match"
        return f, None, None

    def _reader_rows(self, f: np.ndarray, x: int, y: int, vals: dict, win: str, grow: float) -> None:
        """Seven rows: the lineup's teams and "no number", S1's probability each."""
        names = self.roster + ["other"]
        for j, tm in enumerate(names):
            yy = y + j * 66
            v = float(vals.get(tm, 0.0))
            col = self._col(tm) if tm != "other" else (120, 120, 128)
            lead = tm == win
            put(f, tm if tm != "other" else "none", x, yy, 40 if tm != "other" else 30, F_T if tm != "other" else F_S,
                fill=rgb(col) if (lead or v > 0.02) else (120, 120, 130))
            bx0, bx1 = x + 150, x + 150 + 520
            cv2.rectangle(f, (bx0, yy + 14), (bx1, yy + 40), (58, 54, 56), -1)
            # every bar grows at the same rate and stops at its own value: a race the data decides
            w = int((bx1 - bx0) * min(v, grow))
            if w > 0:
                cv2.rectangle(f, (bx0, yy + 14), (bx0 + w, yy + 40), col, -1)
            if grow >= v or grow >= 1.0:
                put(f, f"{100 * v:.1f}%", bx1 + 22, yy + 9, 28, F_M,
                    fill=(235, 235, 240) if lead else (130, 130, 140))

    def _sample_strip(self, f: np.ndarray, x: int, y: int, upto: int, tw: int = 150, th: int = 84) -> None:
        """One small tile per sample of the hero window: its crop, a tick when it named the team."""
        for j, s in enumerate(self.hero["samples"]):
            xx = x + j * (tw + 16)
            shown = j <= upto
            agree = s["top"] == self.hero["team"]
            col = self._col(self.hero["team"]) if (shown and agree) else (84, 84, 90)
            cv2.rectangle(f, (xx, y), (xx + tw, y + th), INK, -1)
            if shown and s["de"] is not None:
                im = fit(s["de"], tw - 8, th - 8)
                paste(f, im, xx + (tw - im.shape[1]) // 2, y + (th - im.shape[0]) // 2)
            cv2.rectangle(f, (xx, y), (xx + tw, y + th), col, 2, cv2.LINE_AA)
            if shown:
                tick(f, xx + 6, y + th + 12, 22, col if agree else (120, 120, 128), ok=agree)
                put(f, f"{100 * s['p']:.0f}%" if agree else ("no number" if s["call"] else "no bumper"),
                    xx + 38, y + th + 8, 22, F_M, fill=(225, 225, 232) if agree else (130, 130, 140))

    def _bar_reader(self, foot: Footage, tb: float, beat: float) -> tuple:
        """Bar 22: the reader on each sample of the window, one per beat."""
        ss = self.hero["samples"]
        f = self._backdrop(foot)
        j = min(len(ss) - 1, int(tb / beat + 1e-6))
        s, tj = ss[j], tb - j * beat
        col = self._col(self.hero["team"])
        px, pw, ph = 170, W - 340, 570
        py = (H - 190 - ph) // 2
        card(f, px, py, pw, ph, col=(96, 96, 104), alpha=0.9)
        # left: the crop the reader saw
        cxl, cw_, ch_ = px + 60, 600, 300
        put(f, f"S1 DIGIT READER  ·  SAMPLE {j + 1} OF {len(ss)}", cxl, py + 26, 22, F_M, fill=(170, 175, 190))
        cv2.rectangle(f, (cxl, py + 70), (cxl + cw_, py + 70 + ch_), (22, 18, 18), -1)
        if s["de"] is not None:
            im = fit(s["de"], cw_ - 16, ch_ - 16)
            g = 0.9 + 0.1 * sr.ease(tj / 0.12)
            im = cv2.resize(im, (max(1, int(im.shape[1] * g)), max(1, int(im.shape[0] * g))))
            paste(f, im, cxl + (cw_ - im.shape[1]) // 2, py + 70 + (ch_ - im.shape[0]) // 2)
        else:
            put(f, "no bumper in view", cxl + cw_ // 2, py + 70 + ch_ // 2 - 14, 26, F_R, fill=(130, 130, 140), centre=True)
        cv2.rectangle(f, (cxl, py + 70), (cxl + cw_, py + 70 + ch_), col if s["top"] == self.hero["team"] else (90, 90, 96),
                      2, cv2.LINE_AA)
        self._sample_strip(f, cxl, py + 70 + ch_ + 28, j - (0 if tj > 0.3 else 1), tw=138, th=78)
        # right: the bars
        self._reader_rows(f, px + 760, py + 72, s["call"] or {}, s["top"], sr.ease_io(tj / 0.34) if s["call"] else 0.0)
        agree = sum(1 for q in ss[:j + (1 if tj > 0.3 else 0)] if q["top"] == self.hero["team"])
        return f, f"{agree} of {len(ss)}", f"reads say {self.hero['team']}"

    def _bar_lock(self, foot: Footage, tb: float, beat: float) -> tuple:
        """Bar 23: the window's reads agree: the number locks onto the robot."""
        ctx, hero = self.ctx, self.hero
        col = self._col(hero["team"])
        last = hero["samples"][-1]
        c, main = foot.at(last["t"] - 0.25 + 0.5 * tb)
        main = main.copy()
        line, _ = ctx.line_at(c)
        e, _ = self._hero_box(c, line)
        if e is not None:
            x1, y1, x2, y2 = map(int, e["box"])
            g = sr.ease(tb / 0.2)
            ring = np.zeros_like(main)
            grow = int(46 * (1 - g))
            cv2.rectangle(ring, (x1 - grow, y1 - grow), (x2 + grow, y2 + grow), col, 4, cv2.LINE_AA)
            sr.glow_add(main, ring, sigma=7, gain=1.0 + 2.0 * (1 - g))
            sr.corner_brackets(main, (x1, y1, x2, y2), (255, 255, 255), 4)
            sr.chip(main, hero["team"], x1, y1 - 6, col, size=int(30 + 22 * (1 - g) + 12), fpath=F_T)
        f, _, _ = stage(main)
        self._sample_strip(f, 640, AREA_H + 26, len(hero["samples"]) - 1)
        agree = sum(1 for s in hero["samples"] if s["top"] == hero["team"])
        need = int(self.wl.DIGIT_MIN_TOP_CALLS)
        return f, f"{agree} of {len(hero['samples'])}", f"reads agree, {need} lock a number"

    def _bar_names(self, foot: Footage, tb: float, bar_s: float) -> tuple:
        """Bar 24: every robot the job named, full speed."""
        ctx = self.ctx
        c, main = foot.at(self._names_time(bar_s) + tb)
        main = main.copy()
        line, rows = ctx.line_at(c)
        es = sorted(main_entries(line), key=lambda e: e["box"][0])
        glow = np.zeros_like(main)
        j = 0
        for e in es:
            team = ctx.team_of(e["slot"], rows)
            if not team:
                continue
            col = self._col(team)
            g = sr.ease((tb - 0.05 * j) / 0.16)
            j += 1
            if g <= 0:
                continue
            x1, y1, x2, y2 = map(int, e["box"])
            pad = int(26 * (1 - g))
            cv2.rectangle(glow, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), col, 3, cv2.LINE_AA)
            sr.corner_brackets(main, (x1, y1, x2, y2), col, 4)
            sr.chip(main, team, x1, y1 - 5, col, size=int(28 + 14 * (1 - g)), fpath=F_T)
        sr.glow_add(main, glow, sigma=6, gain=0.9)
        f, _, _ = stage(main)
        # the lineup in the band: a team lights while it is named on the field
        named = {ctx.team_of(e["slot"], rows) for e in es} - {None}
        tw, th, gp = 190, 96, 18
        x0 = (W - len(self.roster) * (tw + gp) + gp) // 2
        for j, tm in enumerate(self.roster):
            xx, yy, col = x0 + j * (tw + gp), AREA_H + 44, self._col(tm)
            on = tm in named
            cv2.rectangle(f, (xx, yy), (xx + tw, yy + th), INK, -1)
            cv2.rectangle(f, (xx, yy), (xx + tw, yy + th), col if on else (70, 70, 76), 3 if on else 1, cv2.LINE_AA)
            put(f, tm, xx + tw // 2, yy + 18, 50, F_T, fill=rgb(col) if on else (95, 95, 104), centre=True)
        return f, f"{self._names_peak} of {len(self.roster)}", "robots named at once"

    def _bar_judge(self, foot: Footage, tb: float, beat: float, bar_s: float):
        """Bar 25: a window with no readable number, named from the lineup card."""
        jd = self.judge()
        if jd is None:                       # nothing named by lineup in this job: stay on the names
            f, _, _ = self._bar_names(foot, bar_s + tb, bar_s)
            n = self.stats.get("digit_named")
            return f, (f"{n:,}" if n else None), "track windows named from bumper numbers"
        col = self._col(jd["team"])
        f, _, _ = stage(foot.frame(self.ctx.fns[jd["w"].samples[len(jd["w"].samples) // 2]]).copy(),
                        dim=0.28, blur=5, zoom=ZOOM)
        px, py, pw, ph = 110, 50, W - 220, H - 190 - 100
        card(f, px, py, pw, ph, col=(96, 96, 104), alpha=0.9)
        # left: the unread robot, as the judge gets it (2x2 of the window's tiles)
        q = 190
        qx, qy = px + 50, py + 84
        put(f, "NO READABLE NUMBER", qx, py + 28, 22, F_M, fill=(170, 175, 190))
        for j, tile in enumerate(jd["query"][:4]):
            im = cv2.resize(tile, (q, q), interpolation=cv2.INTER_AREA)
            paste(f, im, qx + (j % 2) * (q + 8), qy + (j // 2) * (q + 8))
        cv2.rectangle(f, (qx - 4, qy - 4), (qx + 2 * q + 11, qy + 2 * q + 11), (200, 200, 208), 2, cv2.LINE_AA)
        # right: the lineup card, one row per team from its own best-read moments
        rows = jd["rows"]
        rh = min(140, (ph - 110) // max(1, len(rows)))
        ts_ = rh - 10
        cx0, cy0 = px + 500, py + 84
        put(f, "LINEUP CARD  ·  BUILT FROM THIS MATCH'S OWN NUMBER READS", cx0, py + 28, 22, F_M, fill=(170, 175, 190))
        pick = sr.ease((tb - beat) / 0.2)
        for j, (tm, tiles) in enumerate(rows):
            y = cy0 + j * rh
            hit = tm == jd["team"]
            rcol = self._col(tm)
            put(f, "ABCDEF"[j], cx0 + 6, y + ts_ // 2 - 26, 44, F_T, fill=(235, 235, 240))
            strip = f[y:y + ts_, cx0 + 64:cx0 + 64 + 6 * (ts_ + 6)]
            for i, tile in enumerate(tiles[:6]):
                im = cv2.resize(tile, (ts_, ts_), interpolation=cv2.INTER_AREA)
                paste(f, im, cx0 + 64 + i * (ts_ + 6), y)
            if pick > 0 and not hit:
                strip[:] = (strip.astype(np.float32) * (1 - 0.6 * pick)).astype(np.uint8)
            if pick > 0 and hit:
                glow = np.zeros_like(f)
                cv2.rectangle(glow, (cx0 - 6, y - 5), (cx0 + 64 + 6 * (ts_ + 6), y + ts_ + 4), rcol, 4, cv2.LINE_AA)
                sr.glow_add(f, glow, sigma=6, gain=1.3 * pick)
                tx = cx0 + 64 + 6 * (ts_ + 6) + 26
                put(f, tm, tx, y + ts_ // 2 - 40, 54, F_T, fill=rgb(rcol), opacity=pick)
                put(f, f"p {jd['p']:.2f}", tx + 4, y + ts_ // 2 + 22, 26, F_M, fill=(225, 225, 232), opacity=pick)
        if pick > 0:
            cv2.rectangle(f, (qx - 4, qy - 4), (qx + 2 * q + 11, qy + 2 * q + 11), col, 3, cv2.LINE_AA)
            put(f, jd["team"], qx + q + 4, qy + 2 * q + 26, 54, F_T, fill=rgb(col), opacity=pick, centre=True)
        n, nd = self.stats.get("lineup_named"), self.stats.get("digit_named")
        return f, (f"{n:,}" if n else None), f"more windows named by {jd['name']} from the lineup; {nd:,} by number"

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        want = set(every) if every is not None else None
        beat = bar_s / 4.0
        foot = Footage(self.ctx)
        try:
            for k in range(n):
                if want is not None and k not in want:
                    continue
                tl = k / fps
                bar = min(5, int(tl / bar_s + 1e-6))
                tb = tl - bar * bar_s
                if bar == 0:
                    f, value, label = self._bar_pop(foot, tb, beat)
                elif bar == 1:
                    f, value, label = self._bar_fields(foot, tb, beat)
                elif bar == 2:
                    f, value, label = self._bar_reader(foot, tb, beat)
                elif bar == 3:
                    f, value, label = self._bar_lock(foot, tb, beat)
                elif bar == 4:
                    f, value, label = self._bar_names(foot, tb, bar_s)
                else:
                    f, value, label = self._bar_judge(foot, tb, beat, bar_s)
                f = fc.settle(f, tb, amount=0.09 if bar <= 4 else 0.05)        # the hits land
                fc.chapter_tag(f, 6, "Reading bumper numbers", accent=(120, 220, 255), t=tl)
                if value is not None:
                    fc.counter(f, value, label or "")
                yield k, f
        finally:
            foot.close()


CHAPTERS = [
    (26, 29, "ch5", BoxesPromptMasks),      # after the bumper numbers: bars 17-19 go to the sim wipe
    (20, 26, "ch6", BumperNumbers),
]
