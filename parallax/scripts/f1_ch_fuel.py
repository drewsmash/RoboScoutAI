"""F1 reel, the two fuel chapters (imported by f1_chapters.py when present).

    ch7  bars 26-29  Fuel onto the floor: the yellow colour mask on the carpet, robots and
                     people cut out, the carpet peeled into the top-down field, density heat
                     on the field map and back on the video.
    ch10 bars 37-43  Shots at 60 Hz: 10 Hz samples until a launch is seen, then every frame;
                     slow motion with the tracker's ball samples, arcs traced back to the robot,
                     shots gold / passes cyan, back to full speed with per-robot counters.

Both take the loaded match (``needs_ctx``) and their options from reel.json
``"chapters": {"ch7": {...}, "ch10": {...}}``; every footage moment is a video time
with a qm8 default, so another match is a config change.
"""
from __future__ import annotations

import bisect
import dataclasses
import math

import cv2
import numpy as np

import demo_reel as dr
import f1_chapters as fc
import sizzle_reel as sr
from web import hud_draw
from web.field.floor_fuel import FloorFuelConfig, score_yellow_fuel
from web.field.radar import Radar

W, H, BG = fc.W, fc.H, fc.BG
STRIP_Y = H - 190                      # the title strip starts here
YELLOW = (40, 235, 255)                # mask highlight (BGR)
INK = (232, 234, 240)
DIMTXT = (170, 170, 180)


def _canvas() -> np.ndarray:
    return np.full((H, W, 3), BG, np.uint8)


def _put_main(frame: np.ndarray, main: np.ndarray, opacity: float = 1.0) -> None:
    h = main.shape[0]
    if opacity >= 0.999:
        frame[:h] = main
    elif opacity > 0.001:
        frame[:h] = (frame[:h].astype(np.float32) * (1 - opacity) + main.astype(np.float32) * opacity).astype(np.uint8)


def _fuel_cfg(ctx) -> FloorFuelConfig:
    """The colour thresholds this match's floor-fuel run used (stored in its document)."""
    names = {f.name for f in dataclasses.fields(FloorFuelConfig)}
    return FloorFuelConfig(**{k: v for k, v in (ctx.fuel.get("config") or {}).items() if k in names})


class _Persons:
    """Person boxes on the main view, as the floor-fuel run finds them: yolo26n,
    class 0, conf 0.30, refreshed every ~0.5 s. CPU only here."""

    def __init__(self):
        self.model, self.last_t, self.boxes = None, -1e9, []

    def at(self, t: float, main: np.ndarray) -> list:
        if abs(t - self.last_t) >= 0.45:
            if self.model is None:
                from ultralytics import YOLO
                self.model = YOLO(str(sr.REPO / "yolo26n.pt"))
            res = self.model(main, classes=[0], conf=0.30, verbose=False, device="cpu")
            r = res[0] if res else None
            self.boxes = r.boxes.xyxy.cpu().numpy().tolist() if r is not None and r.boxes is not None else []
            self.last_t = t
        return self.boxes


def _pad_rects(cfg: FloorFuelConfig, robot_boxes, person_boxes, w: int, h: int) -> list:
    """The occluder rectangles of ViewBEVMap.build_occluder_mask (same paddings)."""
    out = []
    for kind, boxes, up, down, side in (("robot", robot_boxes, cfg.robot_pad_up_frac, cfg.robot_pad_down_frac,
                                         cfg.robot_pad_side_frac),
                                        ("person", person_boxes, cfg.person_pad_frac, cfg.person_pad_frac,
                                         cfg.person_pad_frac)):
        for b in boxes or ():
            if b is None or len(b) < 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in b[:4])
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                continue
            r = (max(0, int(math.floor(x1 - side * bw))), max(0, int(math.floor(y1 - up * bh))),
                 min(w, int(math.ceil(x2 + side * bw))), min(h, int(math.ceil(y2 + down * bh))))
            if r[2] > r[0] and r[3] > r[1]:
                out.append((kind, r))
    return out


# ---------------------------------------------------------------- chapter 7

class FuelFloor:
    """Bars 26-29. (1) live video: every carpet pixel scored for fuel yellow, then the
    robot and person boxes cut out of it; (2) freeze, the carpet peels up into the
    top-down field; (3) the peeled picture becomes the density grid, running;
    (4) the same grid laid back on the live video."""

    needs_ctx = True

    def __init__(self, ctx, opts: dict):
        self.ctx = ctx
        self.t0 = float(opts.get("t0_video", 29.5))            # video seconds at the chapter's first frame
        self.cfg = _fuel_cfg(ctx)
        self.persons = _Persons()
        self.mh = int(ctx.main_h)
        mx, my = sr.floor_map(ctx, W, self.mh)
        self.on = ((mx >= 0) & (mx < ctx.nx) & (my >= 0) & (my < ctx.ny)).astype(np.float32)
        L, Wd = ctx.fm.length_m, ctx.fm.width_m
        self.radar = Radar(L, Wd, px_per_m=float(opts.get("map_px_per_m", 92)), field_model=ctx.fm)
        base = self.radar.render([])
        self.rh, self.rw = base.shape[:2]
        self.dx, self.dy = (W - self.rw) // 2, max(8, (STRIP_Y - 30 - self.rh) // 2)
        # field plane -> main view as one homography (the peel's camera end)
        gx, gy = np.meshgrid(np.arange(0.5, L, 0.5), np.arange(0.5, Wd, 0.5))
        fxy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        uv, ok = sr.project(ctx, np.column_stack([fxy, np.full(len(fxy), 0.02)]))
        ok = ok & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < self.mh)
        self.Hfi, _ = cv2.findHomography(fxy[ok].astype(np.float32), uv[ok].astype(np.float32), 0)
        corners = np.array([(0, 0), (L, 0), (L, Wd), (0, Wd)], np.float32)
        self.q_tex = np.array([self.radar.field_to_pixel(p) for p in corners], np.float32)       # in the map image
        self.q_img = cv2.perspectiveTransform(corners[None], self.Hfi)[0].astype(np.float32)     # in the video
        self.q_top = self.q_tex + np.array([self.dx, self.dy], np.float32)                       # map placed on screen
        # every map pixel's carpet point, projected into the video (exact, lens included)
        u, v = np.meshgrid(np.arange(self.rw, dtype=np.float64), np.arange(self.rh, dtype=np.float64))
        fx = (u - self.radar.ox) / self.radar.s
        fy = Wd - (v - self.radar.oy) / self.radar.s
        inside = (fx >= 0) & (fx <= L) & (fy >= 0) & (fy <= Wd)
        puv, pok = sr.project(ctx, np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, 0.02)]))
        pok = pok & inside.ravel() & (puv[:, 0] >= 0) & (puv[:, 0] < W) & (puv[:, 1] >= 0) & (puv[:, 1] < self.mh)
        self.tex_u = np.where(pok, puv[:, 0], -5).reshape(self.rh, self.rw).astype(np.float32)
        self.tex_v = np.where(pok, puv[:, 1], -5).reshape(self.rh, self.rw).astype(np.float32)
        self.tex_ok = pok.reshape(self.rh, self.rw)
        yy, xx = np.mgrid[0:self.mh, 0:W]
        self._diag = ((xx + 0.6 * yy) / 46.0).astype(np.float32)

    # -- the mask ---------------------------------------------------------------
    def _highlight(self, main: np.ndarray, c: int, t_video: float, wipe: float, cut: float,
                   label: float = 1.0) -> tuple:
        """(main view with the yellow score lit, yellow pixel count). ``wipe`` 0..1 sweeps
        the mask in from the left, ``cut`` 0..1 removes the robot and person boxes."""
        ctx = self.ctx
        p = score_yellow_fuel(main, self.cfg) * self.on
        line, _ = ctx.line_at(c)
        rects = _pad_rects(self.cfg, [e.get("box") for e in line.get("main") or [] if e.get("box")],
                           self.persons.at(t_video, main), W, self.mh)
        rects = [r for r in rects if self.on[r[1][1]:r[1][3], r[1][0]:r[1][2]].any()]     # only those over carpet
        occ = np.zeros(p.shape, np.float32)
        for _, (x1, y1, x2, y2) in rects:
            occ[y1:y2, x1:x2] = 1.0
        counted = (p > 0.5) & ((occ < 0.5) if cut > 0.5 else True)
        a = np.clip(p * 1.35, 0, 1) * (1.0 - occ * cut)
        if wipe < 1.0:
            a[:, int(W * wipe):] = 0.0
        dim = 1.0 - 0.42 * min(1.0, wipe * 1.5)
        out = main.astype(np.float32) * dim
        out *= (1.0 - 0.45 * cut * occ)[..., None]
        sheen = 0.82 + 0.18 * np.sin(self._diag - t_video * 7.0)
        col = np.array(YELLOW, np.float32)[None, None, :] * sheen[..., None]
        out = out * (1 - a[..., None]) + col * a[..., None]
        out = np.clip(out, 0, 255).astype(np.uint8)
        if wipe < 1.0 and wipe > 0.0:
            x = min(W - 2, int(W * wipe))
            cv2.line(out, (x, 0), (x, self.mh), (255, 255, 255), 2)
        if cut > 0.0:
            flash = 1.0 - sr.ease((cut - 0.02) / 0.6)
            for kind, (x1, y1, x2, y2) in rects:
                colr = (255, 255, 255) if kind == "robot" else (255, 200, 120)
                cv2.rectangle(out, (x1, y1), (x2, y2), colr, 2 + int(4 * flash), cv2.LINE_AA)
                if label > 0:
                    lab = fc.txt(kind.upper(), sr.F_MONO, 17, fill=colr[::-1])
                    sr.blend_rgba(out, lab, x1 - 4, max(0, y1 - lab.height + 2), cut * label)
        return out, int(counted.sum())

    # -- the peel ---------------------------------------------------------------
    def _warp(self, tex: np.ndarray, alpha: np.ndarray, g: float, frame: np.ndarray, opacity: float) -> None:
        """Lay the map-shaped picture ``tex`` on ``frame``: g = 0 as the camera sees the
        carpet, g = 1 flat on screen. The four field corners travel in straight lines."""
        if opacity <= 0.001:
            return
        quad = (self.q_img * (1 - g) + self.q_top * g).astype(np.float32)
        M = cv2.getPerspectiveTransform(self.q_tex, quad)
        wt = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR)
        wa = cv2.warpPerspective(alpha, M, (W, H), flags=cv2.INTER_LINEAR) * opacity
        frame[:] = (frame.astype(np.float32) * (1 - wa[..., None]) + wt.astype(np.float32) * wa[..., None]).astype(np.uint8)

    def _texture(self, hl: np.ndarray) -> tuple:
        tex = cv2.remap(hl, self.tex_u, self.tex_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        return tex, self.tex_ok.astype(np.float32)

    def _map(self, c: int) -> np.ndarray:
        fuel = self.ctx.floor_fuel_dict(c)
        return self.radar.render([], floor_fuel=fuel, pieces=fuel.get("pieces") or [], launches=None)

    # -- frames -------------------------------------------------------------------
    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx, mh = self.ctx, self.mh
        beat = bar_s / 4.0
        vf = ctx.vid_fps
        want = set(every) if every is not None else None
        c_first = int(round(self.t0 * vf))
        c_freeze = int(round((self.t0 + bar_s) * vf))
        reader = dr.SourceReader(ctx.rp.src, c_first)
        frozen = None                                       # (highlighted main, texture, alpha, count)
        ones = np.ones((self.rh, self.rw), np.float32)
        try:
            for k in range(n):
                if want is not None and k not in want:
                    continue
                t = k / fps
                f = _canvas()
                value = label = None
                if t < bar_s:                               # 1: the mask, live
                    c = c_first + int(round(t * vf))
                    main = reader.get(c)[:mh]
                    cut = sr.ease((t - 2 * beat) / 0.3)
                    hl, cnt = self._highlight(main, c, c / vf, sr.ease(t / 0.45), cut)
                    _put_main(f, hl)
                    f = fc.settle(f, t)
                    value = f"{cnt:,}"
                    label = "yellow pixels on the carpet" if cut < 0.5 else "robots and people cut out"
                else:
                    if frozen is None:
                        main = reader.get(c_freeze)[:mh]
                        hl, cnt = self._highlight(main, c_freeze, c_freeze / vf, 1.0, 1.0, label=0.0)
                        frozen = (hl,) + self._texture(hl) + (cnt,)
                    hl, tex, ta, cnt = frozen
                    if t < 2 * bar_s:                       # 2: the carpet peels into the top-down field
                        tl = t - bar_s
                        g = sr.ease_io(tl / (3 * beat))
                        _put_main(f, hl, 1.0 - sr.ease_io(g / 0.7))
                        self._warp(tex, ta, g, f, sr.ease(g / 0.12))
                        value, label = f"{cnt:,}", "yellow pixels, flattened onto the field"
                    elif t < 3 * bar_s:                     # 3: the picture becomes the density grid
                        tl = t - 2 * bar_s
                        c = c_freeze + int(round(tl * vf))
                        x = sr.ease_io(tl / (beat * 1.2))
                        if x < 1.0:
                            self._warp(tex, ta, 1.0, f, 1.0)
                        if x > 0.0:
                            self._warp(self._map(c), ones, 1.0, f, x)
                        f = fc.settle(f, tl, amount=0.03)
                        value, label = f"{ctx.fuel_count(c)}", "fuel on the floor, 25 cm cells"
                    else:                                   # 4: the same grid back on the live video
                        tl = t - 3 * bar_s
                        c = c_freeze + int(round((bar_s + tl) * vf))
                        g = 1.0 - sr.ease_io(tl / beat)
                        main = reader.get(c)[:mh].copy()
                        main = (main.astype(np.float32) * 0.88).astype(np.uint8)
                        line, _ = ctx.line_at(c)
                        sr.draw_fuel3d(ctx, main, c, line, (1.0 - g) * 0.15 if g > 0 else 9.9)
                        _put_main(f, main, 1.0 - sr.ease_io((g - 0.25) / 0.75))
                        if g > 0.0:
                            self._warp(self._map(c), ones, g, f, g * g)
                        value, label = f"{ctx.fuel_count(c)}", "fuel on the floor, back on the video"
                fc.bottom_strip(f)
                fc.chapter_tag(f, 7, "Fuel onto the floor", accent=YELLOW, t=t)
                if value is not None:
                    fc.counter(f, value, label)
                yield k, f
        finally:
            reader.release()


# ---------------------------------------------------------------- chapter 10

POINTS_RGB = tuple(int(v) for v in sr.POINTS[::-1])
RING_FRAMES = 13      # AirborneTrackerConfig.lookback_s 0.22 x 60: pre-launch frames replayed when a burst starts
TAPE_Y = 742          # sample tape, under the video
TAPE_WINDOW_S = 1.6


class Shots60:
    """Bars 37-43. (1) full speed, one sample every tenth of a second; (2) a launch is
    seen: the buffered frames are replayed, every video frame is tracked, the footage
    drops to slow motion, a dot per stored ball sample; (3) each arc traced back to the
    robot that shot it, in that robot's colour; (4) shots gold, passes cyan;
    (5) back up to speed; (6-7) full speed, per-robot counts, the last ball drops in
    on the final frames. From bar 5 the scoreboard's score regions are outlined and
    each increment the job read pops under its score: per robot the picture shows
    shots, counted as each ball leaves; the points total is the scoreboard's."""

    needs_ctx = True

    def __init__(self, ctx, opts: dict):
        self.ctx = ctx
        vf = ctx.vid_fps
        bt = ctx.fuel.get("ball_tracking") or {}
        self.air = [float(s[0]) for s in bt.get("air_samples") or []]
        self.base_t = [fn / vf for fn in ctx.fns]                       # the pipeline's own sample times
        self.base_dt = float(np.median(np.diff(self.base_t))) if len(self.base_t) > 1 else 0.1
        near = float(opts.get("near_video", 87.7))
        if opts.get("t_switch_video") is not None:
            self.t_sw = float(opts["t_switch_video"])
        else:
            # a burst starts where the high-rate samples start after a quiet gap; they begin
            # with the replayed buffer, so the launch was seen one buffer later
            starts = [t for i, t in enumerate(self.air) if i == 0 or t - self.air[i - 1] > 0.45]
            run0 = min(starts, key=lambda t: abs(t - near)) if starts else near
            self.t_sw = run0 + RING_FRAMES * self.base_dt
        self.t_ring = self.t_sw - RING_FRAMES * self.base_dt
        self.t_end_opt = opts.get("t_end_video")
        self.slow_target = float(opts.get("slow_speed", 0.28))
        self.certain_only = bool(opts.get("certain_only", True))   # name a shooter only when the robot is seen and confirmed at launch
        # teams whose identity was checked on the footage by hand: seen + a real box is enough
        self.trust_teams = {str(t) for t in opts.get("trust_teams", [])}
        self.zoom_max = float(opts.get("zoom_max", 1.0))        # 1.0 = no slow-motion push-in (Nick, Dec 6: no punch-ins)
        teams: dict = {"blue": set(), "red": set()}
        for b in ctx.balls:
            if b.get("robot") and str(b["robot"]).isdigit() and b.get("alliance") in teams:
                teams[b["alliance"]].add(str(b["robot"]))
        self.colours = hud_draw.robot_trail_colors({k: sorted(v) for k, v in teams.items()})
        self.order = [t for al in ("blue", "red") for t in sorted(teams[al], key=int)]

    # -- time ---------------------------------------------------------------------
    def _plan(self, n: int, fps: int, bar: float) -> None:
        A = self.t_sw
        if self.t_end_opt is not None:
            E = float(self.t_end_opt)
        else:                       # a clean hub ball whose drop makes the slow motion about the target speed
            want = A + bar * (3.5 * self.slow_target + 2.5)
            cands = [b["c1"] / self.ctx.vid_fps for b in self.ctx.balls
                     if b.get("hub_bound") and not b.get("ambiguous") and abs(b["c1"] / self.ctx.vid_fps - want) < 1.2]
            E = (min(cands, key=lambda t: abs(t - want)) if cands else want) + 0.06
        dur = n / fps
        self.A, self.E, self.bar = A, E, bar
        self.s = max(0.1, min(1.0, ((E - A) / bar - (dur / bar - 4.5)) / 3.5))
        # slow-motion push-in on the volley: its ball samples and the spots they left from
        vf, mh = self.ctx.vid_fps, int(self.ctx.main_h)
        pts = []
        for b in sr.balls_between(self.ctx, (self.t_ring - 0.05) * vf, (A + 3 * self.s * bar) * vf):
            pts += [tuple(q[:2]) for q in b.get("pts") or []]
            if b.get("robot_pos") and not b.get("ambiguous"):
                uv, ok = sr.project(self.ctx, [(b["robot_pos"][0], b["robot_pos"][1], 0.3)])
                if ok[0]:
                    pts.append(tuple(uv[0]))
        self.zoom, self.focus = 1.0, (W / 2, mh / 2)
        if self.zoom_max > 1.0 and len(pts) >= 4:
            a = np.array(pts, float)
            lo, hi = np.percentile(a, 2, axis=0), np.percentile(a, 98, axis=0)
            bw, bh = max(200.0, hi[0] - lo[0] + 160), max(120.0, hi[1] - lo[1] + 120)
            self.zoom = max(1.0, min(self.zoom_max, W / bw, mh / bh))
            self.focus = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)

    def _src(self, tau: float) -> float:
        A, s, bar = self.A, self.s, self.bar
        if tau < bar:
            return A - (bar - tau)
        if tau < 4 * bar:
            return A + s * (tau - bar)
        if tau < 5 * bar:
            u = tau - 4 * bar
            return A + 3 * s * bar + s * u + (1 - s) * u * u / (2 * bar)
        return A + 3 * s * bar + (s + 1) / 2 * bar + (tau - 5 * bar)

    def _active(self, t: float) -> bool:
        if t < self.t_sw:
            return False
        i = bisect.bisect_left(self.air, t - 0.25)
        return i < len(self.air) and self.air[i] <= t + 0.25

    # -- who shot it, for certain -----------------------------------------------------
    def _seen_at_launch(self, b: dict) -> bool:
        """The fuel doc credits a ball from field geometry alone, so it can name a robot
        whose track is coasting, a ghost, or unread at that moment. Here a name goes on
        screen only when, at the launch frame, that robot is a detected track (state
        visible, a real box) whose bumper number has been read (confirmed)."""
        rb = str(b.get("robot") or "")
        if not rb.isdigit():
            return False
        line, rows = self.ctx.line_at(int(b["c0"]))
        slot = next((sl for sl, r in (rows or {}).items() if str(r.get("team_number")) == rb), None)
        r = (rows or {}).get(slot) or {}
        box = next((m for m in line.get("main") or [] if m.get("slot") == slot), None)
        sure = r.get("confirmed") or rb in self.trust_teams
        return bool(r.get("state") == "visible" and sure and box and not box.get("ghost"))

    def _demote_unsure(self, c_a: float, c_b: float) -> list:
        """Balls in the window whose shooter is not seen at launch, or whose type the job
        itself contradicts, are drawn and counted as unattributed for this chapter.
        Returns them so the caller can put them back."""
        out = []
        if self.certain_only:
            for b in sr.balls_between(self.ctx, c_a, c_b):
                if b.get("ambiguous") or not b.get("robot"):
                    continue
                contested = b.get("kind") == "passing" and b.get("hub_bound")   # called a pass, yet seen heading into a hub
                if contested or not self._seen_at_launch(b):
                    b["ambiguous"] = True
                    out.append(b)
        return out

    # -- the sample tape ------------------------------------------------------------
    def _tape(self, f: np.ndarray, t_now: float, balls: list, colour_of) -> None:
        x0, x_now = 56, W - 150
        pps = (x_now - x0) / TAPE_WINDOW_S
        y0 = TAPE_Y
        vf = self.ctx.vid_fps
        cv2.line(f, (x0, y0 + 44), (W - 56, y0 + 44), (70, 66, 62), 1)
        seen = t_now >= self.t_sw
        t_lo = t_now - TAPE_WINDOW_S
        if self._active(t_now) or any(self._active(t_lo + j * 0.2) for j in range(9)):
            for c in range(int(math.ceil(max(t_lo, self.t_sw) * vf)), int(math.floor(t_now * vf)) + 1):
                tt = c / vf
                if not self._active(tt):
                    continue
                x = int(x_now - (t_now - tt) * pps)
                fresh = max(0.0, 1.0 - (t_now - tt) / 0.12)
                v = int(150 + 105 * fresh)
                cv2.line(f, (x, y0 + 22), (x, y0 + 44), (v, v, int(v * 0.9)), 2)
        i0 = bisect.bisect_left(self.base_t, t_lo)
        i1 = bisect.bisect_right(self.base_t, t_now)
        for tt in self.base_t[i0:i1]:
            x = int(x_now - (t_now - tt) * pps)
            replayed = seen and self.t_ring - 1e-3 <= tt < self.t_sw
            cv2.line(f, (x, y0 + 4), (x, y0 + 44), (60, 230, 255) if replayed else (255, 255, 255), 4)
        if seen and self.t_ring > t_lo:                         # the buffer that was replayed
            xa = int(x_now - (t_now - self.t_ring) * pps) - 6
            xb = int(x_now - (t_now - self.t_sw) * pps) - 6
            xa = max(x0, xa)
            if xb > xa + 30:
                cv2.line(f, (xa, y0 - 6), (xb, y0 - 6), (60, 230, 255), 2)
                lab = fc.txt("BUFFER REPLAYED", sr.F_MONO, 17, fill=(255, 230, 60))
                if xb - xa > lab.width + 10:
                    sr.blend_rgba(f, lab, xa - 4, y0 - 34)
        for b in balls:                                          # a pip where each tracked ball left
            tt = b["c0"] / vf
            if t_lo <= tt <= t_now:
                x = int(x_now - (t_now - tt) * pps)
                cv2.circle(f, (x, y0 + 58), 6, tuple(int(v) for v in colour_of(b)), -1, cv2.LINE_AA)
        cv2.line(f, (x_now + 2, y0 - 4), (x_now + 2, y0 + 68), (255, 255, 255), 2)
        sr.blend_rgba(f, fc.txt("NOW", sr.F_MONO, 17, fill=DIMTXT), x_now + 12, y0 + 12)

    # -- balls ----------------------------------------------------------------------
    def _robot_colour(self, b: dict):
        if b.get("ambiguous") or not b.get("robot"):
            return hud_draw.TRAIL_UNATTRIBUTED
        return self.colours.get(str(b["robot"]), hud_draw.TRAIL_UNATTRIBUTED)

    def _held(self, c: float) -> list:
        """Balls of this chapter's burst that have left by frame c (kept after they land)."""
        ca = (self.t_ring - 0.05) * self.ctx.vid_fps
        return [b for b in sr.balls_between(self.ctx, ca, c)]

    def _draw_samples(self, img: np.ndarray, c: float, pop: float, small: bool = False) -> int:
        """A dot for each sample the tracker stored of each ball (its raw blob positions)."""
        shown = 0
        for b in self._held(c):
            pts = b.get("pts") or []
            m = len(pts)
            for i, p in enumerate(pts):
                ti = b["c0"] + (i / max(1, m - 1)) * (b["c1"] - b["c0"])
                if ti > c:
                    break
                shown += 1
                r = (3 if small else 6) * (0.4 + 0.6 * pop)
                q = (int(round(p[0])), int(round(p[1])))
                if not small:
                    cv2.circle(img, q, int(r) + 2, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(img, q, max(1, int(r)), (255, 255, 255) if not small else (225, 235, 240), -1, cv2.LINE_AA)
        return shown

    def _draw_traced(self, img: np.ndarray, c: float, line: dict, rows: dict, since: float) -> tuple:
        """Each ball's fitted arc in its robot's colour and the line back to that robot."""
        ctx = self.ctx
        layer = np.zeros_like(img)
        n_attr = n_all = 0
        chips: dict = {}
        g = sr.ease(since / 0.45)
        for b in self._held(c):
            n_all += 1
            col = self._robot_colour(b)
            P = b["P"]
            prog = min(1.0, max(0.0, (c - b["c0"]) / max(1.0, b["c1"] - b["c0"])))
            k = max(2, int(round(prog * (len(P) - 1))) + 1)
            cv2.polylines(layer, [np.round(P[:k]).astype(np.int32)], False, tuple(int(v) for v in col), 3, cv2.LINE_AA)
            if c <= b["c1"]:
                cv2.circle(layer, tuple(np.round(P[k - 1]).astype(int)), 8, tuple(int(v) for v in col), -1, cv2.LINE_AA)
            if b.get("ambiguous") or not b.get("robot"):
                continue
            n_attr += 1
            was = tuple(b.get("robot_pos") or ()) or ctx.slot_pos(line, str(b["robot"]), rows)
            now = ctx.slot_pos(line, str(b["robot"]), rows) or was
            if not was:
                continue
            uv, ok = sr.project(ctx, [(was[0], was[1], 0.45), (now[0], now[1], 0.45)])
            if not ok[0]:
                continue
            a = P[0].astype(float)
            r = np.array(uv[0], float)                      # where the robot stood when this ball left
            tip = a + (r - a) * g                           # the line grows from the ball back to the robot
            hud_draw._dashed_polyline(layer, np.array([a, tip]), tuple(int(v) for v in col), 2, dash=10, gap=7)
            if g >= 1.0:
                cv2.circle(layer, (int(r[0]), int(r[1])), 5, tuple(int(v) for v in col), -1, cv2.LINE_AA)
            if ok[1]:
                chips[str(b["robot"])] = (np.array(uv[1], float), col, b.get("alliance"))
        sr.glow_add(img, layer, sigma=4, gain=0.9)
        for rb, (r, col, al) in chips.items():
            if g > 0.6:
                cv2.circle(img, (int(r[0]), int(r[1])), 26, tuple(int(v) for v in col), 3, cv2.LINE_AA)
                team = ctx.launcher_name({"robot": rb, "alliance": al}, rows)
                sr.chip(img, team, int(r[0]) - 34, int(r[1]) - 40, tuple(int(v * 0.8) for v in col), size=24,
                        fpath=sr.F_TITLE)
        return n_attr, n_all

    def _draw_typed_held(self, img: np.ndarray, c: float, alpha: float) -> None:
        """The burst's finished balls, coloured shot / pass (the live ones are draw_balls60's)."""
        if alpha <= 0.01:
            return
        layer = np.zeros_like(img)
        for b in self._held(c):
            if b["c1"] >= c:
                continue
            col = tuple(int(v * alpha) for v in sr.ball_colour(b))
            cv2.polylines(layer, [np.round(b["P"]).astype(np.int32)], False, col, 3, cv2.LINE_AA)
        sr.glow_add(img, layer, sigma=4, gain=0.9)

    def _zoom(self, tau: float) -> float:
        bar, beat = self.bar, self.bar / 4.0
        return 1.0 + (self.zoom - 1.0) * (sr.ease_io((tau - bar) / (2 * beat)) - sr.ease_io((tau - 4 * bar) / (3 * beat)))

    def _apply_zoom(self, main: np.ndarray, z: float) -> np.ndarray:
        if z <= 1.001:
            return main
        h, w = main.shape[:2]
        fx = min(max(self.focus[0], w / (2 * z)), w - w / (2 * z))
        fy = min(max(self.focus[1], h / (2 * z)), h - h / (2 * z))
        M = np.array([[z, 0, w / 2 - z * fx], [0, z, h / 2 - z * fy]], np.float32)
        return cv2.warpAffine(main, M, (w, h), flags=cv2.INTER_LINEAR)

    def _robot_row(self, f: np.ndarray, c_from: float, c: float, a: float) -> None:
        ctx = self.ctx
        tally = {t: [0, 0] for t in self.order}
        for b in sr.balls_between(ctx, c_from, c):
            rb = str(b.get("robot"))
            if rb in tally and not b.get("ambiguous"):
                tally[rb][1 if sr._ball_word(b) == "PASS" else 0] += int(b.get("mult") or 1)
        x, y = 56, TAPE_Y + 84
        cell = (W - 112 - 300) // max(1, len(self.order))
        for t in self.order:
            col = self.colours.get(t, INK)
            cv2.rectangle(f, (x, y + 6), (x + 6, y + 50), tuple(int(v) for v in col), -1)
            sr.blend_rgba(f, fc.txt(t, sr.F_TITLE, 36, fill=tuple(int(v) for v in col[::-1])), x + 12, y - 2, a)
            tw = fc.txt(t, sr.F_TITLE, 36).width
            s_, p_ = tally[t]
            sr.blend_rgba(f, fc.txt(f"{s_}", sr.F_TITLE, 36, fill=(255, 200, 0)), x + 12 + tw + 8, y - 2, a)
            sw = fc.txt(f"{s_}", sr.F_TITLE, 36).width
            sr.blend_rgba(f, fc.txt(f"{p_}", sr.F_TITLE, 36, fill=(60, 230, 255)), x + 12 + tw + 8 + sw + 6, y - 2, a)
            x += cell

    def _legend(self, f: np.ndarray, a: float, pts_a: float = 0.0) -> None:
        x, y = W - 56, TAPE_Y + 88
        for word, col in (("PASS", sr.PASS), ("SHOT", sr.CLEAN)):
            lab = fc.txt(word, sr.F_TITLE, 30, fill=tuple(int(v) for v in col[::-1]))
            x -= lab.width
            sr.blend_rgba(f, lab, x, y, a)
            cv2.circle(f, (x - 14, y + 26), 9, tuple(int(v * a) for v in col), -1, cv2.LINE_AA)
            x -= 54
        if pts_a > 0.0:
            lab = fc.txt("POINTS: SCOREBOARD", sr.F_TITLE, 26, fill=POINTS_RGB)
            sr.blend_rgba(f, lab, W - 56 - lab.width, y + 50, pts_a)
            cv2.rectangle(f, (W - 56 - lab.width - 34, y + 60), (W - 56 - lab.width - 12, y + 78),
                          tuple(int(v * pts_a) for v in sr.POINTS), 2, cv2.LINE_AA)

    def _points_ledger(self, f: np.ndarray, t_from: float, t_now: float, a: float) -> None:
        """One square per scoreboard point, a group per increment, filling left to
        right as each increment rolls in: the sum is seen building, also when the
        scoreboard adds the same number twice in a row."""
        rolled = sr.score_rolled(self.ctx, t_from, t_now)
        if not rolled or a <= 0.0:
            return
        x0, x1, y = 56, W - 56 - 330, TAPE_Y + 149
        total = sum(int(round(float(e.get("delta") or 0))) for e, _k in rolled)
        size, gap, ggap = 14, 3, 10
        need = total * (size + gap) + len(rolled) * ggap
        if need > x1 - x0:                                   # a long window: smaller squares
            size = max(4, int((x1 - x0 - len(rolled) * ggap) / max(1, total)) - gap)
        x = x0
        for e, k in rolled:
            fresh = 1.0 - sr.ease((t_now - float(e["t"]) - sr.SCORE_ROLL_S) / 0.5)
            col = tuple(int((v + (255 - v) * max(0.0, min(1.0, fresh))) * a) for v in sr.POINTS)
            for _ in range(k):
                cv2.rectangle(f, (x, y), (x + size - 1, y + size - 1), col, -1)
                x += size + gap
            x += ggap if k else 0

    # -- frames -------------------------------------------------------------------
    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx, mh, vf = self.ctx, int(self.ctx.main_h), self.ctx.vid_fps
        self._plan(n, fps, bar_s)
        bar = bar_s
        want = set(every) if every is not None else None
        c_first = int(math.floor(self._src(0.0) * vf))
        cA = self.A * vf
        t_pts0 = self._src(4 * bar)            # points are shown, and counted, from the bar the scoreboard is outlined
        unsure = self._demote_unsure(c_first - 3 * vf, self.E * vf + vf)
        reader = dr.SourceReader(ctx.rp.src, c_first)
        print(f"[ch10] launch seen at video t {self.A:.2f} (buffer from {self.t_ring:.2f}), slow motion x{self.s:.3f}, "
              f"last ball lands at {self.E:.2f}; {len(unsure)} balls shown unattributed (shooter not seen at launch, or type contested)", flush=True)
        try:
            for k in range(n):
                if want is not None and k not in want:
                    continue
                tau = k / fps
                t_src = self._src(tau)
                cf = t_src * vf
                c = max(c_first, int(round(cf)))
                main = reader.get(c)[:mh].copy()
                line, rows = ctx.line_at(c)
                f = _canvas()
                value = label = None
                type_col = tau >= 3 * bar
                pts = sr.score_points(ctx, t_pts0, t_src) if sr.SCORE_ROIS and tau >= 4 * bar else None
                if tau < bar:                                      # 1: 10 Hz
                    value, label = f"{1.0 / self.base_dt:.0f} Hz", "ball tracker, between launches"
                elif tau < 2 * bar:                                # 2: launch seen, every frame, the samples
                    main = (main.astype(np.float32) * 0.8).astype(np.uint8)
                    self._draw_samples(main, cf, sr.ease((tau - bar) / 0.2))
                    value, label = f"{ctx.ball_hz or vf:.0f} Hz", "launch seen: every frame tracked"
                elif tau < 3 * bar:                                # 3: traced back to the robot
                    main = (main.astype(np.float32) * 0.8).astype(np.uint8)
                    n_attr, n_all = self._draw_traced(main, cf, line, rows, tau - 2 * bar)
                    self._draw_samples(main, cf, 1.0, small=True)
                    value, label = f"{n_attr} of {n_all}", "balls traced back to their robot"
                else:                                              # 4-7: shots gold, passes cyan, counts
                    main = (main.astype(np.float32) * 0.88).astype(np.uint8)
                    self._draw_typed_held(main, cf, 1.0 - sr.ease_io((tau - 3.5 * bar) / (0.5 * bar)))
                    sr.draw_balls60(ctx, main, c, line, rows, c_from=cA - RING_FRAMES * self.base_dt * vf, chips=True)
                    bc = sr.ball_counts(ctx, cA - RING_FRAMES * self.base_dt * vf, c)
                    value, label = f"{bc['hub']}", "into the hub"
                    if pts is not None:                            # bars 5-7: where the points come from
                        sr.draw_score_credits(ctx, main, t_src, t_pts0)
                        if tau >= 5 * bar:
                            value = f"+{sum(k for _e, k in sr.score_rolled(ctx, t_pts0, t_src))}"
                            label = "points, counted by the scoreboard"
                _put_main(f, self._apply_zoom(main, self._zoom(tau)))
                if bar <= tau < bar + 0.5:
                    f = fc.settle(f, tau - bar, amount=0.05)
                self._tape(f, t_src, self._held(cf), sr.ball_colour if type_col else
                           (self._robot_colour if tau >= 2 * bar else (lambda b: (255, 255, 255))))
                if type_col:
                    self._legend(f, sr.ease((tau - 3 * bar) / 0.2), sr.ease((tau - 4 * bar) / 0.25) if pts is not None else 0.0)
                if tau >= 4 * bar:
                    self._robot_row(f, cA - RING_FRAMES * self.base_dt * vf, c, sr.ease((tau - 4 * bar) / 0.25))
                    if pts is not None:
                        self._points_ledger(f, t_pts0, t_src, sr.ease((tau - 4 * bar) / 0.25))
                if bar <= tau < 5 * bar:                           # playback speed while it is not 1
                    sp = fc.txt(f"x{(self._src(tau + 0.5 / fps) - self._src(tau - 0.5 / fps)) * fps:.2f}",
                                sr.F_MONO, 20, fill=INK)
                    sr.blend_rgba(f, sp, W - 150 + 12, TAPE_Y + 36)
                fc.bottom_strip(f)
                fc.chapter_tag(f, 10, "Shots at 60 Hz", accent=sr.CLEAN, t=tau)
                if value is not None:
                    fc.counter(f, value, label)
                yield k, f
        finally:
            reader.release()
            for b in unsure:                 # the shared ball list goes back as the job wrote it
                b["ambiguous"] = False


CHAPTERS = [
    (29, 33, "ch7", FuelFloor),
    (43, 50, "ch10", Shots60),              # the drums cut on bar 44: its slow motion
]
