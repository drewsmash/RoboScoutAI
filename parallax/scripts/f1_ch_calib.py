"""F1 reel chapters about the cameras: 1 tags -> wireframe, 2 depth map, 8 three
cameras on one map. Match-dependent (``needs_ctx``): everything on screen is read
from the loaded replay, its x-ray cache and its video, so another match is a
reel.json change, not a code change.

reel.json "chapters" options (qm8 defaults in brackets):
  ch1: t0 [72.0]                 replay time the footage starts at
       corners [true]            tags + wireframe in the corner-camera panels too
  ch2: depth_video [fx_qm8/fx_depth_qm8.mp4], depth_video_t0 [100.0]
                                 the depth render and the video time of its first frame
  ch8: t_handoff, slot           replay time a robot becomes corner-camera-only, and
                                 its slot [found from the replay: the longest such run]
"""
from __future__ import annotations

import collections

import cv2
import numpy as np

import f1_chapters as fc
import sizzle_reel as sr
from web import hud_draw

W, H, BG, REPO = fc.W, fc.H, fc.BG, fc.REPO
GREEN, YELLOW, AMBER = (90, 255, 120), (40, 220, 255), (40, 150, 255)       # BGR


def lerp(a, b, g):
    return a + (b - a) * g


def paste(dst: np.ndarray, img: np.ndarray, x: int, y: int, alpha: float = 1.0) -> None:
    """Paste ``img`` at (x, y), clipped to the frame, with a flat opacity."""
    if alpha <= 0:
        return
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    part = img[y0 - y:y1 - y, x0 - x:x1 - x]
    if alpha >= 0.999:
        dst[y0:y1, x0:x1] = part
    else:
        dst[y0:y1, x0:x1] = cv2.addWeighted(part, alpha, dst[y0:y1, x0:x1], 1 - alpha, 0)


def frame_1080(img: np.ndarray) -> np.ndarray:
    return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H))


# ---------------------------------------------------------------- chapter 1

class BlendCal:
    """Two calibrations blended in image space: draws the wireframe part-way between
    two real solves (the snap), with the same line sampling as either one."""

    def __init__(self, a, b, g: float):
        self.a, self.b, self.g = a, b, g
        self.image_size = b.image_size

    def project_checked(self, pts, margin_px=None):
        ua, oa = self.a.project_checked(pts, margin_px=margin_px)
        ub, ob = self.b.project_checked(pts, margin_px=margin_px)
        return ua + (ub - ua) * self.g, oa & ob

    def field_to_image(self, p):
        uv, _ = self.project_checked(np.asarray(p, float).reshape(1, 3))
        return float(uv[0, 0]), float(uv[0, 1])


def wire_layer(cal, fm, size, colour) -> np.ndarray:
    layer = np.zeros((size[1], size[0], 3), np.uint8)
    hud_draw.draw_field_wireframe(layer, cal, fm)
    g = layer.max(axis=2).astype(np.float32) / 255.0
    return np.clip(g[..., None] * np.array(colour, np.float32) * 1.15, 0, 255).astype(np.uint8)


def corner_cameras(rp) -> list:
    """The match's calibrated corner cameras as the job loaded them (the calibration
    epoch picked for this match): [CameraView], main left out."""
    from web.field import store as field_store
    from web.field.camera_view import load_views
    from web.field.composite_layout import load_layout
    from web.field.match_order import select_epoch
    ek, mk = rp.row.get("event_key"), rp.row.get("match_key")
    if not ek:
        return []
    selection = {}
    for name in load_layout(event_key=ek):
        pick = select_epoch(field_store.load_versions(ek, name), mk)
        if pick is not None:
            selection[name] = pick["version_id"]
    return [v for v in load_views(ek, selection=selection)
            if v.name != "main" and v.calibration is not None]


class TagsWireframe:
    """Bars 6-9. (1) the tags the decoder reads pop on, one a beat; (2) the camera
    solved from those alone: the field wireframe lands visibly off; (3) the tags the
    decoder cannot read are found by template match and every tag is tied to its
    surveyed spot on the field; (4) the solve from all of them snaps the wireframe on
    and the error drops. Both solves are run here on this match's own tag corners.

    The two corner cameras get the same treatment in their panels: their tags are read
    and found here too, and on the snap each one's wireframe comes on through the
    calibration the pipeline saved for it (a solve from one hub's tags alone bends the
    far end of the field, so the two-solve story is told on the main camera only)."""
    needs_ctx = True

    def __init__(self, ctx, opts):
        from web.field.calibration import CalibrationError, Calibrator
        self.ctx = ctx
        self.t0 = float(opts.get("t0", 72.0))
        fm, mh = ctx.fm, ctx.main_h
        seen = {"tags": collections.defaultdict(list), "tags_located": collections.defaultdict(list)}
        for f in ctx.xray.frames:                           # static camera: median corners over the window
            for key, d in seen.items():
                for t in f.get(key) or []:
                    q = np.array(t["corners"], float).reshape(4, 2)
                    if q[:, 1].max() < mh and int(t["id"]) in fm.tags:
                        d[int(t["id"])].append(q)
        med = lambda d: {k: np.median(np.stack(v), 0) for k, v in d.items()}      # noqa: E731
        self.dec = med(seen["tags"])
        self.loc = {k: v for k, v in med(seen["tags_located"]).items() if k not in self.dec}
        self.all = {**self.loc, **self.dec}
        self.size = (int(ctx.cal.image_size[0]), int(ctx.cal.image_size[1]))

        def solve(tags):
            try:
                return Calibrator.solve_camera_from_tags(
                    {t: (c, fm.tag_corners_3d(t)) for t, c in tags.items()}, self.size, ctx.cal.field_season)
            except (CalibrationError, cv2.error) as e:
                print(f"[ch1] solve from {len(tags)} tags failed: {e}", flush=True)
                return None

        self.cal_a = solve(self.dec) if self.loc else None
        self.cal_b = solve(self.all) or ctx.cal
        self.err_a = self._err(self.cal_a) if self.cal_a is not None else None
        self.err_b = self._err(self.cal_b)
        print(f"[ch1] {len(self.dec)} tags read, {len(self.loc)} found; mean error over all "
              f"{len(self.all)}: read-only solve {self.err_a}, all-tag solve {self.err_b:.2f} px", flush=True)
        self.wire_a = wire_layer(self.cal_a, fm, self.size, AMBER) if self.cal_a is not None else None
        self.wire_b = wire_layer(self.cal_b, fm, self.size, sr.WIRE)
        self.dec_order = sorted(self.dec, key=lambda t: self.dec[t][:, 0].mean())
        self.loc_order = sorted(self.loc, key=lambda t: self.loc[t][:, 0].mean())
        self.corners = self._corner_cams() if opts.get("corners", True) else []
        self.c_dec = sorted(((t, q) for cam in self.corners for t, q in cam["dec"].items()),
                            key=lambda e: e[1][:, 0].mean())
        self.c_loc = sorted(((t, q) for cam in self.corners for t, q in cam["loc"].items()),
                            key=lambda e: e[1][:, 0].mean())
        # top-down tag map
        self.radar, _ = fc.field_radar(34)
        self.map = self.radar.render([])
        self.map_xy = {t: self.radar.field_to_pixel(fm.tags[t]["t"][:2])
                       for t in {*self.all, *(t for t, _ in self.c_dec + self.c_loc)}}

    def _corner_cams(self) -> list:
        """[{name, crop, wire, dec, loc}] per calibrated corner camera: the tags the decoder
        reads and the ones template match finds in its panel (frame pixels), taken from a
        temporal median of the chapter's footage so a passing robot does not hide one, and
        its wireframe (panel pixels, the broadcast graphics masked out)."""
        from web.field.apriltag_detect import detect_tags
        from web.field.tag_locator import tag_pairs
        ctx, fm = self.ctx, self.ctx.fm
        try:
            views = corner_cameras(ctx.rp) if int(ctx.rp.vw) == W else []
        except Exception as e:                                   # no saved corner calibration: main only
            print(f"[ch1] corner cameras not loaded: {e}", flush=True)
            return []
        if not views:
            return []
        step = max(1, int(round(sr.FPS)))
        stack = [frame_1080(img).copy() for _, _, _, img in
                 ctx.frames(self.t0, self.t0 + 8.0, every=[i * step for i in range(8)])]
        if not stack:
            return []
        med = np.median(np.stack(stack), 0).astype(np.uint8)
        pairs, out = tag_pairs(fm), []
        for v in views:
            x, y, w, h = (int(c) for c in v.crop)
            cal = v.calibration
            dec, loc = ctx.xl.tag_layers(v.extract(med), ctx.xl.predicted_tags(cal, fm), pairs, detect_tags)
            quad = lambda d: np.array(d["corners"], float).reshape(4, 2) + (x, y)      # noqa: E731
            dq = {int(d["id"]): quad(d) for d in dec if int(d["id"]) in fm.tags}
            lq = {int(d["id"]): quad(d) for d in loc if int(d["id"]) in fm.tags and int(d["id"]) not in dq}
            wire = wire_layer(cal, fm, (w, h), sr.WIRE)
            for mx, my, mw, mh in v.masks:
                wire[my:my + mh, mx:mx + mw] = 0
            wire[:max(0, ctx.main_h - y)] = 0                    # rows that belong to the main view
            out.append({"name": v.name, "crop": (x, y, w, h), "wire": wire, "dec": dq, "loc": lq})
            print(f"[ch1] {v.name}: {len(dq)} tags read {sorted(dq)}, {len(lq)} found {sorted(lq)}", flush=True)
        return out

    def _err(self, cal) -> float:
        e = []
        for tid, px in self.all.items():
            uv, _ = cal.project_checked(self.ctx.fm.tag_corners_3d(tid), margin_px=None)
            e += list(np.linalg.norm(uv - px, axis=1))
        return float(np.mean(e))

    @staticmethod
    def _quad(img, q, colour, thick=2):
        cv2.polylines(img, [np.round(q).astype(np.int32)], True, colour, thick, cv2.LINE_AA)

    def _callout(self, frame, src, tid, since):
        """A 3x look at one decoded tag, popped above it."""
        q = self.dec[tid]
        cx, cy = q.mean(0)
        r = 28
        x0, y0 = int(np.clip(cx - r, 0, src.shape[1] - 2 * r)), int(np.clip(cy - r, 0, src.shape[0] - 2 * r))
        g = sr.ease(since / 0.14)
        side = int(168 * (0.6 + 0.4 * g))
        zoom = cv2.resize(src[y0:y0 + 2 * r, x0:x0 + 2 * r], (side, side), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(zoom, (0, 0), (side - 1, side - 1), GREEN, 5)
        px, py = int(cx - side / 2), int(max(8, cy - 36 - 168) + (168 - side) / 2)
        cv2.line(frame, (int(cx), int(cy) - 14), (int(cx), py + side), GREEN, 2, cv2.LINE_AA)
        paste(frame, zoom, px, py, g)
        sr.chip(frame, f"ID {tid}", px, py - 6, (60, 150, 60), size=24)

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx, mh, beat = self.ctx, self.ctx.main_h, bar_s / 4.0
        n_all = len(self.all)
        mx, my = (W - self.map.shape[1]) // 2, H - 190 - self.map.shape[0] - 14
        if self.corners:                                        # keep the corner panels' tags in view
            my = mh - self.map.shape[0] - 14
        cams = " across three cameras" if len(self.corners) == 2 else ""
        main_cam = "main camera: " if self.corners else ""
        for k, t, c, img in ctx.frames(self.t0, self.t0 + n / fps, every):
            tl = k / fps
            b = tl / beat
            src = frame_1080(img)
            frame = (src.astype(np.float32) * 0.78).astype(np.uint8)
            main = frame[:mh]
            value = label = None
            # wireframe: amber from the read-only solve (bars 2-3), then the snap
            if b >= 12:
                g = sr.ease((tl - 12 * beat) / 0.22)
                if self.wire_a is not None and g < 1:
                    col = tuple(lerp(np.array(AMBER, float), np.array(sr.WIRE, float), g))
                    wl = wire_layer(BlendCal(self.cal_a, self.cal_b, g), ctx.fm, self.size, col)
                else:
                    wl = self.wire_b.copy()
                    if self.wire_a is None and tl - 12 * beat < 0.35:        # no first solve: sweep it on
                        wl[:, int(W * sr.ease((tl - 12 * beat) / 0.35)):] = 0
                flash = 1.0 - sr.ease((tl - 12 * beat) / 0.6)
                sr.glow_add(main, wl, sigma=5 + 6 * flash, gain=1.2 + 1.6 * flash)
                for cam in self.corners:                        # each corner camera's own saved solve
                    cx, cy, cw, ch = cam["crop"]
                    cwl = cam["wire"]
                    if tl - 12 * beat < 0.35:
                        cwl = cwl.copy()
                        cwl[:, int(cw * sr.ease((tl - 12 * beat) / 0.35)):] = 0
                    sr.glow_add(frame[cy:cy + ch, cx:cx + cw], cwl, sigma=3 + 4 * flash, gain=1.1 + 1.6 * flash)
            elif b >= 4 and self.wire_a is not None:
                wl = self.wire_a.copy()
                since = tl - 4 * beat
                if since < 0.35:
                    wl[:, int(W * sr.ease(since / 0.35)):] = 0
                sr.glow_add(main, wl, sigma=5, gain=1.0 if b < 8 else 0.7)
            # decoded tags, one a beat through bar 1
            shown = 0
            for i, tid in enumerate(self.dec_order):
                since = tl - i * 4 * beat / max(1, len(self.dec_order))
                if since < 0:
                    continue
                shown += 1
                self._quad(main, self.dec[tid], GREEN, 3)
                if b < 4:
                    self._callout(frame, src, tid, since)
            # located tags pop through the first half of bar 3
            found = 0
            for j, tid in enumerate(self.loc_order):
                since = tl - (8 * beat + j * 2 * beat / max(1, len(self.loc_order)))
                if since < 0:
                    continue
                found += 1
                q = self.loc[tid]
                ctr = q.mean(0)
                self._quad(main, ctr + (q - ctr) * (1.0 + 1.6 * (1.0 - sr.ease(since / 0.16))), YELLOW, 2)
            # the corner cameras' tags: read ones through bar 1, found ones with the main camera's
            for j, (tid, q) in enumerate(self.c_dec):
                since = tl - (j + 0.5) * 4 * beat / len(self.c_dec)
                if since < 0:
                    continue
                shown += 1
                ctr = q.mean(0)
                self._quad(frame, ctr + (q - ctr) * (1.0 + 1.6 * (1.0 - sr.ease(since / 0.16))), GREEN, 2)
            for j, (tid, q) in enumerate(self.c_loc):
                since = tl - (8 * beat + (j + 0.5) * 2 * beat / len(self.c_loc))
                if since < 0:
                    continue
                found += 1
                ctr = q.mean(0)
                self._quad(frame, ctr + (q - ctr) * (1.0 + 1.6 * (1.0 - sr.ease(since / 0.16))), YELLOW, 2)
            # the tag map and the ties, second half of bar 3; gone a beat into bar 4
            a_map = sr.ease((b - 10) / 0.5) * (1.0 - sr.ease((b - 12.2) / 0.8))
            if a_map > 0:
                paste(frame, self.map, mx, my, 0.92 * a_map)
                ties = ([(t, self.all[t], t in self.dec) for t in self.dec_order + self.loc_order]
                        + [(t, q, True) for t, q in self.c_dec] + [(t, q, False) for t, q in self.c_loc])
                for j, (tid, q, read) in enumerate(sorted(ties, key=lambda e: e[1][:, 0].mean())):
                    p = sr.ease((b - 10 - j * 1.2 / len(ties)) / 0.7)
                    if p <= 0:
                        continue
                    col = GREEN if read else YELLOW
                    a = q.mean(0)
                    e = np.array([mx + self.map_xy[tid][0], my + self.map_xy[tid][1]], float)
                    h = lerp(a, e, p)
                    lay = np.zeros_like(frame)
                    cv2.line(lay, (int(a[0]), int(a[1])), (int(h[0]), int(h[1])), col, 1, cv2.LINE_AA)
                    cv2.circle(lay, (int(h[0]), int(h[1])), 5, col, -1, cv2.LINE_AA)
                    cv2.addWeighted(lay, 0.85 * a_map, frame, 1.0, 0, frame)
            # numbers
            if b < 4:
                value, label = str(shown), f"AprilTags the decoder can read{cams}"
            elif b < 8 and self.err_a is not None:
                value, label = (f"{self.err_a:.1f} px",
                                f"{main_cam}mean error over all {n_all} tags, solved from {len(self.dec)}")
            elif b < 12:
                value, label = (str(len(self.dec) + len(self.c_dec) + found),
                                f"tags{cams}: the unreadable ones found by template match")
            else:
                g = sr.ease((tl - 12 * beat) / 0.6)
                e = lerp(self.err_a, self.err_b, g) if self.err_a is not None else self.err_b
                value, label = f"{e:.1f} px", f"{main_cam}mean error, solved from all {n_all} tags"
            for bar in (1, 2, 3):
                frame = fc.settle(frame, tl - bar * bar_s, amount=0.025, dur=0.14) if tl >= bar * bar_s else frame
            frame = fc.settle(frame, tl)
            fc.bottom_strip(frame)
            fc.chapter_tag(frame, 1, "Tags to wireframe", accent=sr.WIRE, t=tl)
            if value is not None:
                fc.counter(frame, value, label)
            yield k, frame


# ---------------------------------------------------------------- chapter 2

class DepthMap:
    """Bars 10-11. The picture wipes to its depth map on the downbeat, holds, and wipes
    back. The depth render is made ahead of time (fx_qm8/depth_infer.py + depth_render.py)."""
    needs_ctx = True

    def __init__(self, ctx, opts):
        self.ctx = ctx
        self.video = REPO / opts.get("depth_video", "data/demo_reel/fx_qm8/fx_depth_qm8.mp4")
        self.vt0 = float(opts.get("depth_video_t0", 100.0))
        if not self.video.is_file():
            raise SystemExit(f"depth render missing: {self.video}")

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx, beat = self.ctx, bar_s / 4.0
        rt0 = float(np.interp(self.vt0 * ctx.vid_fps, ctx.fns, ctx.ts))
        cap = cv2.VideoCapture(str(self.video))
        dfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        dn = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pos, depth = -1, None
        for k, t, c, img in ctx.frames(rt0, rt0 + n / fps, every):
            tl = k / fps
            j = int(np.clip(round((c / ctx.vid_fps - self.vt0) * dfps), 0, dn - 1))
            if j != pos:
                if j != pos + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, j)
                ok, d = cap.read()
                if ok:
                    depth, pos = d, j
            src = frame_1080(img)
            frame = src.copy()
            g_in = sr.ease_io(tl / (2 * beat))                        # wipe in over half a bar
            g_out = sr.ease_io((tl - 6 * beat) / (2 * beat))          # and back out over the last half bar
            if depth is not None:
                d1080 = frame_1080(depth)
                xa, xb = int(W * g_out), int(W * g_in)                # depth shows between the two edges
                if xb > xa:
                    frame[:, xa:xb] = d1080[:, xa:xb]
                for x, g in ((xb, g_in), (xa, g_out)):
                    if 0 < g < 1:
                        lay = np.zeros_like(frame)
                        cv2.line(lay, (x, 0), (x, H), (255, 255, 255), 3)
                        sr.glow_add(frame, lay, sigma=9, gain=1.6)
            frame = fc.settle(frame, tl)
            fc.bottom_strip(frame)
            fc.chapter_tag(frame, 2, "Depth map", accent=(80, 160, 255), t=tl)
            fc.counter(frame, "", "monocular depth, one estimate per camera view")
            yield k, frame
        cap.release()


# ---------------------------------------------------------------- chapter 8

CAM_COL = {"main": (255, 220, 70), "corner_left": (255, 90, 255), "corner_right": (90, 255, 170)}     # BGR
CAM_NAME = {"main": "MAIN", "corner_left": "CORNER LEFT", "corner_right": "CORNER RIGHT"}
SLOTS = ("R1", "R2", "R3", "B1", "B2", "B3")


class ThreeCameras:
    """Bars 30-33. (1) the broadcast frame comes apart into its three camera views;
    (2) each camera's detections drop onto one top-down map, ringed by the cameras that
    see them; (3) a robot the main camera loses is carried by a corner camera alone;
    (4) the map on its own, with the paths. One continuous stretch of the match, timed
    so the hand-off happens on bar 3's downbeat."""
    needs_ctx = True
    MAP_PPM = 90

    def __init__(self, ctx, opts):
        self.ctx = ctx
        rp = ctx.rp
        self.src = {"main": (0, 0, int(rp.vw), int(ctx.main_h))}
        for v in rp.ctx.views or []:
            self.src[v["name"]] = tuple(int(x) for x in v["crop"])
        self.cams = [c for c in ("main", "corner_left", "corner_right") if c in self.src]
        # every slot's map position and corner-only flag over the match (10 Hz)
        self.ts = np.array(ctx.ts, float)
        self.pos = {s: np.full((len(self.ts), 2), np.nan) for s in SLOTS}
        self.conly = {s: np.zeros(len(self.ts), bool) for s in SLOTS}
        for i, ln in enumerate(rp.lines):
            for r in (ln or {}).get("radar") or []:
                s = r.get("slot")
                if s in self.pos and r.get("pos") is not None and r.get("state") != "coasting":
                    self.pos[s][i] = r["pos"]
                    self.conly[s][i] = bool(r.get("corner_only"))
        dt = float(np.median(np.diff(self.ts)))
        self.corner_only_s = float(sum(v.sum() for v in self.conly.values()) * dt)
        self.slot, self.t_hand = opts.get("slot"), opts.get("t_handoff")
        if self.t_hand is None:
            self.slot, self.t_hand = self._find_handoff(dt)
        self.t_hand = float(self.t_hand)
        print(f"[ch8] hand-off: {self.slot} at replay t {self.t_hand:.1f}; corner-only robot time "
              f"{self.corner_only_s:.1f} s", flush=True)
        self.radar, _ = fc.field_radar(self.MAP_PPM)
        self.map = self.radar.render([])
        self.roster = {str(k): v for k, v in (rp.ctx.roster_alliance or {}).items()}

    def _find_handoff(self, dt: float) -> tuple:
        """The longest stretch one robot is seen by a corner camera only, right after
        the main camera had it (falls back to the longest such stretch of any kind)."""
        best, loose = None, None
        for s in SLOTS:
            co, seen = self.conly[s], ~np.isnan(self.pos[s][:, 0])
            i = 0
            while i < len(co):
                if not co[i]:
                    i += 1
                    continue
                j = i
                while j < len(co) and co[j]:
                    j += 1
                dur = (j - i) * dt
                w = int(round(1.5 / dt))
                before = (seen[max(0, i - w):i] & ~co[max(0, i - w):i]).mean() if i >= w else 0.0
                if loose is None or dur > loose[0]:
                    loose = (dur, s, float(self.ts[i]))
                if before > 0.8 and (best is None or dur > best[0]):
                    best = (dur, s, float(self.ts[i]))
                i = j
        pick = best or loose
        return (pick[1], pick[2]) if pick else (None, float(self.ts[len(self.ts) // 3]))

    # -- geometry
    def _rects(self, g: float) -> dict:
        """Each camera's rectangle on the canvas: native broadcast layout (g=0) to the
        split layout (g=1)."""
        mw = 1100
        mh = int(round(mw * self.src["main"][3] / self.src["main"][2]))
        cw = 484
        final = {"main": (158, 24, mw, mh)}
        y = 24
        for cam in self.cams[1:]:
            ch = int(round(cw * self.src[cam][3] / self.src[cam][2]))
            final[cam] = (158 + mw + 20, y, cw, ch)
            y += ch + (mh - 2 * ch)
        out = {}
        for cam in self.cams:
            out[cam] = tuple(int(round(lerp(a, b, g))) for a, b in zip(self.src[cam], final[cam]))
        return out

    def _map_rect(self, g: float) -> tuple:
        """The map's rectangle: small under the cameras (g=0) to large on its own (g=1)."""
        h0 = 426
        w0 = int(round(h0 * self.map.shape[1] / self.map.shape[0]))
        small = ((W - w0) // 2, 456, w0, h0)
        big = ((W - self.map.shape[1]) // 2, 70, self.map.shape[1], self.map.shape[0])
        return tuple(int(round(lerp(a, b, g))) for a, b in zip(small, big))

    def _pos_at(self, s: str, t: float):
        p = self.pos[s]
        i = int(np.clip(np.searchsorted(self.ts, t), 1, len(self.ts) - 1))
        a, b = p[i - 1], p[i]
        if np.isnan(a[0]) or np.isnan(b[0]):
            near = a if abs(self.ts[i - 1] - t) <= abs(self.ts[i] - t) else b
            return None if np.isnan(near[0]) else near
        u = (t - self.ts[i - 1]) / max(1e-6, self.ts[i] - self.ts[i - 1])
        return a + (b - a) * float(np.clip(u, 0, 1))

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        ctx, beat = self.ctx, bar_s / 4.0
        t0 = self.t_hand - 2 * bar_s
        mscale_px = self.MAP_PPM / 90.0
        for k, t, c, img in ctx.frames(t0, t0 + n / fps, every):
            tl = k / fps
            b = tl / beat
            src = frame_1080(img)
            line, rows = ctx.line_at(c)
            g_split = sr.ease_io((b - 1) / 1.5)
            g_big = sr.ease_io((b - 12) / 1.3)
            a_cams = 1.0 - sr.ease((b - 12) / 1.0)
            frame = np.full((H, W, 3), BG, np.uint8)
            if g_split < 1:
                paste(frame, src, 0, 0, 1.0 - g_split)
            rects = self._rects(g_split)
            # who sees which slot, and where its box is on the canvas
            boxes = collections.defaultdict(dict)                 # slot -> cam -> canvas box
            per_cam = {"main": [e for e in line.get("main") or [] if not e.get("ghost")]}
            for cam in self.cams[1:]:
                per_cam[cam] = (line.get("corners") or {}).get(cam) or []
            for cam in self.cams:
                sx, sy, sw, sh = self.src[cam]
                dx, dy, dw, dh = rects[cam]
                for e in per_cam[cam]:
                    if e.get("slot") in SLOTS and e.get("box"):
                        x0, y0, x1, y1 = e["box"][:4]
                        boxes[e["slot"]][cam] = (dx + x0 * dw / sw, dy + y0 * dh / sh, dx + x1 * dw / sw, dy + y1 * dh / sh)
            # camera views
            a_box = sr.ease((b - 2.5) / 0.5)
            if a_cams > 0:
                for cam in self.cams:
                    sx, sy, sw, sh = self.src[cam]
                    dx, dy, dw, dh = rects[cam]
                    view = cv2.resize(src[sy:sy + sh, sx:sx + sw], (dw, dh), interpolation=cv2.INTER_AREA)
                    col = CAM_COL[cam]
                    for s, by_cam in boxes.items():
                        if cam in by_cam and a_box > 0:
                            x0, y0, x1, y1 = by_cam[cam]
                            hot = b >= 8 and s == self.slot
                            dim = 0.35 if (8 <= b < 12 and s != self.slot) else 1.0
                            cv2.rectangle(view, (int(x0 - dx), int(y0 - dy)), (int(x1 - dx), int(y1 - dy)),
                                          tuple(int(v * a_box * dim) for v in col), 4 if hot else 2, cv2.LINE_AA)
                    if cam == "main" and 8 <= b < 12 and self.slot and "main" not in boxes.get(self.slot, {}):
                        p = self._pos_at(self.slot, t)            # where it is, though this camera cannot see it
                        uv, ok = sr.project(ctx, [(p[0], p[1], 0.3)]) if p is not None else (None, [False])
                        if ok[0]:
                            gx, gy = int(uv[0, 0] * dw / sw), int(uv[0, 1] * dh / sh)
                            pulse = 0.65 + 0.35 * np.cos(2 * np.pi * (b % 1.0))
                            for a0 in range(0, 360, 40):
                                cv2.ellipse(view, (gx, gy), (30, 22), 0, a0, a0 + 22,
                                            tuple(int(235 * pulse) for _ in range(3)), 3, cv2.LINE_AA)
                    if g_split > 0.02:
                        cv2.rectangle(view, (0, 0), (dw - 1, dh - 1), tuple(int(v * g_split) for v in col), 3)
                    paste(frame, view, dx, dy, a_cams if g_split >= 1 else 1.0)
                    if g_split > 0.6:
                        sr.chip(frame, CAM_NAME[cam], dx + 10, dy + 10, tuple(int(v * 0.55) for v in col), size=20, below=True)
            # the shared map
            a_map = sr.ease((b - 3) / 0.6)
            if a_map > 0:
                m = self.map.copy()
                on_map = {}
                drop_at = {cam: 4 + i for i, cam in enumerate(self.cams)}          # one camera a beat in bar 2
                for s in SLOTS:
                    p = self._pos_at(s, t)
                    if p is None:
                        continue
                    cams = [cam for cam in self.cams if cam in boxes.get(s, {}) and b >= drop_at[cam]]
                    if not cams and b < 8:
                        continue
                    on_map[s] = (self.radar.field_to_pixel(p), cams)
                if b >= 12:                                         # paths since the chapter began
                    for s in on_map:
                        sel = (self.ts >= t0) & (self.ts <= t) & ~np.isnan(self.pos[s][:, 0])
                        px = np.array([self.radar.field_to_pixel(q) for q in self.pos[s][sel]], np.float32)
                        fc.glow_path(m, px, np.array(sr.ALLY["red" if s[0] == "R" else "blue"], float) * g_big, 4, gain=0.4)
                for s, ((px, py), cams) in on_map.items():
                    ally = sr.ALLY["red" if s[0] == "R" else "blue"]
                    dim = 0.4 if (8 <= b < 12 and s != self.slot) else 1.0
                    cv2.circle(m, (int(px), int(py)), 19, tuple(int(v * dim) for v in ally), -1, cv2.LINE_AA)
                    for i, cam in enumerate(cams):                # a ring segment per camera that sees it
                        a0 = -90 + 360.0 * i / len(cams)
                        cv2.ellipse(m, (int(px), int(py)), (29, 29), 0, a0 + 6, a0 + 360.0 / len(cams) - 6,
                                    tuple(int(v * dim) for v in CAM_COL[cam]), 7, cv2.LINE_AA)
                    team = ctx.team_of(s, rows)
                    if team and self.roster.get(str(team)) == ("red" if s[0] == "R" else "blue") and (b >= 12 or (8 <= b and s == self.slot)):
                        sr.chip(m, str(team), int(px) + 34, int(py) + 12, tuple(int(v * 0.8) for v in ally), size=30)
                rx, ry, rw, rh = self._map_rect(g_big)
                paste(frame, cv2.resize(m, (rw, rh), interpolation=cv2.INTER_AREA), rx, ry, a_map)
                # the drops: a line from each box to its dot, a bright head riding down it
                if b < 12:
                    sc = rw / m.shape[1]
                    lay = np.zeros_like(frame)
                    for s, ((px, py), cams) in on_map.items():
                        for cam in cams:
                            x0, y0, x1, y1 = boxes[s][cam]
                            a = np.array([(x0 + x1) / 2, y1], float)
                            e = np.array([rx + px * sc, ry + py * sc], float)
                            since = b - drop_at[cam]
                            p = sr.ease(since / 0.6)
                            hot = b >= 8 and s == self.slot
                            w_line = (0.9 if hot else 0.18) if b >= 8 else lerp(0.9, 0.4, sr.ease((since - 0.6) / 0.6))
                            h = lerp(a, e, p)
                            col = tuple(int(v * w_line) for v in CAM_COL[cam])
                            cv2.line(lay, (int(a[0]), int(a[1])), (int(h[0]), int(h[1])), col, 3 if hot else 2, cv2.LINE_AA)
                            if p < 1:
                                cv2.circle(lay, (int(h[0]), int(h[1])), 8, CAM_COL[cam], -1, cv2.LINE_AA)
                    sr.glow_add(frame, lay, sigma=5, gain=0.5)
            # numbers
            n_map = sum(1 for s in SLOTS if self._pos_at(s, t) is not None)
            value = label = None
            if 4 <= b < 8:
                shown = [cam for cam in self.cams if b >= 4 + self.cams.index(cam)]
                value, label = f"{len(shown)}", "cameras feeding one map" if len(shown) > 1 else "camera feeding the map"
            elif 8 <= b < 12:
                value, label = f"{self.corner_only_s:.0f} s", "of robot tracking this match came from a corner camera alone"
            elif b >= 12:
                value, label = "1 map", f"{len(self.cams)} cameras, {n_map} robots"
            for bar in (1, 2, 3):
                frame = fc.settle(frame, tl - bar * bar_s, amount=0.025, dur=0.14) if tl >= bar * bar_s else frame
            frame = fc.settle(frame, tl)
            fc.bottom_strip(frame)
            fc.chapter_tag(frame, 8, "Three cameras, one map", accent=CAM_COL["main"], t=tl)
            if value is not None:
                fc.counter(frame, value, label)
            yield k, frame


CHAPTERS = [
    (6, 10, "ch1", TagsWireframe),
    (10, 12, "ch2", DepthMap),
    (33, 37, "ch8", ThreeCameras),
]
