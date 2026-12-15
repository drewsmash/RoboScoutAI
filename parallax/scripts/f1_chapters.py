"""Explainer chapters of the F1 reel (see data/demo_reel/f1_reel/PLAN.md).

Each chapter is a class with ``frames(n, fps, bar_s, every=None)`` yielding
(k, 1920x1080 BGR frame). Changes land on beats: beat = bar_s / 4. Text is kept
to one lower-left tag per chapter and real numbers from the data.
"""
from __future__ import annotations

import random
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import sizzle_reel as sr  # noqa: E402  (fonts + text helpers only)

W, H = sr.W, sr.H
BG = (18, 15, 14)
DET = REPO / "data" / "det_v5" / "train"
CACHE = REPO / "data" / "demo_reel" / "f1_reel" / "cache"
SYNTH_TAR = REPO / "data" / "det_v4" / "synth" / "synth_det_yolo.tar"
SIM_VS_REAL = REPO / "data" / "blender_sim" / "renders" / "full_v1" / "full_sim_vs_real.mp4"
LIGHT_SHEET = REPO / "data" / "blender_sim" / "renders" / "lighting_presets_preview.png"
N_CHAPTERS = 12
# Running order (Dec 6: the two Blender clips got their own bars when the track's full ending
# came back): chapter id as the code knows it -> the number shown. The clips are 5 and 10.
CH_ORDER = {1: 1, 2: 2, 3: 3, 4: 4, 5: 7, 6: 6, 7: 8, 8: 9, 9: 11, 10: 12}
# class colours (BGR): fuel, robot, hub opening, blue bumper, red bumper
CLS = {0: (0, 215, 255), 1: (255, 255, 255), 2: (255, 80, 255), 3: sr.BLUE, 4: sr.RED}


# ---------------------------------------------------------------- shared drawing

def read_labels(img_path: Path) -> list:
    lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    out = []
    if lab.is_file():
        for ln in lab.read_text().splitlines():
            p = ln.split()
            if len(p) >= 5:
                out.append((int(p[0]), *map(float, p[1:5])))
    return out


def draw_boxes(img: np.ndarray, labels: list, classes=(1, 3, 4), thick: int = 2,
               ball_thick: int = 1) -> int:
    h, w = img.shape[:2]
    n = 0
    for c, x, y, bw, bh in labels:
        if c not in classes:
            continue
        p0 = (int(round((x - bw / 2) * w)), int(round((y - bh / 2) * h)))
        p1 = (int(round((x + bw / 2) * w)), int(round((y + bh / 2) * h)))
        cv2.rectangle(img, p0, p1, CLS[c], ball_thick if c == 0 else thick, cv2.LINE_AA)
        n += 1
    return n


def fit_width(img: np.ndarray, w: int = W) -> np.ndarray:
    h = int(round(img.shape[0] * w / img.shape[1]))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LANCZOS4)


def centred(img: np.ndarray) -> np.ndarray:
    """Place ``img`` (<= frame size) in the middle of a dark frame."""
    f = np.full((H, W, 3), BG, np.uint8)
    h, w = min(H, img.shape[0]), min(W, img.shape[1])
    y, x = (H - h) // 2, (W - w) // 2
    sy, sx = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    f[y:y + h, x:x + w] = img[sy:sy + h, sx:sx + w]
    return f


def settle(frame: np.ndarray, t_since: float, amount: float = 0.07, dur: float = 0.16) -> np.ndarray:
    """Was: a cut that lands (the new picture starts slightly big and settles). Now nothing: Nick wants no
    punch-ins or zoom moves anywhere in the reel (Dec 6), so cuts are plain cuts on the bar line. Kept so the
    chapters' call sites still mark where a cut lands."""
    return frame


def bottom_strip(frame: np.ndarray, height: int = 190) -> None:
    grad = np.linspace(1.0, 0.12, height, dtype=np.float32)[:, None, None]
    frame[H - height:] = (frame[H - height:].astype(np.float32) * grad).astype(np.uint8)


_TXT: dict = {}


def txt(text: str, fpath: str, size: int, fill=(255, 255, 255)):
    key = (text, fpath, size, fill)
    if key not in _TXT:
        _TXT[key] = sr.text_rgba(text, fpath, size, fill=fill, shadow=4)
    return _TXT[key]


def chapter_tag(frame: np.ndarray, num, title: str, sub: str = "", accent=(255, 255, 255),
                t: float = 9.9) -> None:
    m = sr.ease(t / 0.14)
    dx = int(-40 * (1 - m))
    head = num if isinstance(num, str) else f"{CH_ORDER.get(num, num):02d} / {N_CHAPTERS:02d}"
    idx = txt(head, sr.F_MONO, 22, fill=tuple(int(c) for c in accent[::-1]))
    big = txt(title, sr.F_TITLE, 50)
    sr.blend_rgba(frame, idx, 56 + dx, H - 138, m)
    sr.blend_rgba(frame, big, 52 + dx, H - 112, m)
    if sub:
        sr.blend_rgba(frame, txt(sub, sr.F_SUB, 25, fill=(205, 205, 210)), 56 + dx, H - 48, m)


def counter(frame: np.ndarray, value: str, label: str, size: int = 78) -> None:
    num = txt(value, sr.F_TITLE, size)
    lab = txt(label.upper(), sr.F_SEMI, 20, fill=(170, 170, 180))
    sr.blend_rgba(frame, num, W - 56 - num.width, H - 128 - (size - 78))
    sr.blend_rgba(frame, lab, W - 56 - lab.width, H - 40)


def beats(k: int, fps: int, bar_s: float) -> tuple:
    """(time s, beat index from chapter start, seconds into that beat)."""
    t = k / fps
    beat = bar_s / 4.0
    b = int(t / beat + 1e-6)
    return t, b, t - b * beat


# ---------------------------------------------------------------- chapter 3

class TrainingDetector:
    """Bars 12-13. Bar 1: one labelled frame, then the grid multiplies on every beat and
    the augmented copies sweep in. Bar 2: hard negatives pop up and get struck out."""

    CELL_ASPECT = 723.0 / 1920.0

    def __init__(self):
        rng = random.Random(12)
        imgs = sorted((DET / "images").iterdir())
        fam = lambda *pre: [p for p in imgs if p.name.startswith(pre)]  # noqa: E731
        real = fam("hz_", "mine_main_", "bumper_offpal_")
        aug = fam("aug_comb_", "aug_occ_")
        negs = [p for p in fam("bumper_equip_neg_")]
        rng.shuffle(real), rng.shuffle(aug), rng.shuffle(negs)
        # the opening frame: a busy one (many robots + bumpers labelled)
        first = max(real[:60], key=lambda p: sum(1 for l in read_labels(p) if l[0] in (1, 3, 4)))
        self.first = self._tile(first, W, thick=4)
        self.n_real = sum(1 for p in imgs if not p.name.startswith("bl_synth_"))
        self.n_empty = sum(1 for p in (DET / "labels").iterdir() if p.stat().st_size == 0)
        self.mosaics, self.counts = [], []
        pool = [first] + [p for p in real if p != first]
        for g in (4, 8, 16):
            cw = W // g
            ch = int(round(cw * self.CELL_ASPECT))
            rows = -(-H // ch)
            self.counts.append(g * rows)
            self.mosaics.append(self._mosaic(pool, g, rows, cw, ch, thick=max(1, 5 - g // 4)))
        g, cw = 16, W // 16
        ch = int(round(cw * self.CELL_ASPECT))
        rows = -(-H // ch)
        mixed = list(pool[:g * rows])
        for i in rng.sample(range(len(mixed)), int(len(mixed) * 0.4)):
            mixed[i] = aug[i % len(aug)]
        self.mosaic_aug = self._mosaic(mixed, g, rows, cw, ch, thick=1)
        dim = cv2.GaussianBlur(self.mosaic_aug, (0, 0), 3)
        self.dim = (dim.astype(np.float32) * 0.28).astype(np.uint8)
        # negatives: 8 cards (2 x 4)
        self.cards = []
        for p in negs:
            im = cv2.imread(str(p))
            if im is None or min(im.shape[:2]) < 110:
                continue
            s = min(400 / im.shape[1], 400 / im.shape[0])
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
            card = np.full((400, 400, 3), 10, np.uint8)
            y, x = (400 - im.shape[0]) // 2, (400 - im.shape[1]) // 2
            card[y:y + im.shape[0], x:x + im.shape[1]] = im
            self.cards.append(card)
            if len(self.cards) == 8:
                break

    def _tile(self, path: Path, w: int, thick: int) -> np.ndarray:
        im = cv2.imread(str(path))
        if im is None:
            return np.full((int(w * self.CELL_ASPECT), w, 3), BG, np.uint8)
        big = im if im.shape[1] <= 960 or w > 480 else cv2.resize(im, (960, int(im.shape[0] * 960 / im.shape[1])),
                                                                 interpolation=cv2.INTER_AREA)
        big = big.copy()
        draw_boxes(big, read_labels(path), thick=max(1, int(round(thick * big.shape[1] / max(w, 1) / 1.5))))
        return cv2.resize(big, (w, int(round(w * self.CELL_ASPECT))), interpolation=cv2.INTER_AREA)

    def _mosaic(self, pool: list, g: int, rows: int, cw: int, ch: int, thick: int) -> np.ndarray:
        m = np.full((rows * ch, g * cw, 3), BG, np.uint8)
        for i in range(g * rows):
            t = self._tile(pool[i % len(pool)], cw, thick)
            r, c = divmod(i, g)
            m[r * ch:r * ch + ch, c * cw:c * cw + cw] = t[:ch, :cw]
            cv2.rectangle(m, (c * cw, r * ch), (c * cw + cw - 1, r * ch + ch - 1), BG, 1)
        return centred(m)

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        beat = bar_s / 4.0
        want = set(every) if every is not None else None
        for k in range(n):
            if want is not None and k not in want:
                continue
            t, b, tb = beats(k, fps, bar_s)
            if b == 0:
                f = settle(centred(self.first), tb)
                value = "1"
            elif b in (1, 2):
                f = settle(self.mosaics[b - 1].copy(), tb)
                value = f"{self.counts[b - 1]:,}"
            elif b == 3:
                f = self.mosaics[2].copy()
                if tb >= beat / 2:                       # augmented copies sweep in on the off-beat
                    x = int(W * sr.ease_io((tb - beat / 2) / (beat * 0.42)))
                    f[:, :x] = self.mosaic_aug[:, :x]
                    if 0 < x < W:
                        cv2.line(f, (x, 0), (x, H), (255, 255, 255), 6)
                f = settle(f, tb)
                value = f"{int(self.counts[2] + (self.n_real - self.counts[2]) * sr.ease_io(tb / beat)):,}"
            else:                                        # bar 2: negatives
                f = self.dim.copy()
                e = int((t - bar_s) / (beat / 2) + 1e-6)      # eighth-note index 0..7
                for i, card in enumerate(self.cards[:min(8, e + 1)]):
                    since = (t - bar_s) - i * beat / 2
                    r, c = divmod(i, 4)
                    cx, cy = 240 + c * 480, 250 + r * 440
                    s = 1.0 + 0.12 * (1.0 - sr.ease(since / 0.12))
                    sz = int(400 * s)
                    im = cv2.resize(card, (sz, sz)) if sz != 400 else card.copy()
                    if since > 0.10:                      # struck out
                        g = sr.ease((since - 0.10) / 0.10)
                        im = (im.astype(np.float32) * (1 - 0.45 * g)).astype(np.uint8)
                        cv2.line(im, (0, 0), (int(sz * g), int(sz * g)), sr.RED, 12, cv2.LINE_AA)
                        cv2.line(im, (sz, 0), (int(sz - sz * g), int(sz * g)), sr.RED, 12, cv2.LINE_AA)
                        cv2.rectangle(im, (0, 0), (sz - 1, sz - 1), sr.RED, 6)
                    else:
                        cv2.rectangle(im, (0, 0), (sz - 1, sz - 1), (230, 230, 230), 3)
                    y0, x0 = cy - sz // 2, cx - sz // 2
                    f[y0:y0 + sz, x0:x0 + sz] = im
                value = None
            bottom_strip(f)
            chapter_tag(f, 3, "Training the detector", accent=(255, 255, 255), t=t)
            if value is not None:
                counter(f, value, "labelled images")
            else:
                shown = int(self.n_empty * min(1.0, (t - bar_s) / (bar_s * 0.9)))
                counter(f, f"{shown:,}", "images with no robot in them")
            yield k, f


# ---------------------------------------------------------------- chapter 4

def synth_dir() -> Path:
    """The labelled sim frames, unpacked once (data from team 3128's sim: never commit)."""
    d = CACHE / "synth_det_yolo"
    if not (d / "det_yolo" / "images").is_dir():
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SYNTH_TAR) as tf:
            tf.extractall(d, filter="data")
    return d / "det_yolo"


class SimTruth:
    """Bars 14-16. Bar 1: real above the sim of the same match, in sync; then every label
    snaps onto a sim frame and the position error readout drops. Bar 2: one frame under
    the 7 venue lighting presets, a flip every half beat. Bar 3: the camera jumps."""

    PRESETS = ["champs truss", "gym fluorescent", "gym dim", "gym blown out",
               "factory sodium", "arena stadium", "golden window light", "the real match"]
    SYNC_FRAME = 5940            # 60 fps frame of full_sim_vs_real.mp4 (match t ~ 99 s)

    def __init__(self):
        sheet = cv2.imread(str(LIGHT_SHEET))
        th, tw = sheet.shape[0] // 4, sheet.shape[1] // 2
        self.light = [cv2.resize(sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw], (W, H),
                                 interpolation=cv2.INTER_LANCZOS4)
                      for r in range(4) for c in range(2)]
        root = synth_dir()
        names = sorted(p.name for p in (root / "images").iterdir())
        rng = random.Random(4)
        rng.shuffle(names)

        def pick(view: str, n: int) -> list:
            out = []
            for nm in names:
                if not nm.endswith(f"_{view}.jpg"):
                    continue
                p = root / "images" / nm
                labs = read_labels(p)
                if sum(1 for l in labs if l[0] == 1) < 3:
                    continue
                im = cv2.imread(str(p))
                if im is None or not (55 < float(im.mean()) < 150):
                    continue
                out.append((im, labs))
                if len(out) == n:
                    break
            return out

        self.truth_im, self.truth_labs = max(pick("main", 6), key=lambda x: len(x[1]))
        self.cams = [pick("main", 8)[-1], pick("corner_red", 1)[0], pick("wide", 1)[0], pick("corner_blue", 1)[0]]
        self.cam_names = ["main camera", "corner camera", "wide shot", "corner camera"]

    def _boxed(self, im: np.ndarray, labs: list, g: float = 1.0, balls: bool = True) -> np.ndarray:
        big = fit_width(im)
        if g > 0:
            ov = big.copy()
            draw_boxes(ov, labs, classes=(0, 1, 3, 4) if balls else (1, 3, 4), thick=4, ball_thick=1)
            big = cv2.addWeighted(ov, g, big, 1 - g, 0) if g < 1 else ov
        return centred(big)

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        beat = bar_s / 4.0
        want = set(every) if every is not None else None
        cap = cv2.VideoCapture(str(SIM_VS_REAL))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.SYNC_FRAME)
        pos, last = self.SYNC_FRAME, None
        for k in range(n):
            t, b, tb = beats(k, fps, bar_s)
            if b < 2:                                    # keep the video moving even when skipping
                target = self.SYNC_FRAME + int(round(t * vfps))
                while pos <= target:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    last, pos = fr, pos + 1
            if want is not None and k not in want:
                continue
            value = label = None
            if b < 2 and last is not None:               # real above sim, main views only
                half = last.shape[1] // 2
                mh = int(last.shape[0] * 705 / 1080)
                f = np.full((H, W, 3), BG, np.uint8)
                rh = 438                                  # both rows clear of the bottom strip
                tw = int(rh * half / mh)
                for row, (x0, name) in enumerate(((half, "REAL"), (0, "SIM"))):
                    v = cv2.resize(last[:mh, x0:x0 + half], (tw, rh), interpolation=cv2.INTER_AREA)
                    y = 6 + row * (rh + 6)
                    f[y:y + rh, (W - tw) // 2:(W - tw) // 2 + tw] = v
                    lab = txt(name, sr.F_TITLE, 44)
                    sr.blend_rgba(f, lab, (W - tw) // 2 - lab.width - 28, y + rh // 2 - 26)
                f = settle(f, t)
            elif b < 4:                                  # truth snaps on
                since = t - 2 * beat
                f = settle(self._boxed(self.truth_im, self.truth_labs, sr.ease(since / 0.10)), since)
                if b == 2:
                    value, label = f"{len(self.truth_labs):,}", "exact labels in this frame, none drawn by hand"
                else:
                    g = sr.ease_io(tb / (beat * 0.6))
                    value, label = f"{0.38 + (0.10 - 0.38) * g:.2f} m", "position error, measured against sim truth"
            elif b < 8:                                  # lighting flips, every half beat
                e = min(7, int((t - bar_s) / (beat / 2) + 1e-6))
                f = self.light[e].copy()
                f[985:, :520] = cv2.GaussianBlur(f[985:, :520], (0, 0), 28)   # the sheet's own caption
                f = settle(f, (t - bar_s) - e * beat / 2, amount=0.04, dur=0.10)
                value, label = self.PRESETS[e], ("same frame, 7 venue lighting presets" if e < 7 else "2026 Curie, qualification 8")
            else:                                        # camera jumps, every beat
                i = min(3, b - 8)
                im, labs = self.cams[i]
                f = settle(self._boxed(im, labs, sr.ease(tb / 0.10), balls=False), tb)
                tt = (t - 2 * bar_s) / bar_s
                if tt < 0.75:
                    value, label = f"{int(2500 * sr.ease_io(tt / 0.72)):,}", "sim frames, random cameras: " + self.cam_names[i]
                else:
                    value, label = "11,897", "training images in all"
            bottom_strip(f)
            chapter_tag(f, 4, "Sim matches, exact truth", "3128 Aluminum Narwhals' Manta Simulation",
                        accent=(120, 255, 255), t=t)
            if value is not None:
                counter(f, value, label, size=60 if 4 <= b < 8 else 78)
            yield k, f
        cap.release()


class PreRendered:
    """A finished clip (a Blender shot with its own lower-bar titles) laid over a
    chapter's bars: reel.json "chapters"[key] = {"clip": path, "num": n, ...} swaps the
    chapter for it; drop "clip" to get the chapter back. The clip plays at its own
    speed from ``from_bar``. ``end_frame`` (a clip frame) makes the LAST bar end on
    that frame instead, a touch slower, so a move that starts just before the next
    bar line stays out of the cut."""

    def __init__(self, opts: dict):
        self.path = REPO / opts["clip"]
        self.num = opts.get("num")
        self.from_bar = float(opts.get("from_bar", 0.0))
        self.end_frame = opts.get("end_frame")
        self.accent = tuple(opts.get("accent", (255, 255, 255)))

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open clip {self.path}")
        cfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        dur = n / fps
        t_tail = max(0.0, dur - bar_s)                     # start of the chapter's last bar
        f_tail = (self.from_bar * bar_s + t_tail) * cfps
        want = set(every) if every is not None else None
        pos, img = -1, None
        try:
            for k in range(n):
                if want is not None and k not in want:
                    continue
                t = k / fps
                if self.end_frame is not None and t > t_tail:
                    cf = f_tail + (float(self.end_frame) - f_tail) * (t - t_tail) / (dur - t_tail)
                else:
                    cf = (self.from_bar * bar_s + t) * cfps
                i = max(0, min(last, int(round(cf))))
                if i < pos or i > pos + 30:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    pos = i - 1
                while pos < i:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    pos, img = pos + 1, fr
                if img is None:
                    raise RuntimeError(f"no frame {i} in {self.path}")
                f = img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                f = f.copy()
                if self.num is not None:                   # the chapter count, above the clip's own title
                    idx = txt(f"{int(self.num):02d} / {N_CHAPTERS:02d}", sr.F_MONO, 22,
                              fill=tuple(int(c) for c in self.accent[::-1]))
                    sr.blend_rgba(f, idx, 56, H - 166, sr.ease(t / 0.14))
                yield k, f
        finally:
            cap.release()


CHAPTERS = [
    (12, 14, "ch3", TrainingDetector),
    (14, 17, "ch4", SimTruth),
    (17, 20, "sim_wipe", PreRendered),      # reel.json "chapters"["sim_wipe"]["clip"]
    (37, 40, "cam_orbit", PreRendered),     # reel.json "chapters"["cam_orbit"]["clip"]
]


# ---------------------------------------------------------------- scouting data helpers

SCOUT = REPO / "data" / "demo_reel" / "sizzle_qm8" / "scouting"     # /scouting captures, team 3128
SCOUT_NEW = REPO / "data" / "demo_reel" / "f1_reel" / "scouting"    # Dec 6 recapture: live data, Parallax header
EXPORT = REPO / "data" / "exports" / "2026cur_scouting_export.json"
TEAM = "3128"
DATA_MATCH = "2026cur_qm8"          # the match whose paths the data beat draws
SITE_URL = "parallax.team2102.org"
ROUTINE = [(255, 170, 60), (60, 170, 255), (120, 230, 120), (80, 215, 255), (220, 120, 255)]   # BGR

_EXPORT = None


def export_doc() -> dict:
    global _EXPORT
    if _EXPORT is None:
        import json
        _EXPORT = json.loads(EXPORT.read_text())
    return _EXPORT


def field_radar(px_per_m: float):
    from web import hud_render
    from web.field.field_model import FieldModel
    from web.field.radar import Radar
    fm = FieldModel.load(hud_render.DEFAULT_FIELD_SEASON)
    return Radar(fm.length_m, fm.width_m, px_per_m=px_per_m, field_model=fm), fm


def glow_path(img: np.ndarray, px: np.ndarray, colour, thick: int = 4, gain: float = 0.35) -> None:
    """A path with a weak additive halo; the crisp core wins by max, so a pile of
    overlapping paths keeps its colours instead of burning out to white."""
    if len(px) < 2:
        return
    layer = np.zeros_like(img)
    cv2.polylines(layer, [np.round(px).astype(np.int32)], False, tuple(int(c) for c in colour), thick, cv2.LINE_AA)
    sr.glow_add(img, layer, sigma=5, gain=gain)


def panel(src: np.ndarray, frac: float, zoom: float = 0.0, to=None) -> np.ndarray:
    """A page capture fitted above the bottom strip, still by default (no punch-ins: Nick, Dec 6).
    ``to`` = (x0, y0, x1, y1) as fractions of the capture: push in until that region
    fills the area (the part of a dense page the bar is about, at a readable size)."""
    area_w, area_h = W - 60, H - 190 - 30
    sh, sw = src.shape[:2]
    s0 = min(area_w / sw, area_h / sh)
    if to is None:
        s1, c0, c1 = s0, (sw / 2, sh / 2), (sw / 2, sh / 2)
        s0 *= 1.0 - zoom
        g = sr.ease_io(frac)
    else:
        tw, th = (to[2] - to[0]) * sw, (to[3] - to[1]) * sh
        s1 = min(area_w / tw, area_h / th)
        c0, c1 = (sw / 2, sh / 2), ((to[0] + to[2]) / 2 * sw, (to[1] + to[3]) / 2 * sh)
        g = sr.ease_io((frac - 0.12) / 0.5)                    # hold wide, push, hold close
    s = s0 * (s1 / s0) ** g                                   # zoom in log space: constant-feeling speed
    cx, cy = c0[0] + (c1[0] - c0[0]) * g, c0[1] + (c1[1] - c0[1]) * g
    ox, oy = 30 + area_w / 2, 15 + area_h / 2
    M = np.array([[s, 0, ox - s * cx], [0, s, oy - s * cy]], np.float32)
    f = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    f[:15], f[15 + area_h:], f[:, :30], f[:, 30 + area_w:] = BG, BG, BG, BG     # keep it off the title strip
    return f


# ---------------------------------------------------------------- chapter 9

class AutoPaths:
    """Bars 34-36. Bar 1: one auto replayed from tracking. Bar 2: every auto of the team
    piles onto the field where it was driven, red-side runs swing round to the blue
    side, mirrored runs fold over, and the pile sorts into routines. Bar 3: the page."""

    def __init__(self):
        self.video = SCOUT / "auto_replay_q30.mp4"
        ap = next(e for e in export_doc()["envelopes"] if e["metric"] == "auto_paths")
        team = ap["teams"][TEAM]
        self.radar, fm = field_radar(90)
        self.base = self.radar.render([])
        L, Wd = fm.length_m, fm.width_m
        self.centre = np.array([L / 2, Wd / 2])
        self.paths = []
        for m in team["matches"]:
            pts = np.array([p[1:3] for p in m.get("points") or []], float)
            if len(pts) < 8:
                continue
            fold = pts.copy()
            if m.get("mirrored"):
                fold[:, 1] = Wd - fold[:, 1]
            self.paths.append({"own": pts, "fold": fold, "red": m.get("alliance") == "red",
                               "cluster": m.get("cluster")})
        self.n_runs, self.n_routines = team["n_with_path"], len(team["clusters"])
        self.panel_a = cv2.imread(str(SCOUT / "auto_panel.png"))
        self.panel_b = cv2.imread(str(SCOUT / "auto_panel_match_selected.png"))

    def _px(self, pts: np.ndarray) -> np.ndarray:
        return np.array([self.radar.field_to_pixel(p) for p in pts], np.float32)

    def _field(self, tl: float, beat: float) -> tuple:
        img = self.base.copy()
        n = len(self.paths)
        step = 2 * beat / n
        swing = sr.ease_io((tl - 2 * beat) / (beat * 0.8))          # red-side runs swing to the blue side
        fold = sr.ease_io((tl - 3 * beat) / (beat * 0.6))           # mirrored runs fold, routines colour in
        shown = 0
        for i, p in enumerate(self.paths):
            since = tl - i * step
            if since <= 0:
                continue
            shown += 1
            pts = p["own"] + (p["fold"] - p["own"]) * fold
            if p["red"] and swing < 1:
                a = np.pi * (1 - swing)
                R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                pts = self.centre + (pts - self.centre) @ R.T
            k = max(2, int(len(pts) * sr.ease(since / 0.45)))
            ally = np.array(sr.RED if p["red"] else sr.BLUE, float)
            routine = np.array(ROUTINE[p["cluster"] % len(ROUTINE)] if p["cluster"] is not None else (150, 150, 150), float)
            glow_path(img, self._px(pts[:k]), ally + (routine - ally) * fold, 4, gain=0.3)
        return img, shown, fold

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        beat = bar_s / 4.0
        want = set(every) if every is not None else None
        cap = cv2.VideoCapture(str(self.video))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        run_s = 6.67                                   # the replayed run inside the capture
        pos, last = 0, None
        for k in range(n):
            t = k / fps
            if t < bar_s:
                target = int(t / bar_s * run_s * vfps)
                while pos <= target:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    last, pos = fr, pos + 1
            if want is not None and k not in want:
                continue
            value = label = None
            if t < bar_s and last is not None:
                f = settle(cv2.resize(last, (W, H)) if last.shape[:2] != (H, W) else last.copy(), t)
                value, label = "Q30", "one autonomous run, replayed from tracking"
            elif t < 2 * bar_s:
                fld, shown, fold = self._field(t - bar_s, beat)
                f = np.full((H, W, 3), BG, np.uint8)
                y, x = 70, (W - fld.shape[1]) // 2
                f[y:y + fld.shape[0], x:x + fld.shape[1]] = fld
                f = settle(f, t - bar_s)
                if fold < 0.5:
                    value, label = str(shown), f"autonomous runs, team {TEAM}"
                else:
                    value, label = f"{self.n_routines} routines", f"{self.n_runs} runs, mirrored runs matched up"
            else:
                tl = t - 2 * bar_s
                src = self.panel_a if tl < 2 * beat else self.panel_b
                f = settle(panel(src, tl / bar_s), tl if tl < 2 * beat else tl - 2 * beat)
            bottom_strip(f)
            chapter_tag(f, 9, "Auto paths", accent=(255, 255, 120), t=t)
            if value is not None:
                counter(f, value, label)
            yield k, f
        cap.release()


# ---------------------------------------------------------------- scouting data + logo

class ScoutingData:
    """Bars 50-64 (15 bars; the two shooting-and-passing panels hold two bars each). Three calm bars: one robot's match draws on the field while the same points stream past as
    the export's JSON. Then /scouting, one panel per bar: shooting and passing first (the event ranking, the
    landscape chart, the team's own numbers, maps and charts), then pick-ups, movement, heatmaps, autos and
    the two ways out. Captures + numbers.json come from the live page (SCOUT_NEW; see its MANIFEST).

    No camera moves (Nick, Dec 6: no punch-ins): every panel sits still at a readable crop. The motion is on the
    data: the panel wipes in along its reading direction, an outline draws onto the row / dot / figure the bar
    is about, and the counter counts up."""

    DATA_BARS = 3
    HEADER = (0.585, 0.045, 1.0, 0.46)
    LINKS = [(0.8385, 0.0685, 0.8790, 0.0885), (0.8830, 0.0685, 0.9655, 0.0885)]   # Export JSON, RoboRecon (of the page)
    GOLD, CYAN = (60, 200, 255), (255, 230, 60)                  # BGR

    @staticmethod
    def panels(n: dict) -> list:
        """One dict per panel: img, crop (fractions of the capture), value + label (the counter), bars, wipe
        (direction the data reads in), marks [(kind, box as fractions of the crop, colour)], link, count."""
        sp, top = n["sp"], n["sp_top"]
        G, C = ScoutingData.GOLD, ScoutingData.CYAN
        P = lambda img, crop=None, value=None, label="", **kw: {      # noqa: E731
            "img": img, "crop": crop, "value": value, "label": label, "bars": 1, "wipe": "right", "marks": [],
            "link": None, "count": True, **kw}
        return [
            # the rankings panel inside the viewport capture: header + the first eleven rows, as far as Shoot s/m
            P("01_viewport_composite.png", (0.1417, 0.1130, 0.6519, 0.5122), f"{n['n_teams']} teams",
              f"ranked by points scored, {n['n_matches']} matches", wipe="down", bars=2,
              marks=[("box", (0.012, 0.172, 0.995, 0.236), G)]),
            # the whole landscape chart; the ring is on the fastest shooter (peak fire rate), sp_top
            P("fuel/sp_scatter_pts_rate.png", None, f"{top['team']}",
              f"peaks at {top['peak']:.0f} balls a second, {top['pts']:.0f} points a match", count=False,
              marks=[("ring", tuple(top["dot"]) + (0.030,), G)]),
            P("fuel/sp_panel.png", (0.0, 0.0, 1.0, 0.64), f"{sp['pts']:.0f}", f"points a match credited to {TEAM}",
              marks=[("box", (0.008, 0.085, 0.172, 0.245), G)]),
            P("fuel/sp_maps.png", None, f"{sp['shots']:.0f} + {sp.get('fed', sp['passes']):.0f}",
              "shots and balls fed a match, and where from",
              bars=2),
            P("fuel/sp_charts.png", (0.40, 0.0, 1.0, 1.0), f"{sp['shoot_dist_m']:.1f} m", f"{TEAM}'s average shot, from the hub",
              wipe="up", count=False),
            P("fuel/fh_drill.png", None, f"{n['harvest']['balls']:.0f}", "balls picked up a match"),
            P("rank_movement_top.png", (0.0, 0.0, 0.60, 0.56), f"#{n['movement']['rank']} of {n['movement']['n']}",
              f"movement, team {TEAM}", wipe="down", count=False),
            P("heat_panel_default.png", (0, 0.0, 1.0, 0.535), None, f"where {TEAM} drives, shift by shift", wipe="down"),
            P("auto_panel.png", None, f"{n['autos']['routines']} routines", f"from {n['autos']['runs']} autonomous runs"),
            P("01_viewport_composite.png", ScoutingData.HEADER, "Export JSON", "every match, every path, schema v3",
              bars=0.5, link=0, count=False, wipe="down"),
            P("01_viewport_composite.png", ScoutingData.HEADER, "RoboRecon", "pushed straight into the scouting app",
              bars=0.5, link=1, count=False, wipe=None),
        ]

    def _fit(self, i: int):
        """Panel i's capture, cropped and fitted above the bottom strip: (frame, x0, y0, scale, w, h). Static."""
        if i not in self._fits:
            pn = self.PANELS[i]
            src = self.imgs[pn["img"]]
            if pn["crop"]:
                h, w = src.shape[:2]
                c = pn["crop"]
                src = src[int(c[1] * h):int(c[3] * h), int(c[0] * w):int(c[2] * w)]
            sh, sw = src.shape[:2]
            area_w, area_h = W - 60, H - 190 - 30
            sc = min(area_w / sw, area_h / sh)
            dw, dh = int(round(sw * sc)), int(round(sh * sc))
            x0, y0 = 30 + (area_w - dw) // 2, 15 + (area_h - dh) // 2
            f = np.full((H, W, 3), BG, np.uint8)
            f[y0:y0 + dh, x0:x0 + dw] = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            self._fits[i] = (f, x0, y0, sc, dw, dh)
        return self._fits[i]

    @staticmethod
    def _wipe(f: np.ndarray, box, direction: str, g: float, soft: int = 90) -> np.ndarray:
        """The panel inside `box` revealed from the background along `direction` (g 0..1)."""
        if g >= 1.0:
            return f.copy()
        x0, y0, w, h = box
        out = np.full_like(f, BG)
        n = h if direction in ("down", "up") else w
        edge = g * (n + soft)
        a = np.clip((edge - np.arange(n, dtype=np.float32)) / soft, 0, 1)
        if direction in ("up", "left"):
            a = a[::-1]
        a = a[:, None, None] if direction in ("down", "up") else a[None, :, None]
        reg = f[y0:y0 + h, x0:x0 + w].astype(np.float32)
        out[y0:y0 + h, x0:x0 + w] = (np.float32(BG) + (reg - np.float32(BG)) * a).astype(np.uint8)
        return out

    @staticmethod
    def _mark(f: np.ndarray, kind: str, geo, colour, fit, g: float) -> None:
        """An outline that draws on (g 0..1): a box traced from its top-left corner, or a ring swept round."""
        if g <= 0:
            return
        _, x0, y0, _sc, dw, dh = fit
        if kind == "ring":
            c = (int(x0 + geo[0] * dw), int(y0 + geo[1] * dh))
            cv2.ellipse(f, c, (int(geo[2] * dw),) * 2, -90, 0, 360 * g, colour, 4, cv2.LINE_AA)
            return
        ax, ay, bx, by = int(x0 + geo[0] * dw), int(y0 + geo[1] * dh), int(x0 + geo[2] * dw), int(y0 + geo[3] * dh)
        pts = [(ax, ay), (bx, ay), (bx, by), (ax, by), (ax, ay)]
        lens = [abs(pts[j + 1][0] - pts[j][0]) + abs(pts[j + 1][1] - pts[j][1]) for j in range(4)]
        left = g * sum(lens)
        for j in range(4):
            if left <= 0:
                break
            u = min(1.0, left / lens[j])
            q = (int(pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u), int(pts[j][1] + (pts[j + 1][1] - pts[j][1]) * u))
            cv2.line(f, pts[j], q, colour, 4, cv2.LINE_AA)
            left -= lens[j]

    @staticmethod
    def _counting(value: str, g: float) -> str:
        """`value` with each number counted up from zero (g 0..1), keeping its decimals."""
        import re
        if g >= 1.0:
            return value
        return re.sub(r"\d+(?:\.\d+)?", lambda m: f"{float(m.group()) * g:.{len(m.group().split('.')[1]) if '.' in m.group() else 0}f}", value)

    def __init__(self):
        doc = export_doc()
        self.radar, fm = field_radar(70)
        self.base = self.radar.render([])
        m = next(x for x in doc["matches"] if x["match_key"] == DATA_MATCH)
        self.match = m
        self.robots = []
        for r in m["robots"]:
            p = r.get("path") or {}
            if not p.get("x"):
                continue
            self.robots.append({"team": str(r["team_number"]), "alliance": r["alliance"],
                                "t": p["t"], "xy": np.array(list(zip(p["x"], p["y"])), float),
                                "cams": p.get("cams") or [0] * len(p["x"])})
        self.me = next(r for r in self.robots if r["team"] == TEAM)
        self.px = np.array([self.radar.field_to_pixel(p) for p in self.me["xy"]], np.float32)
        self.n_matches, self.n_teams = len(doc["matches"]), len(doc["envelopes"][0]["teams"])
        self.head = ['{', f'  "schema": "{doc["schema"]}",', f'  "schema_version": {doc["schema_version"]},',
                     f'  "match_key": "{m["match_key"]}",', f'  "team_number": {TEAM},',
                     f'  "alliance": "{self.me["alliance"]}",', '  "path": [']
        self.head = [h[2:] for h in self.head[1:-1]] + ['"path": {', '    "t":     "x":    "y":  "cams":']
        import json
        self.PANELS = self.panels(json.loads((SCOUT_NEW / "numbers.json").read_text()))
        self.starts = [sum(p["bars"] for p in self.PANELS[:i]) for i in range(len(self.PANELS))]   # bars after the data beat
        self.imgs, self._fits = {}, {}
        for name in {p["img"] for p in self.PANELS}:
            self.imgs[name] = cv2.imread(str((SCOUT_NEW if (SCOUT_NEW / name).exists() else SCOUT) / name))

    def _data(self, tl: float, bar_s: float) -> tuple:
        f = np.full((H, W, 3), BG, np.uint8)
        fld = self.base.copy()
        n = len(self.px)
        solo = (self.DATA_BARS - 1) * bar_s
        k = max(2, int(n * sr.ease_io(tl / solo)))
        every = sr.ease_io((tl - solo) / (bar_s * 0.5))               # last data bar: all six robots
        if every > 0:
            for r in self.robots:
                if r is self.me:
                    continue
                px = np.array([self.radar.field_to_pixel(p) for p in r["xy"]], np.float32)
                col = np.array(sr.RED if r["alliance"] == "red" else sr.BLUE, float) * (0.75 * every)
                glow_path(fld, px, col, 2, gain=0.2)
        glow_path(fld, self.px[:k], (255, 190, 90), 3, gain=0.6)
        hx, hy = self.px[k - 1]
        cv2.circle(fld, (int(hx), int(hy)), 9, (255, 255, 255), -1, cv2.LINE_AA)
        y0, x0 = 150, 56
        f[y0:y0 + fld.shape[0], x0:x0 + fld.shape[1]] = fld
        # the same points as text: the export's columns (t, x, y, cams), newest at the bottom
        tx = x0 + fld.shape[1] + 46
        for j, ln in enumerate(self.head):
            sr.blend_rgba(f, txt(ln, sr.F_MONO, 20, fill=(150, 165, 190)), tx, 150 + j * 26)
        rows, y1 = 21, 150 + len(self.head) * 26 + 8
        for j, i in enumerate(range(max(0, k - rows), k)):
            x, y = self.me["xy"][i]
            ln = f'{self.me["t"][i]:9.2f},{x:8.2f},{y:7.2f},{self.me["cams"][i]:5d},'
            a = 0.25 + 0.75 * (j + 1) / min(rows, k)
            sr.blend_rgba(f, txt(ln, sr.F_MONO, 20, fill=(215, 225, 240)), tx, y1 + j * 26, a)
        if every > 0.5:
            return f, f"{self.n_matches}", f"matches in the export, {self.n_teams} teams"
        return f, f"{k:,}", f"points, team {TEAM}, one match"

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        want = set(every) if every is not None else None
        for k in range(n):
            if want is not None and k not in want:
                continue
            t = k / fps
            if t < self.DATA_BARS * bar_s:
                f, value, label = self._data(t, bar_s)
            else:
                b = (t - self.DATA_BARS * bar_s) / bar_s + 1e-6
                i = max(j for j, st in enumerate(self.starts) if st <= b)
                tl = t - (self.DATA_BARS + self.starts[i]) * bar_s
                pn = self.PANELS[i]
                fit = self._fit(i)
                value, label = pn["value"], pn["label"]
                f = self._wipe(fit[0], (fit[1], fit[2], fit[4], fit[5]), pn["wipe"], sr.ease_io(tl / 0.55)) if pn["wipe"] else fit[0].copy()
                for kind, geo, colour in pn["marks"]:
                    self._mark(f, kind, geo, colour, fit, sr.ease_io((tl - 0.6) / 0.45))
                if pn["link"] is not None:                           # outline the link this beat is about
                    c, l = pn["crop"], self.LINKS[pn["link"]]
                    cw, chh = c[2] - c[0], c[3] - c[1]
                    geo = ((l[0] - c[0]) / cw - 0.012, (l[1] - c[1]) / chh - 0.022, (l[2] - c[0]) / cw + 0.012, (l[3] - c[1]) / chh + 0.022)
                    self._mark(f, "box", geo, self.CYAN, fit, sr.ease_io((tl - (0.45 if pn["wipe"] else 0.0)) / 0.3))
                if value and pn["count"]:
                    value = self._counting(value, sr.ease((tl - 0.15) / 0.7))
            bottom_strip(f)
            chapter_tag(f, "THE OUTPUT", "Scouting data", accent=(255, 120, 255), t=t)
            if value is not None or label:
                counter(f, value or "", label or "")
            yield k, f


class LogoOut:
    """Bar 57 to the end: the wordmark resolves on the final chord, the byline and the site URL under it,
    then everything fades with the music."""

    def frames(self, n: int, fps: int, bar_s: float, every=None):
        import f1_reel
        wm = f1_reel.Wordmark()
        want = set(every) if every is not None else None
        dur = n / fps
        url = txt(SITE_URL, sr.F_SEMI, 38, fill=(205, 210, 220))
        by = f1_reel.byline_rgba()
        for k in range(n):
            if want is not None and k not in want:
                continue
            t = k / fps
            g = 1.0 - (1.0 - min(1.0, t / (bar_s * 0.9))) ** 3
            fade = 1.0 - sr.ease_io((t - (dur - 2.2 * bar_s)) / (1.8 * bar_s))
            f = wm.frame(5.0 + (1.0 - 5.0) * g, 0.25 * (1.0 - g), 0.94 + 0.06 * g, sr.ease(t / 0.5) * fade)
            sr.blend_rgba(f, by, (W - by.width) // 2, H // 2 + f1_reel.BYLINE_Y, sr.ease((t - 0.6 * bar_s) / 0.6) * fade)
            sr.blend_rgba(f, url, (W - url.width) // 2, H // 2 + f1_reel.BYLINE_Y + by.height + 26, sr.ease((t - bar_s) / 0.6) * fade)
            yield k, f


CHAPTERS += [
    (40, 43, "ch9", AutoPaths),
    (50, 65, "scout", ScoutingData),
    (65, 71.5, "logo_out", LogoOut),
]


# Match-dependent chapters live in their own modules (they take the loaded match:
# ``needs_ctx = True`` and ``__init__(self, ctx, opts)``, opts = reel.json "chapters"[key]).
import importlib  # noqa: E402

for _mod in ("f1_ch_calib", "f1_ch_track", "f1_ch_fuel"):
    try:
        CHAPTERS += importlib.import_module(_mod).CHAPTERS
    except ModuleNotFoundError as e:
        if e.name != _mod:
            raise
