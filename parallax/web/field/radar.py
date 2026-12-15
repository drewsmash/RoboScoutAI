"""Top-down field map: exact structure footprints + track-state rendering.

With a field model whose season has an AdvantageScope 2D drawing
(web/field/field2d.py), the map is that drawing cropped to the field plus a
small margin (walls + driver-station edge). Without one, it falls back to a
plain carpet with structure footprints from overlay_geometry.structure_footprints
— the same CAD-derived placements the /calibrate overlay draws.

Per-track rendering encodes tracking state for replay review:
  solid dot            visible, main-camera-backed position
  hollow / faded dot   coasting (occluded or missed)
  dashed outer ring    position currently sourced from corner cameras only
  fading polyline      recent filtered positions (~2 s trail)
  label                team number, slot id fallback
"""
from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np

from web.field.field2d import field2d_for_layout, field2d_image
from web.field.occlusion import hub_prisms
from web.field.overlay_geometry import structure_footprints


@dataclass
class RadarTrack:
    pos: tuple
    alliance: str | None = None
    team: str | None = None
    slot_id: int | None = None
    state: str = "visible"       # "visible" | "coasting"
    corner_only: bool = False
    trail: tuple = ()            # oldest-first recent positions

_BG = 235
# Margin (m) of the drawing shown around the field rect: walls + driver-station edge.
_IMAGE_MARGIN_M = 0.45
_ALLIANCE = {"blue": (255, 120, 0), "red": (0, 0, 255), None: (150, 150, 150)}
# Scouted (Manta) ghost routes: a wide, translucent band the crisp live trail rides
# on top of. 4x the 2px live stroke, blended at half opacity.
_REF_WIDTH = 8
_REF_ALPHA = 0.5
# Match the /calibrate overlay legend: cyan hubs, orange bumps,
# magenta towers, pink trenches (BGR).
_STRUCTURE = {
    "hubs": (200, 200, 0),
    "bumps": (0, 140, 230),
    "towers": (200, 0, 200),
    "trenches": (180, 170, 230),
    "reefs": (200, 200, 0),       # 2025
}


def _smooth_arc(points, step_m: float = 0.10, sigma_m: float = 0.40):
    """Low-pass a grid-quantized polyline into flowing arcs.

    Manta paths are drawn as axis-aligned grid steps (up/right/down/right ...), so
    corner-cutting alone leaves a wavy staircase. Grid quantization is high-frequency
    noise (~0.17 m wavelength) riding on the real multi-meter trajectory: resampling
    to uniform arc-length spacing and Gaussian-smoothing the coordinates (sigma_m
    between the two scales) cancels the axis-aligned oscillation and yields arcs,
    while genuine turns survive. The true endpoints are pinned so the start/end
    markers stay put.
    """
    p = np.asarray(points, float)
    if len(p) < 3:
        return [(float(x), float(y)) for x, y in p]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-6:
        return [(float(x), float(y)) for x, y in p]
    # Resample at uniform arc length so sigma means the same everywhere.
    m = max(int(total / step_m) + 1, 3)
    su = np.linspace(0.0, total, m)
    rx = np.interp(su, s, p[:, 0])
    ry = np.interp(su, s, p[:, 1])
    # Gaussian kernel, sigma in resampled-point units; edge-pad so ends hold.
    sigma = max(sigma_m / step_m, 0.5)
    rad = max(int(round(3 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    k /= k.sum()
    sx = np.convolve(np.pad(rx, rad, mode="edge"), k, mode="valid")
    sy = np.convolve(np.pad(ry, rad, mode="edge"), k, mode="valid")
    sx[0], sy[0] = p[0]
    sx[-1], sy[-1] = p[-1]
    return list(zip(sx.tolist(), sy.tolist()))


class Radar:
    def __init__(self, field_length: float, field_width: float,
                 px_per_m: float = 56, field_model=None):
        self.L, self.W, self.s = field_length, field_width, px_per_m
        self.w = round(field_length * px_per_m)
        self.h = round(field_width * px_per_m)
        # Pixel offset of field (0, W) — non-zero only when the drawing's margin shows.
        self.ox = self.oy = 0.0
        self.field_image = None          # drawing name when the base is the image
        base = None
        if field_model is not None:
            base = self._image_base(getattr(field_model, "season", ""))
        if base is None:
            footprints = None
            if field_model is not None:
                try:
                    footprints = structure_footprints(field_model, hub_prisms(field_model))
                except Exception:
                    footprints = None
            base = self._render_base(footprints)
        self._base = base
        self._fuel_base: np.ndarray | None = None
        self._set_tones(base)
        # Optional scouted reference routes (e.g. Manta auto paths), precomputed
        # to pixels once — they are static for the whole match.
        self._reference: list[dict] = []

    def field_to_pixel(self, xy) -> tuple:
        # WPILib field coordinates use +Y across the field. For the observer HUD,
        # draw +Y upward on screen so the map matches the main broadcast view.
        return (self.ox + xy[0] * self.s, self.oy + (self.W - xy[1]) * self.s)

    def _poly_px(self, poly) -> np.ndarray:
        return np.array([self.field_to_pixel(p) for p in poly], np.int32)

    def _image_base(self, layout_stem: str):
        """Crop the AdvantageScope drawing to the field rect + margin and scale it
        to px_per_m. Sets w/h/ox/oy. None when the season has no drawing."""
        meta = field2d_for_layout(layout_stem)
        if not meta:
            return None
        src = field2d_image(meta["image_path"])
        if src is None:
            return None
        (tlx, tly), (brx, bry) = meta["field_top_left_px"], meta["field_bottom_right_px"]
        # Image px per metre, mapping the drawing's field rect onto THIS model's L x W.
        kx, ky = (brx - tlx) / self.L, (bry - tly) / self.W
        ih, iw = src.shape[:2]
        x0 = max(0, int(np.floor(tlx - _IMAGE_MARGIN_M * kx)))
        y0 = max(0, int(np.floor(tly - _IMAGE_MARGIN_M * ky)))
        x1 = min(iw, int(np.ceil(brx + _IMAGE_MARGIN_M * kx)))
        y1 = min(ih, int(np.ceil(bry + _IMAGE_MARGIN_M * ky)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        w = round((x1 - x0) * self.s / kx)
        h = round((y1 - y0) * self.s / ky)
        img = cv2.resize(src[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
        # Canvas px per image px (== s/k up to rounding), so the offsets are exact.
        self.ox = (tlx - x0) * w / (x1 - x0)
        self.oy = (tly - y0) * h / (y1 - y0)
        self.w, self.h = w, h
        self.field_image = meta["name"]
        self._draw_corner_labels(img, outline=True)
        return img

    def _set_tones(self, base: np.ndarray) -> None:
        """Background tone + label colours, chosen from the base's luminance so the
        light fallback looks as before and the dark drawing gets light labels."""
        if self.field_image:
            self._bg = base.reshape(-1, 3).mean(axis=0)
        else:
            self._bg = np.full(3, float(_BG))
        lum = float(0.114 * self._bg[0] + 0.587 * self._bg[1] + 0.299 * self._bg[2])
        self._dark = lum < 150
        if self._dark:
            self._text_fg, self._text_bg = (250, 250, 250), (15, 15, 15)
            self._ring = (245, 245, 245)       # visible-dot outline
            self._corner_ring = (225, 225, 225)
            self._legend = (225, 225, 225)
        else:
            self._text_fg, self._text_bg = (20, 20, 20), (250, 250, 250)
            self._ring = (20, 20, 20)
            self._corner_ring = (60, 60, 60)
            self._legend = (90, 90, 90)

    def _draw_corner_labels(self, img, outline: bool = False) -> None:
        for text, org, col in (("BLUE", (8, 18), _ALLIANCE["blue"]),
                               ("RED", (self.w - 48, 18), _ALLIANCE["red"])):
            if outline:
                # On the drawing: a dark tab behind lightened alliance text.
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                x = min(org[0], self.w - tw - 6)
                cv2.rectangle(img, (x - 4, org[1] - th - 4), (x + tw + 3, org[1] + 4),
                              (20, 20, 20), -1)
                col = tuple(min(255, c + 70) for c in col)
                org = (x, org[1])
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        col, 1, cv2.LINE_AA)

    def _render_base(self, footprints) -> np.ndarray:
        img = np.full((self.h, self.w, 3), _BG, np.uint8)
        cv2.rectangle(img, (0, 0), (self.w - 1, self.h - 1), (80, 80, 80), 2)
        cv2.line(img, (self.w // 2, 0), (self.w // 2, self.h), (185, 185, 185), 2)

        for kind, polys in (footprints or {}).items():
            color = _STRUCTURE.get(kind, (120, 120, 120))
            for poly in polys:
                pts = self._poly_px(poly)
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
                cv2.polylines(img, [pts], True, color, 2)

        self._draw_corner_labels(img)
        return img

    def set_reference_paths(self, paths) -> None:
        """Store scouted reference routes (``MantaAutoPath``-like: ``alliance``,
        ``team_number``, ``path_m`` in field meters) to draw as ghost routes."""
        self._reference = []
        for p in paths or []:
            # Smooth the grid-quantized human path in meter space before projecting.
            smoothed = _smooth_arc(list(getattr(p, "path_m", ())))
            pts = [self.field_to_pixel(xy) for xy in smoothed]
            if len(pts) < 1:
                continue
            self._reference.append({
                "alliance": getattr(p, "alliance", None),
                "team": str(p.team_number) if getattr(p, "team_number", None) else None,
                "pts_px": pts,
            })

    def _get_fuel_base(self) -> np.ndarray:
        """Base field image with static painted starting fuel neutralised to carpet
        grey, so live floor-fuel heatmaps don't clash with printed pre-match balls."""
        if self._fuel_base is not None:
            return self._fuel_base
        img = self._base.copy()
        if self.field_image:
            x0, y1 = self.field_to_pixel((0.0, 0.0))
            x1, y0 = self.field_to_pixel((self.L, self.W))
            ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
            ix1, iy1 = min(self.w, int(round(x1))), min(self.h, int(round(y1)))
            roi = img[iy0:iy1, ix0:ix1]
            if roi.size:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                # Static yellow fuel balls on AdvantageScope 2026_field2d carpet
                y_mask = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38)
                          & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 70))
                if y_mask.any():
                    # Estimate carpet tone from low-saturation mid-luminance pixels
                    carpet_mask = (hsv[:, :, 1] < 25) & (hsv[:, :, 2] > 60) & (hsv[:, :, 2] < 170)
                    carpet_bgr = (
                        np.median(roi[carpet_mask], axis=0).astype(np.uint8)
                        if carpet_mask.any() else np.array([128, 128, 128], np.uint8)
                    )
                    # Dilate slightly to catch dark outlines between painted balls
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    y_dil = cv2.dilate(y_mask.astype(np.uint8), k) > 0
                    roi[y_dil] = carpet_bgr
        self._fuel_base = img
        return self._fuel_base

    def _draw_floor_fuel(self, img: np.ndarray, floor_fuel: dict) -> None:
        """Draw two-scale perceptual floor-fuel heatmap + tiered cluster contours.

        Separates three visual regimes cleanly against the grey carpet:
          * Clear (local density < 0.015): 0% alpha (bare carpet).
          * Low / scattered (0.015 .. 0.12): distinct translucent warm teal-gold
            wash + crisp subtle golden speckles where individual balls sit +
            dashed outline for broad sparse regions.
          * Dense piles (>= 0.12): vivid amber-gold / bright yellow hotspot +
            solid outline.
        """
        density = floor_fuel.get("density")
        if density is not None:
            d = np.clip(np.asarray(density, np.float32), 0.0, 1.0)
            x0, y1 = self.field_to_pixel((0.0, 0.0))
            x1, y0 = self.field_to_pixel((self.L, self.W))
            ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
            ix1, iy1 = min(self.w, int(round(x1))), min(self.h, int(round(y1)))
            fw, fh = ix1 - ix0, iy1 - iy0
            if fw > 2 and fh > 2 and d.size:
                # 1) Regional ~1 m^2 wash on capped density (cap=0.25 prevents dense piles
                #    from casting wide halos onto clear carpet while preserving scattered fuel)
                cell_m = float(self.L) / max(d.shape[1], 1)
                sig_sparse = 0.50 / max(cell_m, 0.05)
                d_sparse = cv2.GaussianBlur(np.minimum(d, 0.25), (0, 0),
                                            sigmaX=sig_sparse, sigmaY=sig_sparse)
                # 2) Sharp dense layer (narrow sigma=0.22 m keeps pile boundaries crisp)
                sig_dense = 0.22 / max(cell_m, 0.05)
                d_dense = cv2.GaussianBlur(d, (0, 0), sigmaX=sig_dense, sigmaY=sig_dense)

                sp_up = cv2.resize(np.flipud(d_sparse), (fw, fh), interpolation=cv2.INTER_LINEAR)
                dn_up = cv2.resize(np.flipud(d_dense), (fw, fh), interpolation=cv2.INTER_LINEAR)
                sharp_up = cv2.resize(np.flipud(d), (fw, fh), interpolation=cv2.INTER_LINEAR)

                # Map regimes onto t in [0, 1]:
                #   clear (sp < 0.015 & dn < 0.08): t = 0 (bare carpet)
                #   sparse wash (sp 0.015..0.12):   t in (0, 0.45]
                #   dense pile  (dn 0.12..0.80):    t in [0.45, 1.0]
                t_sp = np.clip((sp_up - 0.015) / 0.11, 0.0, 1.0) ** 0.70 * 0.45
                t_dn = np.where(dn_up >= 0.09,
                                0.38 + 0.62 * np.clip((dn_up - 0.09) / 0.65, 0.0, 1.0) ** 0.80,
                                0.0)
                t_dot = np.clip((sharp_up - 0.06) / 0.55, 0.0, 1.0) ** 0.75 * 0.65
                t = np.maximum(np.maximum(t_sp, t_dn), t_dot)

                # Two-stop BGR ramp:
                #   sparse (t: 0 -> 0.50): soft yellow-green / olive-gold (45, 200, 175) -> (20, 225, 245)
                #   dense  (t: 0.50 -> 1): bright gold -> vivid orange-yellow (0, 185, 255)
                low_w = np.clip(t * 2.0, 0.0, 1.0)
                hi_w = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
                heat = np.zeros((fh, fw, 3), np.float32)
                heat[:, :, 0] = np.where(t <= 0.5, 45.0 - 25.0 * low_w, 20.0 * (1.0 - hi_w))
                heat[:, :, 1] = np.where(t <= 0.5, 195.0 + 35.0 * low_w, 230.0 - 35.0 * hi_w)
                heat[:, :, 2] = np.where(t <= 0.5, 170.0 + 75.0 * low_w, 245.0 + 10.0 * hi_w)

                # Steep initial visibility ramp so low-density is clearly distinct from bare carpet
                alpha = np.where(t > 0.01, 0.16 + 0.56 * np.power(t, 0.75), 0.0)
                alpha = np.clip(alpha, 0.0, 0.72)[:, :, None]
                roi = img[iy0:iy1, ix0:ix1].astype(np.float32)
                img[iy0:iy1, ix0:ix1] = np.clip(
                    roi * (1.0 - alpha) + heat * alpha, 0, 255
                ).astype(np.uint8)

        for c in floor_fuel.get("clusters") or ():
            pts = c.get("contour_m") or ()
            if len(pts) < 3:
                continue
            tier = c.get("tier", "dense")
            poly = [self.field_to_pixel(p) for p in pts]
            if tier == "sparse":
                for i in range(len(poly)):
                    self._dashed_line(img, poly[i], poly[(i + 1) % len(poly)],
                                      (50, 210, 220), thickness=1, on=6, off=5)
            else:
                arr = np.array(poly, np.int32)
                cv2.polylines(img, [arr], True, (25, 240, 255), 2, cv2.LINE_AA)

    def _draw_pieces(self, img: np.ndarray, pieces) -> None:
        """Draw individual tracked floor game pieces (e.g. fuel balls) as crisp
        markers underneath robots. Solid gold = live sighting; hollow ring = occluded."""
        for p in pieces or ():
            if isinstance(p, dict):
                x, y = p.get("x"), p.get("y")
                state = p.get("state", "visible")
            else:
                x, y = getattr(p, "x", None), getattr(p, "y", None)
                state = "occluded" if getattr(p, "missed", 0) > 0 else "visible"
            if x is None or y is None:
                continue
            u, v = self.field_to_pixel((float(x), float(y)))
            c = (int(round(u)), int(round(v)))
            r = max(3, int(round(0.085 * self.s)))
            if state == "occluded":
                cv2.circle(img, c, r, (40, 175, 200), 1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, r + 1, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(img, c, r, (25, 230, 255), -1, cv2.LINE_AA)

    def _draw_launches(self, img: np.ndarray, launches) -> None:
        """Draw active shooting/passing directional arcs from robots to their targets."""
        for ln in launches or ():
            act = ln.get("action")
            if act not in ("shooting", "passing"):
                continue
            tgt = ln.get("target")
            if not tgt or len(tgt) < 2:
                continue
            p0 = self.field_to_pixel((float(ln["x"]), float(ln["y"])))
            p1 = self.field_to_pixel((float(tgt[0]), float(tgt[1])))
            # Trim endpoints slightly so arrows start at robot edge & stop at hub rim
            v = np.array([p1[0] - p0[0], p1[1] - p0[1]], float)
            dist = float(np.hypot(v[0], v[1]))
            if dist < 12.0:
                continue
            u = v / dist
            a = (p0[0] + u[0] * 11.0, p0[1] + u[1] * 11.0)
            b = (p1[0] - u[0] * 10.0, p1[1] - u[1] * 10.0)
            if act == "shooting":
                # Solid bright orange-gold shot stream + outer halo ring on shooter
                cv2.arrowedLine(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                                (20, 20, 20), 4, cv2.LINE_AA, tipLength=0.14)
                cv2.arrowedLine(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                                (0, 185, 255), 2, cv2.LINE_AA, tipLength=0.14)
                cv2.circle(img, (int(p0[0]), int(p0[1])), 13, (0, 185, 255), 2, cv2.LINE_AA)
            else:
                # Dashed cyan-gold passing arc + cyan ring on passer
                self._dashed_line(img, a, b, (20, 20, 20), thickness=3, on=8, off=6)
                self._dashed_line(img, a, b, (240, 230, 40), thickness=2, on=8, off=6)
                cv2.arrowedLine(img,
                                (int(b[0] - u[0] * 14.0), int(b[1] - u[1] * 14.0)),
                                (int(b[0]), int(b[1])),
                                (240, 230, 40), 2, cv2.LINE_AA, tipLength=0.55)
                cv2.circle(img, (int(p0[0]), int(p0[1])), 13, (240, 230, 40), 2, cv2.LINE_AA)

    def render(self, tracks, floor_fuel: dict | None = None,
               pieces=None, launches=None) -> np.ndarray:
        use_clean = floor_fuel is not None or pieces is not None
        img = (self._get_fuel_base() if use_clean else self._base).copy()
        if floor_fuel is not None:
            self._draw_floor_fuel(img, floor_fuel)
        if pieces:
            self._draw_pieces(img, pieces)
        if self._reference:
            # Ghost routes go on a separate layer blended at half opacity, so they
            # read as a translucent band the crisp live trail rides on top of.
            overlay = img.copy()
            for ref in self._reference:
                self._draw_reference_path(overlay, ref)
            cv2.addWeighted(overlay, _REF_ALPHA, img, 1 - _REF_ALPHA, 0, img)
            # Labels drawn after the blend, at full opacity, so they stay legible.
            for ref in self._reference:
                self._draw_reference_label(img, ref)
            self._draw_reference_legend(img)
        for t in tracks:
            self._draw_trail(img, t)
        if launches:
            self._draw_launches(img, launches)
        for t in tracks:
            self._draw_track(img, t)
        return img

    @staticmethod
    def _dashed_line(img, a, b, color, thickness=2, on=9, off=5) -> None:
        a = np.asarray(a, float)
        d = np.asarray(b, float) - a
        length = float(np.hypot(d[0], d[1]))
        if length < 1e-6:
            return
        step = d / length
        pos = 0.0
        while pos < length:
            end = min(pos + on, length)
            p0 = a + step * pos
            p1 = a + step * end
            cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                     color, thickness, cv2.LINE_AA)
            pos = end + off

    def _draw_reference_path(self, img, ref: dict) -> None:
        pts = ref["pts_px"]
        color = _ALLIANCE.get(ref["alliance"], _ALLIANCE[None])
        for i in range(len(pts) - 1):
            self._dashed_line(img, pts[i], pts[i + 1], color,
                              thickness=_REF_WIDTH, on=16, off=10)
        start = (int(pts[0][0]), int(pts[0][1]))
        cv2.circle(img, start, 8, color, 2, cv2.LINE_AA)      # start: open ring
        end = (int(pts[-1][0]), int(pts[-1][1]))
        cv2.drawMarker(img, end, color, cv2.MARKER_TILTED_CROSS, 16, 3, cv2.LINE_AA)

    def _draw_reference_label(self, img, ref: dict) -> None:
        if not ref["team"]:
            return
        x, y = ref["pts_px"][0]
        org = (int(x) + 10, int(y) - 8)
        color = _ALLIANCE.get(ref["alliance"], _ALLIANCE[None])
        # Alliance-coloured text needs a light halo on either background.
        cv2.putText(img, ref["team"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (250, 250, 250), 3, cv2.LINE_AA)
        cv2.putText(img, ref["team"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color, 1, cv2.LINE_AA)

    def _draw_reference_legend(self, img) -> None:
        org = (8, self.h - 8)
        if self._dark:
            cv2.putText(img, "- - scouted (Manta)", org, cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, self._text_bg, 3, cv2.LINE_AA)
        cv2.putText(img, "- - scouted (Manta)", org, cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, self._legend, 1, cv2.LINE_AA)

    def _draw_trail(self, img, t: RadarTrack) -> None:
        trail = list(t.trail or ())
        if len(trail) < 2:
            return
        color = np.array(_ALLIANCE.get(t.alliance, _ALLIANCE[None]), float)
        bg = np.asarray(self._bg, float)
        n = len(trail)
        for i in range(n - 1):
            a = self.field_to_pixel(trail[i])
            b = self.field_to_pixel(trail[i + 1])
            # Older segments fade toward the carpet.
            mix = 0.25 + 0.55 * (i + 1) / n
            seg = tuple(int(v) for v in (bg + (color - bg) * mix))
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     seg, 2, cv2.LINE_AA)

    def _draw_track(self, img, t: RadarTrack) -> None:
        u, v = self.field_to_pixel(t.pos)
        c = (int(u), int(v))
        color = _ALLIANCE.get(t.alliance, _ALLIANCE[None])
        r = 8

        if t.state == "coasting":
            # Hollow, washed-out dot: last known position, not a live fix.
            faded = tuple(int(b + (ch - b) * 0.55) for ch, b in zip(color, self._bg))
            if self._dark:
                # Dark under-stroke: keeps the hollow ring readable over same-colour
                # field art (a red ghost on the red bump, blue on the blue one).
                cv2.circle(img, c, r, self._text_bg, 4, cv2.LINE_AA)
            cv2.circle(img, c, r, faded, 2, cv2.LINE_AA)
            cv2.circle(img, c, 2, faded, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, r + 1, self._ring, 2, cv2.LINE_AA)
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)

        if t.corner_only:
            # Dashed outer ring: position is corner-camera-sourced (poor range).
            for a0 in range(0, 360, 90):
                if self._dark:   # dark under-stroke so the light dashes read on white
                    cv2.ellipse(img, c, (r + 5, r + 5), 0, a0, a0 + 50,
                                self._text_bg, 3, cv2.LINE_AA)
                cv2.ellipse(img, c, (r + 5, r + 5), 0, a0, a0 + 50,
                            self._corner_ring, 1, cv2.LINE_AA)

        label = t.team or (f"S{t.slot_id}" if t.slot_id is not None else None)
        if label:
            org = (c[0] - 4 * len(label), c[1] - r - 6)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        self._text_bg, 3, cv2.LINE_AA)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        self._text_fg, 1, cv2.LINE_AA)
