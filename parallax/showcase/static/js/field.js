// The one field module: top-down field image + metre <-> pixel mapping, used for the
// full field (matches, absolute WPILib coordinates, blue wall on the left) and for
// alliance-perspective maps (own wall on the left, usually cropped to the part with data).

import { dataUrl } from './data.js';

export const DEFAULT_FIELD_M = [16.541, 8.069];

// Season geometry we draw on top of the image. Alliance-perspective numbers (own wall at x = 0).
const SEASON = {
  2026: { ownMaxX: 4.029, oppMinX: 12.512, hub: [4.62, 4.03] },
};
export const season = (year) => SEASON[year] || null;

export const COLORS = {
  red: '#ef4444', blue: '#3b82f6',
  redText: '#ff8f8f', blueText: '#8cb6ff',
  ink: '#e8eaf0', muted: '#a3acc2', bg: '#0e1223', amber: '#f5b83d', cyan: '#5fd4e0',
};

const imgCache = new Map();

/** Load the season's field image. Resolves to {meta, img, grey}; img/grey null if it fails. */
export function loadField(meta) {
  const key = meta && meta.image ? meta.image : '__none__';
  if (imgCache.has(key)) return imgCache.get(key);
  const p = new Promise((resolve) => {
    if (!meta || !meta.image) { resolve({ meta: meta || null, img: null, grey: null }); return; }
    const im = new Image();
    im.decoding = 'async';
    im.onload = () => resolve({ meta, img: im, grey: makeGrey(im) });
    im.onerror = () => resolve({ meta, img: null, grey: null });
    im.src = dataUrl(meta.image);
  });
  imgCache.set(key, p);
  return p;
}

function makeGrey(im) {
  const c = document.createElement('canvas');
  c.width = im.naturalWidth; c.height = im.naturalHeight;
  const g = c.getContext('2d');
  g.filter = 'grayscale(1) brightness(0.62) contrast(0.92)';
  g.drawImage(im, 0, 0);
  g.filter = 'none';
  // Some browsers ignore ctx.filter: fall back to a dark wash so data still reads on top.
  g.fillStyle = 'rgba(14,18,35,0.25)';
  g.fillRect(0, 0, c.width, c.height);
  return c;
}

/**
 * Metres <-> CSS pixels for a field view.
 * xRange: [x0, x1] in metres of the view's own x axis (absolute or alliance; both run
 * left to right from x = 0). margin: metres of image kept around the range.
 */
export function makeMapper(field, { cssW, xRange = null, margin = 0.25 } = {}) {
  const meta = field && field.meta;
  const [L, W] = (meta && meta.field_m) || DEFAULT_FIELD_M;
  let tl, br, size;
  if (meta && meta.field_top_left_px && meta.field_bottom_right_px && field.img) {
    tl = meta.field_top_left_px; br = meta.field_bottom_right_px;
    size = meta.image_size || [field.img.naturalWidth, field.img.naturalHeight];
  } else {
    tl = [40, 40]; br = [40 + L * 100, 40 + W * 100]; size = [L * 100 + 80, W * 100 + 80];
  }
  const fw = br[0] - tl[0], fh = br[1] - tl[1];
  const pxPerMx = fw / L, pxPerMy = fh / W;
  const [x0, x1] = xRange || [0, L];
  const crop = {
    x: Math.max(0, tl[0] + (x0 - margin) * pxPerMx),
    y: Math.max(0, tl[1] - margin * pxPerMy),
  };
  crop.w = Math.min(size[0], tl[0] + (x1 + margin) * pxPerMx) - crop.x;
  crop.h = Math.min(size[1], br[1] + margin * pxPerMy) - crop.y;
  const k = cssW / crop.w;
  return {
    L, W, crop, k, cssW, cssH: crop.h * k, xRange: [x0, x1],
    to(x, y) { return [(tl[0] + x * pxPerMx - crop.x) * k, (tl[1] + (W - y) * pxPerMy - crop.y) * k]; },
    from(cx, cy) { return [((cx / k + crop.x) - tl[0]) / pxPerMx, W - ((cy / k + crop.y) - tl[1]) / pxPerMy]; },
    m(px) { return px * pxPerMx * k; },   // metres -> css px
  };
}

/**
 * A responsive, HiDPI canvas that draws a field. Re-lays out on resize.
 * opts: field ({meta,img,grey}), year, perspective ('absolute'|'alliance'), xRange,
 * tone ('colour'|'grey'), label (text alternative), draw(ctx, mapper, view), maxHeight (css px).
 */
export class FieldView {
  constructor(opts) {
    this.o = { perspective: 'absolute', tone: 'colour', margin: 0.25, ...opts };
    this.el = document.createElement('div');
    this.el.className = 'field-view';
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', this.o.label || 'Top-down map of the field');
    this.el.append(this.canvas);
    this.bg = null;
    this.mp = null;
    this.ro = new ResizeObserver(() => this.layout());
    this.ro.observe(this.el);
    this._dpr = window.devicePixelRatio || 1;
  }

  setLabel(t) { this.canvas.setAttribute('aria-label', t); }

  set(opts) { Object.assign(this.o, opts); this.layout(); }

  layout() {
    const w = Math.floor(this.el.clientWidth);
    if (!w) return;
    let mp = makeMapper(this.o.field, { cssW: w, xRange: this.o.xRange, margin: this.o.margin });
    if (this.o.maxHeight && mp.cssH > this.o.maxHeight) {
      mp = makeMapper(this.o.field, { cssW: Math.floor(w * this.o.maxHeight / mp.cssH), xRange: this.o.xRange, margin: this.o.margin });
    }
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(mp.cssW * dpr), ch = Math.round(mp.cssH * dpr);
    if (!this.mp || this.canvas.width !== cw || this.canvas.height !== ch || this._dpr !== dpr) {
      this.canvas.width = cw; this.canvas.height = ch;
      this.canvas.style.width = `${mp.cssW}px`; this.canvas.style.height = `${mp.cssH}px`;
      this._dpr = dpr;
    }
    this.mp = mp;
    this.bg = this.renderBackground(mp, dpr);
    this.draw();
  }

  renderBackground(mp, dpr) {
    const c = document.createElement('canvas');
    c.width = Math.round(mp.cssW * dpr); c.height = Math.round(mp.cssH * dpr);
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const f = this.o.field || {};
    const src = this.o.tone === 'grey' ? (f.grey || f.img) : f.img;
    g.fillStyle = COLORS.bg; g.fillRect(0, 0, mp.cssW, mp.cssH);
    if (src) {
      g.imageSmoothingQuality = 'high';
      g.drawImage(src, mp.crop.x, mp.crop.y, mp.crop.w, mp.crop.h, 0, 0, mp.cssW, mp.cssH);
      if (this.o.tone !== 'grey') { g.fillStyle = 'rgba(14,18,35,0.28)'; g.fillRect(0, 0, mp.cssW, mp.cssH); }
    } else {
      const [ax, ay] = mp.to(0, mp.W), [bx, by] = mp.to(mp.L, 0);
      g.fillStyle = '#1a2136'; g.fillRect(ax, ay, bx - ax, by - ay);
      g.strokeStyle = '#3a4562'; g.lineWidth = 1.5; g.strokeRect(ax, ay, bx - ax, by - ay);
      const [cx] = mp.to(mp.L / 2, 0);
      g.beginPath(); g.moveTo(cx, ay); g.lineTo(cx, by); g.stroke();
    }
    this.drawZones(g, mp);
    return c;
  }

  drawZones(g, mp) {
    const s = season(this.o.year);
    if (!s) return;
    const lines = this.o.perspective === 'alliance'
      ? [s.ownMaxX, s.oppMinX]
      : [s.ownMaxX, mp.L - s.ownMaxX];
    g.save();
    g.setLineDash([5, 5]); g.lineWidth = 1; g.strokeStyle = 'rgba(232,234,240,0.35)';
    for (const x of lines) {
      if (x < mp.xRange[0] - 0.3 || x > mp.xRange[1] + 0.3) continue;
      const [px, py0] = mp.to(x, mp.W), [, py1] = mp.to(x, 0);
      g.beginPath(); g.moveTo(Math.round(px) + 0.5, py0); g.lineTo(Math.round(px) + 0.5, py1); g.stroke();
    }
    g.restore();
  }

  /** Redraw: background bitmap, then the caller's overlay. */
  draw() {
    if (!this.mp) return;
    const ctx = this.canvas.getContext('2d');
    const dpr = this._dpr;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.bg) ctx.drawImage(this.bg, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.o.wallLabels !== false) this.drawWallLabels(ctx, this.mp);
    if (this.o.draw) this.o.draw(ctx, this.mp, this);
  }

  drawWallLabels(ctx, mp) {
    const small = mp.cssW < 420;
    ctx.save();
    ctx.font = `600 ${small ? 10 : 11}px "Fira Sans Condensed", "Fira Sans", system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    const [lx] = mp.to(mp.xRange[0], 0), [rx] = mp.to(mp.xRange[1], 0);
    const y = 5;
    const label = (text, x, align, colour) => {
      ctx.textAlign = align;
      ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(14,18,35,0.85)'; ctx.strokeText(text, x, y);
      ctx.fillStyle = colour; ctx.fillText(text, x, y);
    };
    if (this.o.perspective === 'alliance') {
      if (mp.xRange[0] <= 0.01) label('◀ Own wall', Math.max(lx, 4) + 2, 'left', COLORS.ink);
      if (mp.xRange[1] >= mp.L - 0.01) label('Opponent wall ▶', Math.min(rx, mp.cssW - 4) - 2, 'right', COLORS.ink);
      else if (Math.abs(mp.xRange[1] - mp.L / 2) < 0.4) label('Centre line ▶', Math.min(rx, mp.cssW - 4) - 2, 'right', COLORS.muted);
    } else {
      label('◀ Blue wall', Math.max(lx, 4) + 2, 'left', COLORS.blueText);
      label('Red wall ▶', Math.min(rx, mp.cssW - 4) - 2, 'right', COLORS.redText);
    }
    ctx.restore();
  }

  destroy() { this.ro.disconnect(); }
}

/** Sparse grid cells [[ix, iy, v]] -> filled rectangles. colour = [r,g,b]; alpha scales with v/max. */
export function drawCells(ctx, mp, grid, cells, { rgb = [245, 184, 61], max = null, gamma = 0.75, alphaMax = 0.95, alphaMin = 0.06 } = {}) {
  if (!cells || !cells.length) return;
  const cell = (grid && grid.cell_m) || 0.5;
  const m = max || Math.max(...cells.map((c) => c[2])) || 1;
  for (const [ix, iy, v] of cells) {
    if (!(v > 0)) continue;
    const t = Math.min(1, Math.pow(v / m, gamma));
    const [x0, y0] = mp.to(ix * cell, Math.min(mp.W, (iy + 1) * cell));
    const [x1, y1] = mp.to(Math.min(mp.L, (ix + 1) * cell), iy * cell);
    // lighten toward white at the top of the scale so the ramp reads in lightness, not only alpha
    const mix = (c) => Math.round(c + (255 - c) * t * 0.45);
    ctx.fillStyle = `rgba(${mix(rgb[0])},${mix(rgb[1])},${mix(rgb[2])},${(alphaMin + t * (alphaMax - alphaMin)).toFixed(3)})`;
    ctx.fillRect(x0, y0, x1 - x0 + 0.5, y1 - y0 + 0.5);
  }
}

/** HUB marker with range rings (alliance perspective). */
export function drawHub(ctx, mp, hub, rings = [2, 4]) {
  if (!hub) return;
  const [hx, hy] = mp.to(hub[0], hub[1]);
  ctx.save();
  ctx.strokeStyle = 'rgba(232,234,240,0.45)'; ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
  for (const r of rings) { ctx.beginPath(); ctx.arc(hx, hy, mp.m(r), 0, Math.PI * 2); ctx.stroke(); }
  ctx.setLineDash([]);
  ctx.strokeStyle = COLORS.ink; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(hx - 6, hy); ctx.lineTo(hx + 6, hy); ctx.moveTo(hx, hy - 6); ctx.lineTo(hx, hy + 6); ctx.stroke();
  ctx.restore();
}

/** x-extent (metres) needed to show alliance-perspective data: at least the own half. */
export function allianceExtent(L, maxX, cell = 0) {
  if (!(maxX > 0)) return [0, L / 2];
  const need = maxX + cell + 0.4;
  return [0, need <= L / 2 + 0.2 ? L / 2 : Math.min(L, need)];
}
