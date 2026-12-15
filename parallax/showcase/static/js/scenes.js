// Interactive explainer scenes, generic over site/explainer/manifest.json (DATA.md,
// "Explainer scenes"). Two stages: a layer stage (base picture or clip + vector layers
// with switches and sliders) and a compare stage (two aligned pictures, wipe or fade).

import { h, num, prefersReducedMotion } from './ui.js';
import { getJSON, mediaUrl, NotFound } from './data.js';
import { lastLE } from './sync.js';
import { COLORS } from './field.js';

/** The manifest, or null when it is missing or broken (the page then uses static pictures). */
export async function loadManifest() {
  try {
    const m = await getJSON('explainer/manifest.json');
    return m && Array.isArray(m.scenes) ? m : null;
  } catch (err) {
    if (!(err instanceof NotFound)) console.warn('explainer manifest:', err.message);
    return null;
  }
}

/** Scenes for one section, in manifest order. */
export const scenesFor = (manifest, section) => (manifest ? manifest.scenes.filter((s) => s && s.section === section) : []);

let uid = 0;
const nextId = (p) => `${p}-${++uid}`;

/* ------------------------------------------------------------------ clip (lazy video) */

/**
 * A muted, looping clip that loads when scrolled near, plays while visible (unless the
 * reader prefers reduced motion or paused it), pauses off-screen. Renders its own
 * play/pause + scrub controls. onFrame(i) is called with the shown video-frame index.
 */
function lazyClip({ url, poster, fps, nFrames, label, onFrame, hidden = false }) {
  const video = h('video', {
    muted: true, playsinline: true, loop: true, preload: 'none', poster: poster ? mediaUrl(poster) : null,
    'aria-label': label, class: hidden ? 'clip-hidden' : 'clip-video',
  });
  video.muted = true;
  let loaded = false, userPaused = prefersReducedMotion(), visible = false, rvfc = 0, raf = 0, resumeAt = null;
  const frameOf = (t) => Math.max(0, Math.min((nFrames || 1) - 1, Math.floor(t * fps + 1e-6)));

  const playBtn = h('button.btn.btn-quiet.btn-small', { type: 'button' });
  const scrub = h('input.range', { type: 'range', min: 0, max: Math.max(1, (nFrames || 1) - 1), step: 1, value: 0, 'aria-label': `Position in the clip: ${label}` });
  const tOut = h('span.clip-time.tnum', { 'aria-hidden': 'true' }, '0.0 s');
  const controls = h('div.clip-controls', playBtn, h('label.range-wrap.clip-scrub', h('span.sr-only', 'Position'), scrub), tOut);

  const sync = () => {
    const on = !video.paused && !video.ended;
    playBtn.textContent = on ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-label', `${on ? 'Pause' : 'Play'} the clip`);
  };
  const emit = (t) => {
    const i = frameOf(t);
    if (document.activeElement !== scrub) scrub.value = String(i);
    tOut.textContent = `${num(t, 1)} s`;
    onFrame(i);
  };
  const load = () => {
    if (loaded) return;
    loaded = true;
    video.preload = 'auto';
    video.src = mediaUrl(url);
    if (resumeAt !== null) {
      const t = resumeAt; resumeAt = null;
      video.addEventListener('loadedmetadata', () => { video.currentTime = t; }, { once: true });
    }
    if ('requestVideoFrameCallback' in video) {
      const cb = (_n, m) => { emit(m.mediaTime); rvfc = video.requestVideoFrameCallback(cb); };
      rvfc = video.requestVideoFrameCallback(cb);
    }
  };
  // Far off screen: give the decoder back (phones cap how many videos may hold one at a time),
  // keeping the position so the clip resumes where it was.
  const unload = () => {
    if (!loaded) return;
    resumeAt = video.currentTime || 0;
    if (rvfc && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(rvfc);
    rvfc = 0;
    cancelAnimationFrame(raf);
    video.pause();
    video.removeAttribute('src');
    video.load();
    loaded = false;
  };
  const loop = () => {
    cancelAnimationFrame(raf);
    if ('requestVideoFrameCallback' in video) return;
    const step = () => { emit(video.currentTime); if (!video.paused) raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
  };
  for (const e of ['play', 'pause', 'ended']) video.addEventListener(e, sync);
  video.addEventListener('play', loop);
  video.addEventListener('seeked', () => emit(video.currentTime));
  video.addEventListener('loadeddata', () => emit(video.currentTime));
  playBtn.addEventListener('click', () => {
    load();
    if (video.paused) { userPaused = false; video.play().catch(() => {}); } else { userPaused = true; video.pause(); }
  });
  scrub.addEventListener('input', () => {
    load();
    const t = (Number(scrub.value) + 0.5) / fps;
    if (video.readyState >= 1) video.currentTime = t;
    else video.addEventListener('loadedmetadata', () => { video.currentTime = t; }, { once: true });
    emit(t);
  });

  const io = new IntersectionObserver((entries) => {
    for (const en of entries) {
      if (en.isIntersecting) {
        load();
        visible = en.intersectionRatio >= 0.35;
        if (visible && !userPaused && video.paused) video.play().catch(() => {});
        if (!visible && !video.paused) video.pause();
      } else { visible = false; unload(); }
    }
  }, { rootMargin: '300px 0px', threshold: [0, 0.35, 0.6] });

  sync();
  return {
    video, controls,
    observe(el) { io.observe(el); },
    destroy() {
      io.disconnect(); cancelAnimationFrame(raf);
      if (rvfc && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(rvfc);
      video.pause(); video.removeAttribute('src'); video.load();
    },
  };
}

/* ------------------------------------------------------------------ canvas helper */

function hidpiCanvas(canvas, w, h) {
  const d = window.devicePixelRatio || 1;
  const cw = Math.round(w * d), ch = Math.round(h * d);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

function colourFor(layerColour, itemColour) {
  if (layerColour === 'alliance' || !layerColour) {
    if (itemColour === 'r') return COLORS.red;
    if (itemColour === 'b') return COLORS.blue;
    return COLORS.ink;
  }
  return layerColour;
}
const textFor = (c) => (c === COLORS.red ? COLORS.redText : c === COLORS.blue ? COLORS.blueText : c);

function tagLabel(ctx, text, x, y, colour, { below = false } = {}) {
  if (!text) return;
  ctx.font = '600 11px "Fira Sans Condensed", "Fira Sans", system-ui, sans-serif';
  const w = ctx.measureText(text).width + 8, hgt = 15;
  const ty = below ? y + 2 : y - hgt - 2;
  ctx.fillStyle = 'rgba(14,18,35,0.85)'; ctx.fillRect(x, ty, w, hgt);
  ctx.fillStyle = textFor(colour); ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  ctx.fillText(text, x + 4, ty + hgt / 2 + 0.5);
}

/* ------------------------------------------------------------------ layer stage */

function layerStage(scene) {
  const base = scene.base || {};
  const W = base.width || 16, H = base.height || 9;
  const layers = Array.isArray(scene.layers) ? scene.layers : [];
  const controls = Array.isArray(scene.controls) ? scene.controls : [];
  const state = {
    on: Object.fromEntries(layers.map((l) => [l.key, l.on !== false])),
    opacity: {}, threshold: {}, blend: {},
    data: null, frame: base.type === 'image' ? base.source_frame : null,
  };
  let cssW = 0, cssH = 0;
  const canvas = h('canvas.scene-canvas', { 'aria-hidden': 'true' });
  const media = h('div.scene-media', { style: { aspectRatio: `${W} / ${H}` } });
  const status = h('p.scene-status', { role: 'status' });
  let clip = null;

  if (base.type === 'video' && base.url) {
    const fps = base.fps || 30;
    clip = lazyClip({
      url: base.url, poster: base.poster, fps, nFrames: base.n_frames, label: scene.title || 'clip',
      onFrame: (i) => { state.frame = (base.source_frame0 || 0) + i * (base.source_step || 1); draw(); },
    });
    state.frame = base.source_frame0 || 0;
    media.append(clip.video);
  } else if (base.url) {
    media.append(h('img.scene-img', { src: mediaUrl(base.url), alt: '', width: W, height: H, loading: 'lazy', decoding: 'async' }));
  }
  media.append(canvas);

  const describe = () => layers.filter((l) => state.on[l.key]).map((l) => l.title || l.key).join(', ');
  const fig = h('div.scene-stage', { role: 'img' }, media);
  const updateLabel = () => fig.setAttribute('aria-label',
    `${scene.title || 'Scene'}${describe() ? `, showing ${describe()}` : ', all overlays hidden'}.`);

  // ---- switches
  const switches = h('fieldset.scene-switches', h('legend', 'Overlays'),
    layers.map((l) => {
      const id = nextId('sw');
      const cb = h('input', { type: 'checkbox', id, checked: state.on[l.key] });
      cb.addEventListener('change', () => { state.on[l.key] = cb.checked; updateLabel(); draw(); });
      const sw = l.colour === 'alliance'
        ? h('span.sw-swatch.sw-alliance', { 'aria-hidden': 'true' })
        : h('span.sw-swatch', { 'aria-hidden': 'true', style: { background: l.colour || COLORS.ink } });
      return h('label.switch', { for: id }, cb, h('span.switch-track', { 'aria-hidden': 'true' }), sw, h('span', l.title || l.key));
    }));

  // ---- sliders
  const blendOut = new Map();
  const sliders = controls.map((c) => {
    const id = nextId('rg');
    let min = 0, max = 1, step = 0.01, value = c.value ?? 0;
    if (c.type === 'threshold') { min = c.min ?? 0; max = c.max ?? 1; step = c.step ?? 0.01; value = c.value ?? min; }
    if (c.type === 'opacity') value = c.value ?? 1;
    const input = h('input.range', { type: 'range', id, min, max, step, value });
    const out = h('output.range-val.tnum', { for: id });
    const extra = c.type === 'blend' ? h('p.blend-note', { 'aria-live': 'polite' }) : null;
    const apply = () => {
      const v = Number(input.value);
      if (c.type === 'opacity') { state.opacity[c.layer] = v; out.textContent = `${Math.round(v * 100)}%`; }
      else if (c.type === 'threshold') {
        for (const k of c.layers || []) state.threshold[k] = v;
        out.textContent = num(v, 2);
      } else if (c.type === 'blend') {
        state.blend[c.layer] = { from: c.from, to: c.to, t: v };
        out.textContent = `${Math.round(v * 100)}%`;
        showBlendNote(c, v, extra);
      }
      draw();
    };
    input.addEventListener('input', apply);
    if (extra) blendOut.set(c, extra);
    apply();
    let labelText = c.label || c.type;
    if (c.type === 'blend') labelText = c.label || 'Blend';
    return h('div.scene-slider', h('label.slider-label', { for: id }, labelText), h('div.slider-row', input, out), extra);
  });

  function showBlendNote(c, v, el) {
    if (!el) return;
    const sets = state.data && state.data.layers && state.data.layers[c.layer] && state.data.layers[c.layer].sets;
    if (!sets) return;
    const s = sets.find((x) => x.id === (v < 0.5 ? c.from : c.to));
    if (!s) return;
    el.replaceChildren(h('b', s.title || s.id), s.note ? ` ${s.note}` : '');
  }

  // ---- drawing
  function draw() {
    if (!cssW || !state.data) { if (cssW) hidpiCanvas(canvas, cssW, cssH); return; }
    const ctx = hidpiCanvas(canvas, cssW, cssH);
    const d = state.data;
    const [cw, ch] = d.coord_size || [W, H];
    const sx = cssW / cw, sy = cssH / ch;
    const frames = d.frames || [];
    const k = state.frame == null ? frames.length - 1 : lastLE(frames, state.frame);
    for (const l of layers) {
      if (!state.on[l.key]) continue;
      const ld = d.layers && d.layers[l.key];
      if (!ld) continue;
      const alpha = state.opacity[l.key] ?? 1;
      ctx.save();
      ctx.globalAlpha = alpha;
      if (ld.type === 'lines') drawLines(ctx, ld, l, sx, sy);
      else if (k >= 0 && Array.isArray(ld.samples) && ld.samples[k]) {
        const items = ld.samples[k];
        if (ld.type === 'boxes') drawBoxes(ctx, items, l, sx, sy, state.threshold[l.key]);
        else if (ld.type === 'quads') drawQuads(ctx, items, l, sx, sy);
        else if (ld.type === 'polys') drawPolys(ctx, items, l, sx, sy);
      }
      ctx.restore();
    }
  }

  function drawBoxes(ctx, items, l, sx, sy, th) {
    ctx.lineWidth = 2;
    for (const it of items) {
      const [x0, y0, x1, y1, conf, c, label] = it;
      if (th != null && conf != null && conf < th) continue;
      const col = colourFor(l.colour, c);
      ctx.strokeStyle = col;
      ctx.strokeRect(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy);
      const t = [label, conf != null && l.colour !== 'alliance' && !label ? num(conf, 2) : null].filter(Boolean).join(' ');
      if (t) tagLabel(ctx, t, x0 * sx, y0 * sy, col);
    }
  }
  function drawQuads(ctx, items, l, sx, sy) {
    ctx.lineWidth = 2;
    for (const it of items) {
      const col = colourFor(l.colour, null);
      ctx.strokeStyle = col;
      ctx.beginPath();
      for (let i = 0; i < 4; i++) { const x = it[i * 2] * sx, y = it[i * 2 + 1] * sy; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
      ctx.closePath(); ctx.stroke();
      if (it[8] != null) tagLabel(ctx, String(it[8]), Math.min(it[0], it[6]) * sx, Math.max(it[5], it[7]) * sy, col, { below: true });
    }
  }
  function drawPolys(ctx, items, l, sx, sy) {
    const a = ctx.globalAlpha;
    for (const it of items) {
      const p = it.p || [];
      if (p.length < 6) continue;
      const col = colourFor(l.colour, it.c);
      ctx.beginPath();
      for (let i = 0; i < p.length; i += 2) { if (i) ctx.lineTo(p[i] * sx, p[i + 1] * sy); else ctx.moveTo(p[i] * sx, p[i + 1] * sy); }
      ctx.closePath();
      ctx.globalAlpha = a; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = Math.min(1, a + 0.3); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
      if (it.label) {
        let mx = 0, my = Infinity;
        for (let i = 0; i < p.length; i += 2) { mx += p[i]; my = Math.min(my, p[i + 1]); }
        mx /= p.length / 2;
        ctx.globalAlpha = 1; tagLabel(ctx, it.label, mx * sx - 16, my * sy, col);
      }
    }
    ctx.globalAlpha = a;
  }
  function drawLines(ctx, ld, l, sx, sy) {
    const sets = ld.sets || [];
    if (!sets.length) return;
    const b = state.blend[l.key];
    const A = b ? sets.find((s) => s.id === b.from) : sets[0];
    const B = b ? sets.find((s) => s.id === b.to) : null;
    const t = b ? b.t : 0;
    ctx.strokeStyle = colourFor(l.colour, null); ctx.lineWidth = 2; ctx.lineJoin = 'round';
    const la = (A || sets[0]).lines || [];
    const lb = B ? B.lines || [] : null;
    la.forEach((line, i) => {
      const other = lb && lb[i] && lb[i].length === line.length ? lb[i] : null;
      ctx.beginPath();
      for (let j = 0; j < line.length; j += 2) {
        const x = other ? line[j] + (other[j] - line[j]) * t : line[j];
        const y = other ? line[j + 1] + (other[j + 1] - line[j + 1]) * t : line[j + 1];
        if (j) ctx.lineTo(x * sx, y * sy); else ctx.moveTo(x * sx, y * sy);
      }
      ctx.stroke();
    });
  }

  const ro = new ResizeObserver(() => {
    cssW = media.clientWidth; cssH = media.clientHeight;
    canvas.style.width = `${cssW}px`; canvas.style.height = `${cssH}px`;
    draw();
  });
  ro.observe(media);

  if (scene.data) {
    getJSON(scene.data).then((d) => {
      state.data = d;
      for (const [c, el] of blendOut) showBlendNote(c, state.blend[c.layer]?.t ?? 0, el);
      draw();
    }).catch((err) => { status.textContent = `The overlay data did not load (${err.message}).`; });
  }
  updateLabel();

  const panel = h('div.scene-controls', clip ? clip.controls : null,
    layers.length ? switches : null, sliders.length ? h('div.scene-sliders', sliders) : null, status);
  return {
    stage: fig, panel,
    mount(root) { if (clip) clip.observe(root); },
    destroy() { ro.disconnect(); if (clip) clip.destroy(); },
  };
}

/* ------------------------------------------------------------------ compare stage */

function compareStage(scene) {
  const m = scene.media || {};
  const W = m.width || 16, H = m.height || 9;
  const [labA, labB] = Array.isArray(scene.labels) ? scene.labels : ['Before', 'After'];
  const mode = scene.mode === 'fade' ? 'fade' : 'wipe';
  let split = 0.5, fade = 0.5, cssW = 0, cssH = 0;
  const canvas = h('canvas.scene-canvas.compare-canvas', { 'aria-hidden': 'true' });
  const media = h('div.scene-media', { style: { aspectRatio: `${W} / ${H}` } }, canvas);
  const status = h('p.scene-status', { role: 'status' });
  let srcA = null, srcB = null, clip = null, posterImg = null;

  // sources: functions that draw picture A / B into (ctx, w, h)
  if (m.type === 'video' && m.url) {
    clip = lazyClip({ url: m.url, poster: null, fps: m.fps || 30, nFrames: m.n_frames, label: scene.title || 'clip', hidden: true, onFrame: () => draw() });
    media.append(clip.video);
    const vid = clip.video;
    const ready = () => vid.readyState >= 2 && vid.videoWidth;
    if (m.poster) { posterImg = new Image(); posterImg.decoding = 'async'; posterImg.onload = () => draw(); posterImg.src = mediaUrl(m.poster); }
    const half = (top) => (ctx, w, hh) => {
      const src = ready() ? vid : (posterImg && posterImg.complete && posterImg.naturalWidth ? posterImg : null);
      if (!src) return false;
      const sw = src.videoWidth || src.naturalWidth, sh = (src.videoHeight || src.naturalHeight) / 2;
      ctx.drawImage(src, 0, top ? 0 : sh, sw, sh, 0, 0, w, hh);
      return true;
    };
    srcA = half(true); srcB = half(false);
    vid.addEventListener('loadeddata', () => draw());
  } else if (m.a && m.b) {
    const load = (p) => { const im = new Image(); im.decoding = 'async'; im.onload = () => draw(); im.onerror = () => { status.textContent = 'A picture in this comparison did not load.'; }; im.src = mediaUrl(p); return im; };
    const ia = load(m.a), ib = load(m.b);
    const f = (im) => (ctx, w, hh) => { if (!im.complete || !im.naturalWidth) return false; ctx.drawImage(im, 0, 0, w, hh); return true; };
    srcA = f(ia); srcB = f(ib);
  }

  function draw() {
    if (!cssW) return;
    const ctx = hidpiCanvas(canvas, cssW, cssH);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, cssW, cssH);
    if (!srcA || !srcA(ctx, cssW, cssH)) return;
    if (mode === 'wipe') {
      const x = Math.round(split * cssW);
      ctx.save(); ctx.beginPath(); ctx.rect(x, 0, cssW - x, cssH); ctx.clip();
      srcB(ctx, cssW, cssH);
      ctx.restore();
      ctx.fillStyle = COLORS.amber; ctx.fillRect(x - 1, 0, 2, cssH);
    } else {
      ctx.save(); ctx.globalAlpha = fade; srcB(ctx, cssW, cssH); ctx.restore();
    }
  }

  const tagA = h('span.cmp-label.cmp-a', labA), tagB = h('span.cmp-label.cmp-b', labB);
  media.append(tagA, tagB);
  let panelBits = [];
  if (mode === 'wipe') {
    const handle = h('div.wipe-handle', {
      tabindex: 0, role: 'slider', 'aria-label': `Divider between ${labA} (left) and ${labB} (right)`,
      'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': 50, 'aria-valuetext': `${labA} on the left half, ${labB} on the right half`,
    }, h('span.wipe-grip', { 'aria-hidden': 'true' }));
    media.append(handle);
    const setSplit = (v) => {
      split = Math.max(0, Math.min(1, v));
      handle.style.left = `${split * 100}%`;
      const p = Math.round(split * 100);
      handle.setAttribute('aria-valuenow', p);
      handle.setAttribute('aria-valuetext', `${labA} ${p}%, ${labB} ${100 - p}%`);
      tagA.style.opacity = split < 0.12 ? '0' : '1'; tagB.style.opacity = split > 0.88 ? '0' : '1';
      draw();
    };
    let drag = false;
    const at = (e) => { const r = media.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width); };
    media.addEventListener('pointerdown', (e) => { if (e.button !== 0 || e.target.closest('.clip-controls')) return; drag = true; media.setPointerCapture(e.pointerId); at(e); handle.focus({ preventScroll: true }); e.preventDefault(); });
    media.addEventListener('pointermove', (e) => { if (drag) at(e); });
    media.addEventListener('pointerup', () => { drag = false; });
    media.addEventListener('pointercancel', () => { drag = false; });
    handle.addEventListener('keydown', (e) => {
      const big = e.shiftKey ? 0.1 : 0.02;
      const map = { ArrowLeft: -big, ArrowDown: -big, ArrowRight: big, ArrowUp: big, PageDown: -0.1, PageUp: 0.1 };
      if (e.key in map) { setSplit(split + map[e.key]); e.preventDefault(); }
      else if (e.key === 'Home') { setSplit(0); e.preventDefault(); }
      else if (e.key === 'End') { setSplit(1); e.preventDefault(); }
    });
    setSplit(0.5);
    panelBits.push(h('p.scene-hint', `Drag the divider, or focus it and use the arrow keys, to compare ${labA.toLowerCase()} and ${labB.toLowerCase()}.`));
  } else {
    const id = nextId('fd');
    const input = h('input.range', { type: 'range', id, min: 0, max: 1, step: 0.01, value: fade });
    const out = h('output.range-val.tnum', { for: id });
    const apply = () => { fade = Number(input.value); out.textContent = `${Math.round(fade * 100)}%`; draw(); };
    input.addEventListener('input', apply); apply();
    panelBits.push(h('div.scene-slider', h('label.slider-label', { for: id }, `Fade from ${labA.toLowerCase()} to ${labB.toLowerCase()}`), h('div.slider-row', input, out)));
  }

  const ro = new ResizeObserver(() => {
    cssW = media.clientWidth; cssH = media.clientHeight;
    canvas.style.width = `${cssW}px`; canvas.style.height = `${cssH}px`;
    draw();
  });
  ro.observe(media);

  const stage = h('div.scene-stage', { role: 'img', 'aria-label': `${scene.title || 'Comparison'}: ${labA} against ${labB}.` }, media);
  return {
    stage,
    panel: h('div.scene-controls', clip ? clip.controls : null, panelBits, status),
    mount(root) { if (clip) clip.observe(root); },
    destroy() { ro.disconnect(); if (clip) clip.destroy(); },
  };
}

/* ------------------------------------------------------------------ public */

/** One scene as a figure: title, stage, controls underneath, caption. */
export function sceneView(scene) {
  const parts = scene.kind === 'compare' ? compareStage(scene) : scene.kind === 'layers' ? layerStage(scene) : null;
  if (!parts) return null;
  const el = h('figure.scene', { 'data-scene': scene.id || '' },
    scene.title ? h('h3.scene-title', scene.title) : null,
    parts.stage, parts.panel,
    scene.caption ? h('figcaption.scene-caption', scene.caption) : null);
  parts.mount(el);
  return { el, destroy: parts.destroy };
}
