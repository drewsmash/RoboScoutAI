// Match player: replay video (or a plain clock) driving the top-down field map and the
// timeline strip. Used compact on the home page and full size on the match page.

import { h, isNum, num, fmtClock, prefersReducedMotion, teamHref, stationTag } from './ui.js';
import { FieldView, COLORS } from './field.js';
import { mediaUrl } from './data.js';
import {
  videoTimeToSourceFrame, sourceFrameToVideoTime, videoSourceSpan,
  prepareRobot, robotAt, phaseAt,
} from './sync.js';

const PHASE_NAMES = {
  auto: 'Auto', transition: 'Transition', shift1: 'Shift 1', shift2: 'Shift 2', shift3: 'Shift 3',
  shift4: 'Shift 4', endgame: 'Endgame', teleop: 'Teleop', between: 'Between',
};
export const phaseName = (p) => PHASE_NAMES[p] || String(p || '').replace(/^\w/, (c) => c.toUpperCase());

const TRAIL_S = 2.5;

/* ------------------------------------------------------------------ clocks */

class VideoClock {
  constructor(video, meta, onFrame) {
    this.v = video; this.meta = meta; this.onFrame = onFrame;
    this.span = videoSourceSpan(meta);
    this.useRVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
    this._raf = 0; this._rvfc = 0; this._t = 0;
    const tick = () => { this._t = this.v.currentTime; this.emit(); };
    for (const e of ['seeked', 'loadeddata', 'pause', 'play', 'ended']) video.addEventListener(e, tick);
    video.addEventListener('play', () => this.loop());
    if (this.useRVFC) {
      const cb = (_now, m) => {
        this._t = m.mediaTime;
        this.emit();
        this._rvfc = video.requestVideoFrameCallback(cb);
      };
      this._rvfc = video.requestVideoFrameCallback(cb);
    }
  }
  loop() {
    if (this.useRVFC) return;
    cancelAnimationFrame(this._raf);
    const step = () => {
      this._t = this.v.currentTime; this.emit();
      if (!this.v.paused && !this.v.ended) this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
  }
  emit() { this.onFrame(this.frame()); }
  frame() { return videoTimeToSourceFrame(this.meta, this._t || this.v.currentTime || 0); }
  get playing() { return !this.v.paused && !this.v.ended; }
  play() { const p = this.v.play(); if (p && p.catch) p.catch(() => {}); }
  pause() { this.v.pause(); }
  seek(f) {
    const t = sourceFrameToVideoTime(this.meta, f);
    this._t = t;
    this.v.currentTime = t;
    this.emit();
  }
  setRate(r) { this.v.playbackRate = r; }
  destroy() {
    cancelAnimationFrame(this._raf);
    if (this.useRVFC && this._rvfc && this.v.cancelVideoFrameCallback) this.v.cancelVideoFrameCallback(this._rvfc);
  }
}

class ManualClock {
  constructor(span, fps, onFrame, onState) {
    this.span = span; this.fps = fps || 30; this.onFrame = onFrame; this.onState = onState;
    this.f = span[0]; this.rate = 1; this.playing = false; this._raf = 0;
  }
  frame() { return this.f; }
  play() {
    if (this.playing) return;
    if (this.f >= this.span[1]) this.f = this.span[0];
    this.playing = true; this.onState();
    let last = performance.now();
    const step = (now) => {
      if (!this.playing) return;
      this.f = Math.min(this.span[1], this.f + (now - last) / 1000 * this.fps * this.rate);
      last = now;
      this.onFrame(this.f);
      if (this.f >= this.span[1]) { this.pause(); return; }
      this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
  }
  pause() { this.playing = false; cancelAnimationFrame(this._raf); this.onState(); this.onFrame(this.f); }
  seek(f) { this.f = Math.max(this.span[0], Math.min(this.span[1], f)); this.onFrame(this.f); }
  setRate(r) { this.rate = r; }
  destroy() { this.playing = false; cancelAnimationFrame(this._raf); }
}

/* ------------------------------------------------------------------ helpers */

function matchDomain(match) {
  let a = Infinity, b = -Infinity;
  if (Array.isArray(match.frame_range) && match.frame_range.length === 2) [a, b] = match.frame_range;
  else {
    for (const r of match.robots || []) {
      if (r.frame && r.frame.length) { a = Math.min(a, r.frame[0]); b = Math.max(b, r.frame[r.frame.length - 1]); }
    }
    for (const p of match.phases || []) { a = Math.min(a, p.start_frame); b = Math.max(b, p.end_frame); }
  }
  if (!Number.isFinite(a) || !Number.isFinite(b) || b <= a) return [0, 1];
  return [a, b];
}

function robotOrder(r) { return (r.alliance === 'red' ? 0 : 10) + (r.station || 5); }

/* ------------------------------------------------------------------ player */

/**
 * opts: ev, match (match.json), field ({meta,img,grey}), year, compact (bool),
 * onSelect (optional) called with the set of highlighted teams.
 */
export function createMatchPlayer({ ev, match, field, year, compact = false }) {
  const fps = (match.source && match.source.fps) || 30;
  const robots = (match.robots || []).map(prepareRobot).sort((a, b) => robotOrder(a) - robotOrder(b));
  const shots = Array.isArray(match.shots) ? match.shots : null;
  const phases = (match.phases || []).filter((p) => isNum(p.start_frame) && isNum(p.end_frame));
  const auto = phases.find((p) => p.phase === 'auto');
  const t0 = auto ? auto.start_frame : null;
  const selected = new Set();
  let current = 0;

  const root = h(`div.player${compact ? '.player-compact' : ''}`);
  const stage = h('div.player-stage');
  const fieldBox = h('div.player-field');
  const status = h('p.player-status', { 'aria-live': 'polite' });
  const lane = h('div.player-timeline');
  root.append(stage, lane);

  // ---- video or not
  const vmeta = match.video && match.video.url && match.video.fps && match.video.sync ? match.video : null;
  let video = null, clock = null;
  const videoBox = h('div.player-video');
  const domain = vmeta ? videoSourceSpan(vmeta) : matchDomain(match);
  const trailFrames = TRAIL_S * fps;

  // ---- field view
  const fv = new FieldView({
    field, year, perspective: 'absolute', tone: 'colour', margin: 0.15,
    label: `Top-down field map of ${match.label || match.match_key}: robot positions follow the playback.`,
    draw: (ctx, mp) => drawRobots(ctx, mp),
  });
  fieldBox.append(fv.el);

  if (vmeta) {
    video = h('video', {
      src: mediaUrl(vmeta.url), poster: vmeta.thumb ? mediaUrl(vmeta.thumb) : null,
      muted: true, playsinline: true, preload: 'metadata', width: vmeta.width || 1280, height: vmeta.height || 720,
      'aria-label': `Replay video of ${match.label || match.match_key} with the tracking overlay drawn on it (no audio)`,
    });
    video.muted = true;
    videoBox.append(video);
    stage.append(videoBox, fieldBox);
    clock = new VideoClock(video, vmeta, onFrame);
    video.addEventListener('error', () => {
      status.textContent = 'The replay video did not load, so the map plays from the tracking data alone.';
      clock.destroy();
      videoBox.remove();
      stage.classList.add('no-video');
      clock = new ManualClock(domain, fps, onFrame, syncButtons);
      bindControls();
      clock.seek(startFrame);
    }, { once: true });
  } else {
    stage.classList.add('no-video');
    stage.append(fieldBox);
    clock = new ManualClock(domain, fps, onFrame, syncButtons);
  }

  // ---- controls
  const playBtn = h('button.btn.btn-play', { type: 'button' });
  const timeOut = h('span.player-time', { 'aria-hidden': 'true' });
  const rateSel = h('select.player-rate', { 'aria-label': 'Playback speed' },
    [0.5, 1, 2, 4].map((r) => h('option', { value: r, selected: r === 1 }, `${r}×`)));
  const controls = h('div.player-controls', playBtn, timeOut, h('label.rate-wrap', h('span.sr-only', 'Speed'), rateSel));
  lane.append(controls);

  function bindControls() {
    if (video && clock instanceof VideoClock) {
      for (const e of ['play', 'pause', 'ended']) video.addEventListener(e, syncButtons);
    }
    syncButtons();
  }
  playBtn.addEventListener('click', () => { if (clock.playing) clock.pause(); else clock.play(); syncButtons(); });
  rateSel.addEventListener('change', () => clock.setRate(Number(rateSel.value)));
  function syncButtons() {
    const p = clock.playing;
    playBtn.textContent = p ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-label', p ? 'Pause playback' : 'Play the match');
    playBtn.classList.toggle('is-playing', p);
  }
  bindControls();

  // ---- timeline
  const tl = h('div.timeline', {
    tabindex: 0, role: 'slider', 'aria-label': 'Match timeline: drag or use arrow keys to move through the match',
    'aria-valuemin': 0, 'aria-valuemax': Math.round((domain[1] - domain[0]) / fps),
  });
  const tlCanvas = h('canvas', { 'aria-hidden': 'true' });
  tl.append(tlCanvas);
  lane.append(tl);
  if (!compact) lane.append(timelineKey(!!shots));
  lane.append(status);

  const GUTTER = compact ? 52 : 74;
  const PHASE_H = 22;
  const LANE_H = compact ? 9 : 15;
  const tlH = PHASE_H + 6 + robots.length * LANE_H + 6;
  let tlW = 0, tlDpr = 1, tlBg = null;
  const shotsByTeam = new Map();
  for (const s of shots || []) {
    if (!shotsByTeam.has(s.team_number)) shotsByTeam.set(s.team_number, []);
    shotsByTeam.get(s.team_number).push(s);
  }

  const xOf = (f) => GUTTER + (f - domain[0]) / (domain[1] - domain[0]) * (tlW - GUTTER - 4);
  const fOf = (x) => domain[0] + (x - GUTTER) / (tlW - GUTTER - 4) * (domain[1] - domain[0]);

  function layoutTimeline() {
    tlW = Math.floor(tl.clientWidth);
    if (!tlW) return;
    tlDpr = window.devicePixelRatio || 1;
    tlCanvas.width = Math.round(tlW * tlDpr); tlCanvas.height = Math.round(tlH * tlDpr);
    tlCanvas.style.width = `${tlW}px`; tlCanvas.style.height = `${tlH}px`;
    tlBg = document.createElement('canvas');
    tlBg.width = tlCanvas.width; tlBg.height = tlCanvas.height;
    const g = tlBg.getContext('2d');
    g.setTransform(tlDpr, 0, 0, tlDpr, 0, 0);
    drawTimelineBg(g);
    drawTimeline();
  }

  function drawTimelineBg(g) {
    g.font = '600 11px "Fira Sans Condensed", "Fira Sans", system-ui, sans-serif';
    g.textBaseline = 'middle';
    // phase bands
    const top = PHASE_H;
    g.fillStyle = '#161c30'; g.fillRect(GUTTER, 0, tlW - GUTTER - 4, top);
    const main = phases.filter((p) => p.phase !== 'teleop');
    main.forEach((p, i) => {
      const a = Math.max(GUTTER, xOf(p.start_frame)), b = Math.min(tlW - 4, xOf(p.end_frame));
      if (b <= a) return;
      const isAuto = p.phase === 'auto', isEnd = p.phase === 'endgame';
      g.fillStyle = isAuto ? 'rgba(245,184,61,0.30)' : isEnd ? 'rgba(95,212,224,0.22)' : (i % 2 ? '#222a42' : '#1c2338');
      g.fillRect(a, 0, b - a, top);
      g.fillStyle = 'rgba(14,18,35,0.9)'; g.fillRect(b - 1, 0, 1, top);
      const name = phaseName(p.phase);
      const short = name.replace('Shift ', 'S').replace('Transition', 'Tr').replace('Endgame', 'End');
      const label = g.measureText(name).width + 8 < b - a ? name : (g.measureText(short).width + 6 < b - a ? short : '');
      if (label) { g.fillStyle = COLORS.ink; g.textAlign = 'left'; g.fillText(label, a + 4, top / 2 + 1); }
    });
    g.textAlign = 'left'; g.fillStyle = COLORS.muted;
    g.fillText(compact ? 'Phase' : 'Match phase', 4, top / 2 + 1);
    // lanes
    robots.forEach((r, k) => {
      const y = top + 6 + k * LANE_H;
      const cy = y + LANE_H / 2;
      const col = r.alliance === 'red' ? COLORS.red : COLORS.blue;
      g.fillStyle = r.alliance === 'red' ? COLORS.redText : COLORS.blueText;
      g.font = `600 ${compact ? 9 : 11}px "Fira Sans Condensed", "Fira Sans", system-ui, sans-serif`;
      const tag = `${r.alliance === 'red' ? 'R' : 'B'}${r.station || ''}`;
      g.fillText(compact ? `${r.team_number}` : `${tag}  ${r.team_number}`, 4, cy + 1);
      // tracked spans
      g.strokeStyle = col; g.globalAlpha = 0.75; g.lineWidth = compact ? 2 : 3; g.lineCap = 'butt';
      for (const [a, b] of r.segments || []) {
        if (a == null || b == null || !r.frame[a] && r.frame[a] !== 0) continue;
        const xa = xOf(r.frame[a]), xb = Math.max(xa + 1, xOf(r.frame[Math.min(b, r.frame.length - 1)]));
        g.beginPath(); g.moveTo(xa, cy); g.lineTo(xb, cy); g.stroke();
      }
      g.globalAlpha = 1;
      // volleys
      for (const s of shotsByTeam.get(r.team_number) || []) {
        const xa = xOf(s.start_frame), xb = Math.max(xa + 2, xOf(s.end_frame));
        g.fillStyle = s.kind === 'pass' ? COLORS.cyan : COLORS.amber;
        if (s.kind === 'pass') g.fillRect(xa, cy - LANE_H * 0.42, xb - xa, LANE_H * 0.3);
        else g.fillRect(xa, cy - LANE_H * 0.12, xb - xa, LANE_H * 0.5);
      }
    });
  }

  function drawTimeline() {
    if (!tlBg) return;
    const g = tlCanvas.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, tlCanvas.width, tlCanvas.height);
    g.drawImage(tlBg, 0, 0);
    g.setTransform(tlDpr, 0, 0, tlDpr, 0, 0);
    const x = Math.round(xOf(current)) + 0.5;
    g.fillStyle = 'rgba(14,18,35,0.35)'; g.fillRect(GUTTER, 0, Math.max(0, x - GUTTER), tlH);
    g.strokeStyle = COLORS.amber; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, tlH); g.stroke();
    g.fillStyle = COLORS.amber;
    g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 5, 0); g.lineTo(x, 6); g.closePath(); g.fill();
  }

  let dragging = false, wasPlaying = false;
  const seekX = (clientX) => {
    const r = tlCanvas.getBoundingClientRect();
    const f = Math.max(domain[0], Math.min(domain[1], fOf(clientX - r.left)));
    clock.seek(f);
  };
  tl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    dragging = true; wasPlaying = clock.playing; if (wasPlaying) clock.pause();
    tl.setPointerCapture(e.pointerId); seekX(e.clientX); e.preventDefault(); tl.focus({ preventScroll: true });
  });
  tl.addEventListener('pointermove', (e) => { if (dragging) seekX(e.clientX); });
  const end = () => { if (!dragging) return; dragging = false; if (wasPlaying) clock.play(); syncButtons(); };
  tl.addEventListener('pointerup', end); tl.addEventListener('pointercancel', end);
  tl.addEventListener('keydown', (e) => {
    const sec = e.shiftKey ? 10 : 1;
    let f = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') f = current + sec * fps;
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') f = current - sec * fps;
    else if (e.key === 'PageUp') f = current + 10 * fps;
    else if (e.key === 'PageDown') f = current - 10 * fps;
    else if (e.key === 'Home') f = domain[0];
    else if (e.key === 'End') f = domain[1];
    else if (e.key === ' ' || e.key === 'k') { e.preventDefault(); playBtn.click(); return; }
    if (f == null) return;
    e.preventDefault();
    clock.seek(Math.max(domain[0], Math.min(domain[1], f)));
  });

  // ---- per-frame
  let lastText = '';
  function onFrame(f) {
    current = f;
    fv.draw();
    drawTimeline();
    const ph = phaseAt(phases, f);
    const mt = t0 != null ? (f - t0) / fps : (f - domain[0]) / fps;
    const phText = ph ? phaseName(ph.phase) : (t0 != null && f < t0 ? 'Before the start' : 'After the end');
    const clk = `${mt < 0 ? '-' : ''}${fmtClock(Math.abs(mt))}`;
    const text = `${phText}, ${clk} from the start of auto`;
    if (text !== lastText) {
      timeOut.replaceChildren(h('b', phText), ' ', h('span.tnum', clk));
      lastText = text;
      tl.setAttribute('aria-valuenow', Math.round((f - domain[0]) / fps));
      tl.setAttribute('aria-valuetext', text);
    }
  }

  function drawRobots(ctx, mp) {
    const f = current;
    const anySel = selected.size > 0;
    const rMark = Math.max(6, Math.min(11, mp.m(0.42)));
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    // full paths of highlighted teams
    for (const r of robots) {
      if (!selected.has(r.team_number)) continue;
      ctx.strokeStyle = r.alliance === 'red' ? COLORS.redText : COLORS.blueText;
      ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5;
      for (const [a, b] of r.segments || []) {
        ctx.beginPath();
        for (let i = a; i <= Math.min(b, r.frame.length - 1); i++) {
          const [px, py] = mp.to(r.x[i], r.y[i]);
          if (i === a) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    // active volleys
    if (shots) {
      for (const s of shots) {
        if (f < s.start_frame || f > s.end_frame + fps * 0.6 || !s.pos || !s.target) continue;
        if (anySel && !selected.has(s.team_number)) continue;
        const [ax, ay] = mp.to(s.pos[0], s.pos[1]), [bx, by] = mp.to(s.target[0], s.target[1]);
        const fade = f > s.end_frame ? 1 - (f - s.end_frame) / (fps * 0.6) : 1;
        ctx.globalAlpha = 0.85 * fade;
        ctx.strokeStyle = s.kind === 'pass' ? COLORS.cyan : COLORS.amber;
        ctx.lineWidth = 2; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(bx, by, 3, 0, Math.PI * 2); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    // trails + markers
    const pos = [];
    for (const r of robots) {
      const p = robotAt(r, f);
      if (!p) continue;
      const dim = anySel && !selected.has(r.team_number);
      const col = r.alliance === 'red' ? COLORS.red : COLORS.blue;
      // trail: walk back inside the same segment
      const s = r.seg[p.j];
      let prev = mp.to(p.x, p.y);
      for (let i = p.j; i >= 0 && r.seg[i] === s && f - r.frame[i] <= trailFrames; i--) {
        const q = mp.to(r.x[i], r.y[i]);
        const age = (f - r.frame[i]) / trailFrames;
        ctx.globalAlpha = (dim ? 0.25 : 0.85) * (1 - age);
        ctx.strokeStyle = col; ctx.lineWidth = Math.max(1.5, rMark * 0.45 * (1 - age * 0.6));
        ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
        prev = q;
      }
      ctx.globalAlpha = 1;
      pos.push({ r, p: mp.to(p.x, p.y), dim, col });
    }
    for (const { r, p, dim, col } of pos) {
      ctx.globalAlpha = dim ? 0.4 : 1;
      ctx.beginPath(); ctx.arc(p[0], p[1], rMark, 0, Math.PI * 2);
      ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = selected.has(r.team_number) ? 3 : 1.5;
      ctx.strokeStyle = selected.has(r.team_number) ? COLORS.amber : 'rgba(255,255,255,0.9)'; ctx.stroke();
    }
    const fs = compact || mp.cssW < 480 ? 10 : 12;
    ctx.font = `700 ${fs}px "Fira Sans Condensed", "Fira Sans", system-ui, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    for (const { r, p, dim } of pos) {
      ctx.globalAlpha = dim ? 0.45 : 1;
      const t = String(r.team_number), y = p[1] - rMark - 2;
      ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(14,18,35,0.92)'; ctx.strokeText(t, p[0], y);
      ctx.fillStyle = COLORS.ink; ctx.fillText(t, p[0], y);
    }
    ctx.globalAlpha = 1;
  }

  const ro = new ResizeObserver(() => layoutTimeline());
  ro.observe(tl);

  const startFrame = t0 != null ? Math.min(domain[1], Math.max(domain[0], t0 + fps)) : domain[0];
  if (clock instanceof ManualClock) clock.seek(startFrame); else onFrame(startFrame);
  if (video) {
    video.addEventListener('loadedmetadata', () => { if (!video.currentTime) clock.seek(startFrame); }, { once: true });
  }

  return {
    el: root,
    robots,
    shots,
    selected,
    get frame() { return current; },
    toggle(team) {
      if (selected.has(team)) selected.delete(team); else selected.add(team);
      fv.draw();
      return selected.has(team);
    },
    seek(f) { clock.seek(f); },
    destroy() { clock && clock.destroy(); fv.destroy(); ro.disconnect(); if (video) { video.pause(); video.removeAttribute('src'); video.load(); } },
  };
}

function timelineKey(hasShots) {
  return h('ul.legend.timeline-key', { 'aria-label': 'Timeline key' },
    h('li', h('span.key-swatch.key-track', { 'aria-hidden': 'true' }), 'Line: robot tracked (gaps are where we lost it)'),
    hasShots ? h('li', h('span.key-swatch.key-shot', { 'aria-hidden': 'true' }), 'Shooting volley') : null,
    hasShots ? h('li', h('span.key-swatch.key-pass', { 'aria-hidden': 'true' }), 'Passing volley') : null);
}

/** Lineup panel with per-team highlight toggles. */
export function lineupPanel(ev, match, player) {
  const byAlliance = { red: [], blue: [] };
  for (const r of player.robots) (byAlliance[r.alliance] || (byAlliance[r.alliance] = [])).push(r);
  const vol = new Map();
  for (const s of player.shots || []) {
    const v = vol.get(s.team_number) || { shot: 0, pass: 0, balls: 0, ballsKnown: false };
    v[s.kind === 'pass' ? 'pass' : 'shot'] += 1;
    if (isNum(s.balls) && s.kind !== 'pass') { v.balls += s.balls; v.ballsKnown = true; }
    vol.set(s.team_number, v);
  }
  const col = (alliance) => {
    const list = (match.alliances && match.alliances[alliance]) || [];
    const rows = list.map((team, i) => {
      const r = player.robots.find((x) => x.team_number === team);
      const st = r && r.station ? r.station : i + 1;
      const btn = h('button.chip-toggle', { type: 'button', 'aria-pressed': 'false', disabled: !r || !r.frame.length },
        h('span.sr-only', `Highlight ${team}'s path`), h('span.toggle-dot', { 'aria-hidden': 'true' }), h('span', { 'aria-hidden': 'true' }, 'Path'));
      btn.addEventListener('click', () => btn.setAttribute('aria-pressed', String(player.toggle(team))));
      const v = vol.get(team);
      return h('li.lineup-row',
        stationTag(alliance, st),
        h('a.lineup-team', { href: teamHref(ev, team) }, String(team)),
        h('span.lineup-meta',
          r && isNum(r.seen_s) && r.seen_s > 0 && r.frame.length ? `tracked ${fmtClock(r.seen_s)}` : 'not tracked',
          r && isNum(r.confirmed_share) ? `, number confirmed ${num(r.confirmed_share * 100)}%` : '',
          v ? `. ${v.shot} shooting, ${v.pass} passing volleys${v.ballsKnown ? ` (${num(v.balls)} ${v.balls === 1 ? 'ball' : 'balls'} shot)` : ''}` : ''),
        btn);
    });
    return h(`section.lineup-col.lineup-${alliance}`, { 'aria-label': `${alliance === 'red' ? 'Red' : 'Blue'} alliance` },
      h('h3.lineup-head', `${alliance === 'red' ? 'Red' : 'Blue'} alliance`), h('ul.lineup-list', rows));
  };
  return h('div.lineup', col('red'), col('blue'));
}
