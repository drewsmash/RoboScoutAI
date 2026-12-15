/* Fuel harvest scouting panels (2026 REBUILT) for /scouting.
 *
 * scouting.html hosts one <div id="fuelRoot"> and calls two hooks:
 *   FuelUI.event(eventKey, metricKeys, year)   after an event's metric list loads
 *   FuelUI.team(teamNumber)                    when a team is selected
 * Everything else (markup, CSS, data, drawing) lives here.
 *
 * Data (spec: docs/superpowers/specs/2026-12-02-fuel-harvest-scouting.md):
 *   /api/scouting/{event}/metric/fuel_harvest          rankings, scatter, drilldown, event maps
 *   /api/scouting/{event}/metric/floor_fuel            shift_maps small multiples (lazy)
 *   /api/scouting/{event}/fuel/{match}/playback        match playback (lazy)
 */
(function () {
'use strict';

const BALL_M2 = 0.017;          // default floor area one ball covers (spec ball_area_m2)
const DENS_MAX = 0.5;           // density (floor share) at the top of the colour ramp
const DENSE_MIN = 0.12;         // FloorFuelConfig.tier_dense_min
const SPEEDS = [1, 2, 4, 8];
const PICK_FLASH_S = 1.5;       // pickup flash lifetime (match seconds)
const TRAIL_S = 3;              // robot trail length (match seconds)
const PHASE_LABEL = {auto: 'Auto', transition: 'Transition', shift1: 'Shift 1', shift2: 'Shift 2',
                     shift3: 'Shift 3', shift4: 'Shift 4', endgame: 'Endgame', unknown: 'Unknown'};
const PHASE_SHORT = {auto: 'Auto', transition: 'Tr', shift1: 'S1', shift2: 'S2', shift3: 'S3',
                     shift4: 'S4', endgame: 'End'};
const PHASE_HINT = {auto: 'Autonomous (0–20 s)', transition: 'Teleop 140–130 s left, both hubs active',
  shift1: '130–105 s left: auto-fuel winner inactive', shift2: '105–80 s left: auto-fuel winner active',
  shift3: '80–55 s left: auto-fuel winner inactive', shift4: '55–30 s left: auto-fuel winner active',
  endgame: 'Last 30 s, both hubs active'};
const SHIFT_ORDER = ['auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const ZONES = ['blue_alliance', 'neutral', 'red_alliance'];
const ZONE_LABEL = {blue_alliance: 'Blue alliance zone', neutral: 'Neutral zone', red_alliance: 'Red alliance zone'};

const F = {
  event: null, year: null, metrics: [], team: null, tok: 0,
  env: null, ff: null, ffState: 'idle', field: null,
  sort: {id: 'rank', dir: 1}, mapsSeen: false, pbSeen: false, pbVisible: false,
  built: false,
};
const PB = {
  tok: 0, key: null, data: null, t: 0, i: 0, playing: false, speed: 4, raf: 0, last: 0,
  heatI: -1, heat: null, base: null, scrubbing: false,
  layers: {heat: true, piles: true, pieces: true, robots: true, pickups: true},
  cache: new Map(), err: null, loading: false, mp: null, charts: {},
};

// ------------------------------------------------------------------ small helpers
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d = 1) => v == null || !isFinite(v) ? '—' : Number(v).toFixed(d);
const balls = v => num(v, v != null && Math.abs(v) >= 100 ? 0 : 1);     // ≈ balls: no false precision
const pct = v => v == null || !isFinite(v) ? '—' : `${Math.round(v * 100)}%`;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const pick = (o, ...ks) => { for (const k of ks) if (o && o[k] != null) return o[k]; return null; };
const cssVar = (n, fb) => (getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb);
const ek = () => encodeURIComponent(F.event);
const ballArea = () => pick(F.env?.params, 'ball_area_m2') || pick(F.env, 'ball_area_m2') || BALL_M2;

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
const harvestURL = () => `/api/scouting/${ek()}/metric/fuel_harvest`;
const playbackURL = mk => `/api/scouting/${ek()}/fuel/${encodeURIComponent(mk)}/playback`;

function matchLabel(m) {
  const key = typeof m === 'string' ? m : (m.match_key || '');
  const lvl = (typeof m === 'string' ? null : (m.comp_level || '').toLowerCase());
  if (lvl === 'qm') return `Q${m.match_number}`;
  if (lvl && lvl !== 'unknown' && m.set_number != null) return `${lvl.toUpperCase()}${m.set_number}-${m.match_number}`;
  const tail = key.split('_').pop() || key;
  const q = /^qm(\d+)$/.exec(tail);
  if (q) return `Q${q[1]}`;
  const e = /^(sf|qf|ef|f)(\d+)m(\d+)$/.exec(tail);
  return e ? `${e[1].toUpperCase()}${e[2]}-${e[3]}` : tail;
}
function matchOrder(k) {
  const tail = String(k).split('_').pop();
  const q = /^qm(\d+)$/.exec(tail);
  if (q) return [0, 0, +q[1]];
  const e = /^(ef|qf|sf|f)(\d+)m(\d+)$/.exec(tail);
  return e ? [{ef: 1, qf: 2, sf: 3, f: 4}[e[1]], +e[2], +e[3]] : [9, 0, 0];
}
const cmpMatch = (a, b) => { const x = matchOrder(a), y = matchOrder(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; };
function allianceChip(a, station) {
  if (a !== 'red' && a !== 'blue') return '';
  return `<span class="sc-all ${a}">${a === 'red' ? 'Red' : 'Blue'}${station ? ' ' + esc(station) : ''}</span>`;
}
function clockOf(fr) {
  if (!fr || fr.remaining == null) return '';
  const r = Math.max(0, fr.remaining);
  return `${Math.floor(r / 60)}:${String(Math.floor(r % 60)).padStart(2, '0')}`;
}
function teleopShift(rem) {
  if (rem > 130) return 'transition';
  for (const [n, hi, lo] of [['shift1', 130, 105], ['shift2', 105, 80], ['shift3', 80, 55], ['shift4', 55, 30]]) {
    if (rem > lo && rem <= hi) return n;
  }
  return 'endgame';
}
function niceStep(range, n) {
  const raw = range / Math.max(1, n), p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function robustMax(vals, q = 0.98) {
  const v = vals.filter(x => x > 0).sort((a, b) => a - b);
  return v.length ? v[Math.min(v.length - 1, Math.floor(q * (v.length - 1)))] : 0;
}
function lowerBound(arr, t) {           // first index with arr[i] >= t
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < t) lo = m + 1; else hi = m; }
  return lo;
}
function sizeCanvas(cv, w, h) {
  const d = window.devicePixelRatio || 1;
  cv.width = Math.round(w * d); cv.height = Math.round(h * d);
  cv.style.width = `${w}px`; cv.style.height = `${h}px`;
  const ctx = cv.getContext('2d');
  ctx.setTransform(d, 0, 0, d, 0, 0);
  return ctx;
}
function haloText(ctx, txt, x, y, fill = '#e8eaf0', halo = 'rgba(10,14,26,0.9)', w = 3) {
  ctx.lineWidth = w; ctx.strokeStyle = halo; ctx.lineJoin = 'round';
  ctx.strokeText(txt, x, y); ctx.fillStyle = fill; ctx.fillText(txt, x, y);
}
function showTip(tip, wrap, html, x, y) {
  tip.innerHTML = html; tip.style.display = 'block';
  const ww = wrap.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = `${clamp(x + 12, 2, Math.max(2, ww - tw - 2))}px`;
  tip.style.top = `${y + 14 + th > wrap.clientHeight && y - th - 10 > 0 ? y - th - 10 : y + 14}px`;
}
const hideTip = tip => { tip.style.display = 'none'; };

// ------------------------------------------------------------------ colours
// Fuel ramp: one hue family (dark amber -> pale yellow), luminance rises
// monotonically, so it reads in every colour-vision type; 0 = transparent.
const FUEL_STOPS = [[0, [122, 66, 0]], [0.3, [184, 104, 8]], [0.55, [232, 160, 26]],
                    [0.8, [255, 214, 74]], [1, [255, 247, 196]]];
function fuelRGB(t) {
  t = clamp(t, 0, 1);
  for (let i = 1; i < FUEL_STOPS.length; i++) {
    const [t1, c1] = FUEL_STOPS[i];
    if (t <= t1) {
      const [t0, c0] = FUEL_STOPS[i - 1], f = (t - t0) / (t1 - t0 || 1);
      return c0.map((v, k) => Math.round(v + f * (c1[k] - v)));
    }
  }
  return FUEL_STOPS[FUEL_STOPS.length - 1][1];
}
const FUEL_LUT = (() => {          // display value t in 0..255 -> RGBA
  const a = new Uint8ClampedArray(256 * 4);
  for (let i = 1; i < 256; i++) {
    const t = i / 255, [r, g, b] = fuelRGB(t);
    a.set([r, g, b, Math.round(255 * (0.42 + 0.58 * t))], i * 4);
  }
  return a;
})();
const fuelCSS = t => { const [r, g, b] = fuelRGB(t); return `rgb(${r},${g},${b})`; };
const FUEL_GRAD = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map(fuelCSS).join(',')})`;
// density (0..1 floor share) -> ramp index, square-root scale topped at DENS_MAX
const densT = d => d <= 0 ? 0 : Math.sqrt(Math.min(1, d / DENS_MAX));
function densLUT(scale) {
  const a = new Uint8Array(256);
  for (let u = 1; u < 256; u++) a[u] = Math.max(1, Math.round(255 * densT(u / scale)));
  return a;
}
function colours() {
  return {
    fg: cssVar('--foreground', '#e8eaf0'), muted: cssVar('--text-secondary', '#a0a8c0'),
    border: cssVar('--border', '#2a3550'), card: cssVar('--card', '#131825'),
    blue: cssVar('--blue-alliance', '#3b82f6'), red: cssVar('--red-alliance', '#ef4444'),
    own: cssVar('--cat-3', '#199e70'), neutral: cssVar('--cat-other', '#8a93a8'), steal: cssVar('--cat-2', '#d95926'),
    sel: cssVar('--st-warning', '#fab219'),
  };
}
const ZONE_FILL = c => ({blue_alliance: c.blue, neutral: 'rgb(214,160,40)', red_alliance: c.red});
const TEAM_DASH = [[], [7, 4], [2, 3]];

// ------------------------------------------------------------------ CSS
const STYLE = `
#fuelRoot { display:flex; flex-direction:column; gap:0.9rem; min-width:0; }
#fuelRoot[hidden] { display:none; }
#fuelRoot .sc-panel { min-width:0; }
.fh-units { font-size:0.76rem; color:var(--text-secondary); }
.fh-warn { font-size:0.8rem; color:var(--st-warning, #fab219); margin:-0.2rem 0 0.5rem; }
.fh-bar { display:inline-block; width:54px; height:7px; background:var(--bg-tertiary); border:1px solid var(--border);
          border-radius:3px; vertical-align:middle; margin-right:0.4rem; overflow:hidden; }
.fh-bar > i { display:block; height:100%; background:rgb(232,160,26); }
.fh-rank { min-width:960px; }
.fh-wrap { position:relative; min-width:0; }
.fh-wrap canvas { display:block; max-width:100%; }
.fh-wrap canvas.fh-field { border-radius:calc(var(--radius) - 2px); }
.fh-legend { display:inline-flex; flex-wrap:wrap; align-items:center; gap:0.3rem 0.5rem; font-size:0.76rem;
             color:var(--text-secondary); font-variant-numeric:tabular-nums; }
.fh-legend .bar { width:96px; height:8px; border-radius:2px; }
.fh-key { display:inline-flex; align-items:center; gap:0.3rem; }
.fh-sw { display:inline-block; width:10px; height:10px; border-radius:2px; flex:none; }
.fh-dot { display:inline-block; width:10px; height:10px; border-radius:50%; flex:none; }
.fh-tiles { display:grid; grid-template-columns:repeat(auto-fill, minmax(128px, 1fr)); gap:0.45rem; margin-bottom:0.75rem; }
.fh-tile { background:var(--bg-tertiary); border:1px solid var(--border); border-radius:calc(var(--radius) - 2px);
           padding:0.35rem 0.55rem; min-width:0; }
.fh-tile .v { font-size:1.1rem; font-weight:600; font-variant-numeric:tabular-nums; line-height:1.3; }
.fh-tile .v small { font-size:0.72rem; font-weight:500; color:var(--text-secondary); margin-left:0.2rem; }
.fh-tile .k { font-size:0.7rem; color:var(--text-secondary); line-height:1.25; }
.fh-drill { display:grid; grid-template-columns:minmax(0, 1.2fr) minmax(0, 1fr); gap:0.9rem; align-items:start; }
.fh-sub-h { font-size:0.82rem; font-weight:600; margin:0 0 0.3rem; display:flex; flex-wrap:wrap; gap:0.3rem 0.8rem; align-items:baseline; }
.fh-sub-h small { font-weight:400; color:var(--text-secondary); font-size:0.74rem; }
.fh-mlist { display:flex; flex-direction:column; gap:1px; max-height:460px; overflow-y:auto; }
.fh-mrow { display:grid; grid-template-columns:6.4rem minmax(60px, 1fr) 2.8rem 1.4rem; align-items:center;
           gap:0.45rem; padding:0.22rem 0.35rem; border-radius:4px; font-size:0.8rem; font-variant-numeric:tabular-nums;
           background:transparent; border:1px solid transparent; color:var(--foreground); cursor:pointer; text-align:left; width:100%; }
.fh-mrow:hover { background:var(--accent); }
.fh-mrow.sel { border-color:var(--ring); background:rgba(59,130,246,0.12); }
.fh-mrow .mk { font-weight:600; display:flex; gap:0.3rem; align-items:center; white-space:nowrap; }
.fh-mrow .tot { text-align:right; font-weight:600; }
.fh-mrow .dt { text-align:right; color:var(--text-secondary); font-size:0.74rem; }
.fh-mrow.nodata { color:var(--text-secondary); }
.fh-mrow:disabled { cursor:default; }
.fh-stack { display:flex; height:12px; border-radius:2px; overflow:hidden; min-width:0; }
.fh-stack > span { height:100%; box-shadow:inset -1px 0 0 var(--card); }
.fh-pb-head select { max-width:100%; }
.fh-pb-controls { display:flex; flex-wrap:wrap; align-items:center; gap:0.45rem 0.7rem; margin-bottom:0.5rem; }
.fh-btn { background:var(--bg-tertiary); border:1px solid var(--input); color:var(--foreground); cursor:pointer;
          border-radius:calc(var(--radius) - 2px); padding:0.25rem 0.75rem; font-size:0.85rem; min-width:5.4rem; }
.fh-btn:hover:not(:disabled) { border-color:var(--ring); }
.fh-btn:disabled { color:var(--text-secondary); cursor:default; }
.fh-scrub { flex:1 1 220px; min-width:140px; accent-color:rgb(232,160,26); }
.fh-time { font-variant-numeric:tabular-nums; font-size:0.82rem; white-space:nowrap; }
.fh-time b { font-weight:600; }
.fh-layers { display:flex; flex-wrap:wrap; gap:0.3rem 0.8rem; font-size:0.78rem; color:var(--text-secondary); }
.fh-layers label { display:inline-flex; gap:0.3rem; align-items:center; cursor:pointer; }
.fh-zone-read { display:flex; flex-wrap:wrap; gap:0.25rem 1rem; font-size:0.8rem; margin:0.4rem 0 0.2rem;
                font-variant-numeric:tabular-nums; align-items:center; }
.fh-zone-read b { font-weight:600; }
.fh-tchips { display:flex; flex-wrap:wrap; gap:0.3rem; margin:0.25rem 0 0; }
.fh-tchip { display:inline-flex; align-items:center; gap:0.35rem; font-size:0.76rem; padding:0.1rem 0.5rem;
            border-radius:999px; border:1px solid var(--border); background:transparent; color:var(--foreground);
            cursor:pointer; font-variant-numeric:tabular-nums; }
.fh-tchip:hover { border-color:var(--ring); }
.fh-tchip.on { border-color:var(--st-warning, #fab219); }
.fh-tchip .ln { width:18px; height:0; border-top:2.5px solid; flex:none; }
.fh-tchip small { color:var(--text-secondary); }
.fh-pb-msg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; text-align:center;
             color:var(--text-secondary); font-size:0.88rem; padding:1rem; pointer-events:none; }
.fh-maps { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:0.8rem; }
.fh-multi { display:grid; grid-template-columns:repeat(auto-fill, minmax(min(100%, 230px), 1fr)); gap:0.6rem; }
.fh-map { min-width:0; }
.fh-map h3 { font-size:0.84rem; font-weight:600; margin-bottom:0.2rem; }
.fh-map h3 small { display:block; font-weight:400; color:var(--text-secondary); font-size:0.74rem; white-space:nowrap;
                   overflow:hidden; text-overflow:ellipsis; }
.fh-map canvas { display:block; width:100%; border-radius:4px; }
.fh-cap { font-size:0.74rem; color:var(--text-secondary); margin-top:0.2rem; font-variant-numeric:tabular-nums; line-height:1.35; }
.fh-cap b { color:var(--foreground); font-weight:600; }
.fh-sect { font-size:0.78rem; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.04em; margin:0.9rem 0 0.35rem; }
#fuelRoot .sc-tip { white-space:normal; max-width:280px; line-height:1.4; }
@media (max-width: 1000px) {
  .fh-drill, .fh-maps { grid-template-columns:minmax(0, 1fr); }
}
@media (max-width: 560px) {
  .fh-mrow { grid-template-columns:6rem minmax(40px, 1fr) 2.6rem 1.2rem; gap:0.35rem; }
  .fh-time { white-space:normal; }
}`;

// ------------------------------------------------------------------ skeleton
function build() {
  if (F.built) return;
  F.built = true;
  const st = document.createElement('style');
  st.id = 'fuelStyle'; st.textContent = STYLE;
  document.head.appendChild(st);
  $('fuelRoot').innerHTML = `
  <section class="sc-panel" id="fhRankPanel">
    <div class="sc-panel-head">
      <h2>Fuel harvesting</h2><span class="sc-sub" id="fhRankSub"></span>
      <div class="sc-controls"><span class="fh-units" id="fhUnits"></span></div>
    </div>
    <div class="fh-warn" id="fhMissing" hidden></div>
    <div class="sc-table-wrap" id="fhRankBody"></div>
    <p class="sc-note" id="fhRankNote"></p>
  </section>

  <section class="sc-panel" id="fhScatterPanel">
    <div class="sc-panel-head">
      <h2>Harvest efficiency</h2>
      <span class="sc-sub">Does the team go where the fuel is, and how much does it get?</span>
      <div class="sc-controls"><span class="fh-legend" id="fhScatterLegend"></span></div>
    </div>
    <div class="fh-wrap" id="fhScatterWrap"><canvas id="fhScatter" aria-label="Scatter: density targeting vs balls per match"></canvas>
      <div class="sc-tip" id="fhScatterTip"></div></div>
    <p class="sc-note" id="fhScatterNote"></p>
  </section>

  <section class="sc-panel" id="fhDrillPanel">
    <div class="sc-panel-head"><h2 id="fhDrillTitle">Team drilldown</h2><span class="sc-sub" id="fhDrillSub"></span></div>
    <div id="fhDrillBody"></div>
  </section>

  <section class="sc-panel" id="fhPbPanel" tabindex="-1" aria-label="Match playback">
    <div class="sc-panel-head fh-pb-head">
      <h2>Match playback</h2><span class="sc-sub" id="fhPbSub"></span>
      <div class="sc-controls"><label for="fhPbMatch">Match</label><select class="sc-select" id="fhPbMatch"></select></div>
    </div>
    <div class="fh-pb-controls">
      <button class="fh-btn" id="fhPlay" type="button" disabled aria-label="Play">▶ Play</button>
      <span class="sc-chips" id="fhSpeed" role="group" aria-label="Playback speed">${SPEEDS.map(s =>
        `<button class="sc-chip${s === PB.speed ? ' on' : ''}" type="button" data-speed="${s}" aria-pressed="${s === PB.speed}">${s}×</button>`).join('')}</span>
      <input class="fh-scrub" id="fhScrub" type="range" min="0" max="160" step="0.1" value="0" disabled aria-label="Match time (seconds)">
      <span class="fh-time" id="fhTime">—</span>
    </div>
    <div class="fh-layers" id="fhLayers">
      <label title="Floor-fuel density (share of the floor covered by balls)"><input type="checkbox" data-layer="heat" checked> Fuel density</label>
      <label title="Outlines of dense fuel piles"><input type="checkbox" data-layer="piles" checked> Dense piles</label>
      <label title="Individually tracked balls"><input type="checkbox" data-layer="pieces" checked> Balls</label>
      <label><input type="checkbox" data-layer="robots" checked> Robots + 3 s trail</label>
      <label title="Ring where a robot intakes fuel (dashed orange = steal from the opponent's zone)"><input type="checkbox" data-layer="pickups" checked> Pickups</label>
      <span class="fh-legend" id="fhPbLegend"></span>
    </div>
    <div class="fh-wrap" id="fhPbWrap" style="margin-top:0.4rem">
      <canvas class="fh-field" id="fhPbField" aria-label="Field playback"></canvas>
      <div class="fh-pb-msg" id="fhPbMsg">Pick a match.</div>
      <div class="sc-tip" id="fhPbTip"></div>
    </div>
    <div class="fh-zone-read" id="fhZoneRead"></div>
    <div class="fh-sub-h" style="margin-top:0.5rem">Fuel on the floor by zone <small>≈ balls, stacked · click or drag to seek</small></div>
    <div class="fh-wrap" id="fhZoneWrap"><canvas id="fhZoneChart" aria-label="Fuel on the floor by zone over match time"></canvas><div class="sc-tip" id="fhZoneTip"></div></div>
    <div class="fh-sub-h" style="margin-top:0.6rem">Cumulative intake per robot <small>≈ balls picked up · solid/dashed/dotted = station 1/2/3</small></div>
    <div class="fh-wrap" id="fhIntakeWrap"><canvas id="fhIntakeChart" aria-label="Cumulative intake per team over match time"></canvas><div class="sc-tip" id="fhIntakeTip"></div></div>
    <div class="fh-tchips" id="fhTeamChips"></div>
    <p class="sc-note" id="fhPbNote">Keyboard: Space = play / pause, ← / → = step one frame (½ s), Shift + arrow = 5 s.
      Density is held (not erased) while a robot blocks the cameras' view, so a pile seems to vanish when the robot drives off it — that is when the pickup is counted.</p>
  </section>

  <section class="sc-panel" id="fhMapsPanel">
    <div class="sc-panel-head">
      <h2>Event fuel maps</h2><span class="sc-sub" id="fhMapsSub"></span>
      <div class="sc-controls"><span class="fh-legend" id="fhMapsLegend"></span></div>
    </div>
    <div class="fh-maps" id="fhMaps"></div>
    <div class="fh-sect">Fuel on the floor by phase <span style="text-transform:none;letter-spacing:0">— event-average density (floor_fuel metric)</span></div>
    <div class="fh-multi" id="fhShiftMaps"></div>
    <p class="sc-note" id="fhMapsNote"></p>
  </section>`;
  wire();
}

// ------------------------------------------------------------------ hooks
function onEvent(eventKey, metrics, year) {
  const tok = ++F.tok;
  F.event = eventKey; F.year = year || +String(eventKey).slice(0, 4) || 2026;
  F.metrics = metrics || []; F.team = null; F.env = null; F.ff = null; F.ffState = 'idle';
  F.mapsSeen = false;
  stopPlay(); PB.key = null; PB.data = null; PB.err = null; PB.cache.clear(); PB.tok++;
  const root = $('fuelRoot');
  if (!root) return;
  const show = F.metrics.includes('fuel_harvest');
  root.hidden = !show;
  if (!show) return;
  build();
  $('fhRankBody').innerHTML = '<div class="sc-empty" style="padding:1rem">Computing fuel harvesting… (the first load of an event reads every match’s floor-fuel track and can take a while)</div>';
  $('fhRankSub').textContent = ''; $('fhRankNote').textContent = ''; $('fhMissing').hidden = true;
  $('fhDrillBody').innerHTML = ''; $('fhMaps').innerHTML = ''; $('fhShiftMaps').innerHTML = '';
  $('fhPbMatch').innerHTML = ''; resetPbUI('Waiting for the event…');
  renderScatter();
  loadField(F.year).then(() => { if (tok === F.tok) redrawAll(); });
  getJSON(harvestURL()).catch(e => ({error: e.message})).then(env => {
    if (tok !== F.tok) return;
    F.env = env;
    renderAll();
    if (F.mapsSeen) loadShiftMaps();
    if (F.pbVisible) ensurePlayback();
  });
}

function onTeam(team) {
  if (!F.built || $('fuelRoot').hidden) { F.team = team; return; }
  F.team = team;
  if (!F.env) return;
  renderRankings(); renderScatter(); renderDrill(); fillMatchPicker();
  if (PB.data) {      // selected team: thicker intake line, highlighted chip + robot
    PB.charts.intake = buildChart($('fhIntakeChart'), 'intake');
    renderTeamChips(); drawPB(true);
  }
}

window.FuelUI = {event: onEvent, team: onTeam};

function selectTeamGlobal(team) {
  // the page's own selectTeam updates the team list + URL and calls FuelUI.team
  if (typeof selectTeam === 'function') selectTeam(team);   // eslint-disable-line no-undef
  else onTeam(team);
}

function renderAll() {
  renderRankings(); renderScatter(); renderDrill(); fillMatchPicker(); renderEventMaps(); renderShiftMaps();
}
function redrawAll() {
  if (!F.built || $('fuelRoot').hidden) return;
  renderScatter();
  if (F.env && !F.env.error) { renderDrill(); renderEventMaps(); renderShiftMaps(); }
  if (PB.data) { layoutPB(); drawPB(true); }
}

// ------------------------------------------------------------------ field image
async function loadField(year) {
  F.fieldCache = F.fieldCache || {};
  if (F.fieldCache[year]) { F.field = F.fieldCache[year]; return F.field; }
  let meta = null, img = null, grey = null;
  try {
    meta = await getJSON(`/api/scouting/field-image/${year}/meta`);
    img = await new Promise(res => {
      const im = new Image();
      im.onload = () => res(im); im.onerror = () => res(null);
      im.src = meta.url;
    });
  } catch (_) { meta = null; }
  if (meta && img) {      // dim greyscale crop of the field rectangle: fuel + alliance colours pop on it
    const [x0, y0] = meta.field_top_left_px, [x1, y1] = meta.field_bottom_right_px;
    grey = document.createElement('canvas');
    grey.width = Math.round(x1 - x0); grey.height = Math.round(y1 - y0);
    const g = grey.getContext('2d');
    g.filter = 'grayscale(1) brightness(0.5) contrast(0.9)';
    g.drawImage(img, x0, y0, x1 - x0, y1 - y0, 0, 0, grey.width, grey.height);
    g.filter = 'none';
  }
  F.field = F.fieldCache[year] = {meta, img, grey};
  return F.field;
}
function gridInfo(src) {
  const g = (src && src.grid) || F.env?.grid || {};
  const fm = g.field_m || F.field?.meta?.field_m || [16.541, 8.069];
  return {nx: g.nx || 67, ny: g.ny || 33, cell: g.cell_m || 0.25, L: fm[0], W: fm[1],
          az: g.alliance_zone_x || 4.03, scale: g.density_scale || 255};
}
// Field metres (x right, y up; field or alliance perspective) <-> css px of a canvas
// showing exactly the field rectangle.
function mapper(L, W, cssW) {
  let aspect = W / L;
  const meta = F.field?.meta;
  if (meta) {
    const [x0, y0] = meta.field_top_left_px, [x1, y1] = meta.field_bottom_right_px;
    aspect = (y1 - y0) / (x1 - x0);
  }
  const cssH = Math.round(cssW * aspect);
  return {L, W, cssW, cssH, ppm: cssW / L,
          to: (x, y) => [x / L * cssW, (W - y) / W * cssH],
          from: (px, py) => [px / cssW * L, W - py / cssH * W]};
}
function drawFieldBase(ctx, mp, {az, labels}) {
  ctx.fillStyle = '#10141f'; ctx.fillRect(0, 0, mp.cssW, mp.cssH);
  if (F.field?.grey) ctx.drawImage(F.field.grey, 0, 0, mp.cssW, mp.cssH);
  else {
    ctx.strokeStyle = '#3a4566'; ctx.lineWidth = 1.5; ctx.strokeRect(1, 1, mp.cssW - 2, mp.cssH - 2);
  }
  ctx.strokeStyle = 'rgba(232,234,240,0.38)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  for (const zx of [az, mp.L - az]) {
    const [x] = mp.to(zx, 0);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, mp.cssH); ctx.stroke();
  }
  ctx.setLineDash([]);
  if (labels) {
    const small = mp.cssW < 420;
    ctx.font = `600 ${small ? 9 : 10.5}px Inter, system-ui, sans-serif`; ctx.textBaseline = 'top';
    const [lx] = mp.to(az / 2, 0), [rx] = mp.to(mp.L - az / 2, 0), [cx] = mp.to(mp.L / 2, 0);
    const half = k => ctx.measureText(labels[k]).width / 2 + 4;     // keep zone labels inside the canvas
    ctx.textAlign = 'center';
    haloText(ctx, labels[0], Math.max(lx, half(0)), 4, labels[3] || '#e8eaf0');
    haloText(ctx, labels[1], cx, 4);
    haloText(ctx, labels[2], Math.min(rx, mp.cssW - half(2)), 4, labels[4] || '#e8eaf0');
  }
}
// sparse [[ix, iy, v], ...] -> crisp cell rectangles coloured by tOf(v)
function drawCells(ctx, mp, cells, cell, tOf) {
  const off = document.createElement('canvas');
  const nx = Math.ceil(mp.L / cell) + 1, ny = Math.ceil(mp.W / cell) + 1;
  off.width = nx; off.height = ny;
  const oc = off.getContext('2d'), im = oc.createImageData(nx, ny);
  for (const [ix, iy, v] of cells) {
    if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) continue;
    const t = tOf(v);
    if (t <= 0) continue;
    const k = Math.max(1, Math.round(255 * t)) * 4, p = ((ny - 1 - iy) * nx + ix) * 4;
    im.data[p] = FUEL_LUT[k]; im.data[p + 1] = FUEL_LUT[k + 1]; im.data[p + 2] = FUEL_LUT[k + 2]; im.data[p + 3] = FUEL_LUT[k + 3];
  }
  oc.putImageData(im, 0, 0);
  const [x0, y0] = mp.to(0, ny * cell), [x1, y1] = mp.to(nx * cell, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, x0, y0, x1 - x0, y1 - y0);
  ctx.imageSmoothingEnabled = true;
}

// ------------------------------------------------------------------ 1. rankings
const COLS = [
  {id: 'rank', label: '#', title: 'Rank by balls per match (tiebreak: density targeting). Low-data teams are greyed.',
   get: t => t.rank, show: t => t.rank ?? '—', cls: 'rk'},
  {id: 'team', label: 'Team', get: t => t.team_number, show: t => t.team_number, cls: 'team left'},
  {id: 'n', label: 'Matches', title: 'Matches with floor-fuel data counted / matches played',
   get: t => pick(t, 'n_counted', 'n_matches'), show: t => `${pick(t, 'n_counted', 'n_matches') ?? 0}/${t.n_matches ?? 0}`},
  {id: 'bpm', label: 'Balls/match', title: 'Rank score: ≈ balls intaken per match (floor area the robot cleared ÷ ball footprint)',
   get: t => pick(t, 'intake_balls_per_match'), show: t => num(pick(t, 'intake_balls_per_match')), score: true},
  {id: 'auto', label: 'Auto', title: '≈ balls intaken in auto, per match', get: t => pick(t, 'auto_balls_per_match'), show: t => num(pick(t, 'auto_balls_per_match'))},
  {id: 'tele', label: 'Teleop', title: '≈ balls intaken in teleop, per match', get: t => pick(t, 'teleop_balls_per_match'), show: t => num(pick(t, 'teleop_balls_per_match'))},
  {id: 'steal', label: 'Steals/match', title: "≈ balls intaken in the OPPONENT's alliance zone, per match",
   get: t => pick(t, 'steal_balls_per_match'), show: t => num(pick(t, 'steal_balls_per_match'))},
  {id: 'ss', label: 'Steal share', title: 'Steals ÷ all intake', get: stealShare, show: t => pct(stealShare(t))},
  {id: 'dt', label: 'Density targeting', title: 'Where the team picks up, as a percentile of local fuel density across all fuel on the field at that moment (intake-weighted). 100% = always the densest pile; 50% = typical spot.',
   get: dtOf, html: true, show: t => { const v = dtOf(t); return v == null ? '—' : `<span class="fh-bar" aria-hidden="true"><i style="width:${Math.round(clamp(v, 0, 1) * 100)}%"></i></span>${pct(v)}`; }},
  {id: 'ds', label: 'Dense share', title: `Share of intake from dense piles (local density ≥ ${Math.round(DENSE_MIN * 100)}% floor covered)`,
   get: t => pick(t, 'dense_share', 'dense_share_per_match'), show: t => pct(pick(t, 'dense_share', 'dense_share_per_match'))},
  {id: 'bmin', label: 'Balls/tracked min', title: '≈ balls per minute the robot was tracked (camera-visible), not per match minute', get: t => pick(t, 'balls_per_min', 'balls_per_min_per_match'), show: t => num(pick(t, 'balls_per_min', 'balls_per_min_per_match'), 2)},
  {id: 'b10', label: 'Balls/10 m', title: '≈ balls per 10 m driven (harvest efficiency per distance)', get: t => pick(t, 'balls_per_10m', 'balls_per_10m_per_match'), show: t => num(pick(t, 'balls_per_10m', 'balls_per_10m_per_match'), 2)},
];
function dtOf(t) { return pick(t, 'density_targeting', 'density_targeting_per_match'); }
function stealShare(t) {
  const s = pick(t, 'steal_share');
  if (s != null) return s;
  const a = pick(t, 'steal_balls_per_match'), b = pick(t, 'intake_balls_per_match');
  return a != null && b ? a / b : null;
}
const envTeams = () => (F.env && !F.env.error && F.env.teams) ? Object.values(F.env.teams) : [];
const teamRec = team => F.env?.teams?.[String(team)] || null;

function renderRankings() {
  const body = $('fhRankBody'), env = F.env;
  $('fhUnits').textContent = `≈ balls = floor area cleared ÷ ${ballArea()} m² per ball`;
  if (!env) return;
  if (env.error) {
    body.innerHTML = `<div class="sc-empty" style="padding:1rem">Could not compute fuel harvesting: ${esc(env.error)}</div>`;
    return;
  }
  const miss = env.floor_fuel_missing || [];
  const nWith = (env.match_summaries || []).length;
  $('fhMissing').hidden = !miss.length;
  if (miss.length) {
    $('fhMissing').innerHTML = `<span title="${esc(miss.join(', '))}">${miss.length} match${miss.length === 1 ? ' has' : 'es have'} no floor-fuel track yet and ${miss.length === 1 ? 'is' : 'are'} not counted (hover for the list).</span>`;
  }
  const rows = envTeams();
  if (!rows.length) { body.innerHTML = '<div class="sc-empty" style="padding:1rem">No team has fuel-harvest data at this event yet.</div>'; return; }
  const st = F.sort, col = COLS.find(c => c.id === st.id) || COLS[0];
  rows.sort((a, b) => {
    const va = col.get(a), vb = col.get(b);
    if (va == null && vb == null) return a.team_number - b.team_number;
    if (va == null) return 1;
    if (vb == null) return -1;
    return (va < vb ? -1 : va > vb ? 1 : 0) * st.dir || (a.rank ?? 1e9) - (b.rank ?? 1e9);
  });
  const head = `<tr>${COLS.map(c => {
    const on = c.id === st.id;
    return `<th class="${c.cls?.includes('left') ? 'left' : ''}${on ? ' sorted' : ''}" data-sort="${c.id}" tabindex="0"
      title="${esc(c.title || '')}" aria-sort="${on ? (st.dir > 0 ? 'ascending' : 'descending') : 'none'}">${esc(c.label)}${on ? `<span class="dir">${st.dir > 0 ? '▲' : '▼'}</span>` : ''}</th>`;
  }).join('')}</tr>`;
  const minM = env.params?.min_matches ?? 1;
  const html = rows.map(t => {
    const cls = ['sc-rrow', t.team_number === F.team ? 'active' : '', t.low_data ? 'low' : ''].join(' ');
    const tip = t.low_data ? ` title="Only ${pick(t, 'n_counted', 'n_matches')} match(es) with floor-fuel data (< ${minM}): treat with care"` : '';
    return `<tr class="${cls}" data-team="${esc(t.team_number)}" tabindex="0"${tip}>${COLS.map(c =>
      `<td class="${c.cls || ''}${c.score ? ' score' : ''}">${c.html ? c.show(t) : esc(c.show(t))}</td>`).join('')}</tr>`;
  }).join('');
  body.innerHTML = `<table class="sc-table sc-rank fh-rank"><thead>${head}</thead><tbody>${html}</tbody></table>`;
  const ranked = rows.filter(t => t.rank != null).length;
  $('fhRankSub').textContent = `${rows.length} teams · ${ranked} ranked · ${nWith} match${nWith === 1 ? '' : 'es'} with floor fuel`;
  $('fhRankNote').textContent = env.legend ? `${env.legend} Click a row for the team drilldown; click a header to re-sort.` :
    'A pickup = fuel disappearing from the floor within ' + (env.params?.pickup_radius_m ?? 1) + ' m of a robot as the cameras see the floor again; ' +
    'fuel the robot pushes onto nearby cells is subtracted (bulldozing is not intake). Drops no robot was near stay unattributed. ' +
    'Steals = intake inside the opponent alliance zone. Click a row for the team drilldown; click a header to re-sort.';
}

// ------------------------------------------------------------------ 2. scatter
function renderScatter() {
  if (!F.built) return;
  const cv = $('fhScatter'), wrap = $('fhScatterWrap'), c = colours();
  const cssW = Math.max(260, wrap.clientWidth), cssH = Math.round(clamp(cssW * 0.5, 240, 420));
  const ctx = sizeCanvas(cv, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);
  F.scatterHits = [];
  const teams = envTeams().filter(t => pick(t, 'intake_balls_per_match') != null);
  const pts = teams.filter(t => dtOf(t) != null);
  const nNoX = teams.length - pts.length;
  $('fhScatterLegend').innerHTML =
    `<span class="fh-key"><span class="fh-dot" style="background:${c.blue};opacity:0.75"></span>bubble area = steals/match</span>` +
    `<span class="fh-key"><span class="fh-dot" style="border:1.5px solid ${c.muted}"></span>hollow = low data</span>` +
    `<span class="fh-key"><span class="fh-dot" style="background:${c.sel}"></span>selected</span>`;
  $('fhScatterNote').textContent = !F.env ? '' :
    `x = density targeting (50% = picks up where fuel is typical; right = goes for the dense piles). y = ≈ balls intaken per match. ` +
    `Grey lines: 50% targeting and the event median balls/match.` + (nNoX ? ` ${nNoX} team${nNoX === 1 ? '' : 's'} without a targeting value not shown.` : '') +
    ' Hover for numbers; click a bubble for the drilldown.';
  const padL = 46, padR = 14, padT = 14, padB = 34;
  const pw = cssW - padL - padR, ph = cssH - padT - padB;
  ctx.font = '11px Inter, system-ui, sans-serif';
  if (!pts.length) {
    ctx.fillStyle = c.muted; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(F.env ? 'No teams with harvest data yet.' : 'Loading…', cssW / 2, cssH / 2);
    return;
  }
  const xs = pts.map(dtOf), ys = pts.map(t => pick(t, 'intake_balls_per_match'));
  const sv = pts.map(t => pick(t, 'steal_balls_per_match') || 0), sMax = Math.max(0.5, ...sv);
  let x0 = Math.floor((Math.min(0.5, ...xs) - 0.05) * 10) / 10, x1 = Math.ceil((Math.max(0.5, ...xs) + 0.05) * 10) / 10;
  x0 = clamp(x0, 0, 1); x1 = clamp(x1, 0, 1); if (x1 - x0 < 0.2) { x0 = Math.max(0, x0 - 0.1); x1 = Math.min(1, x1 + 0.1); }
  const yStep = niceStep(Math.max(...ys) * 1.1 || 1, 5), y1 = Math.ceil((Math.max(...ys) * 1.08 || 1) / yStep) * yStep;
  const X = v => padL + (v - x0) / (x1 - x0) * pw, Y = v => padT + ph - v / y1 * ph;
  // grid + axes
  ctx.strokeStyle = c.border; ctx.lineWidth = 1; ctx.fillStyle = c.muted;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = 0; v <= y1 + 1e-9; v += yStep) {
    ctx.beginPath(); ctx.moveTo(padL, Y(v) + 0.5); ctx.lineTo(padL + pw, Y(v) + 0.5); ctx.globalAlpha = 0.6; ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillText(num(v, yStep < 1 ? 1 : 0), padL - 6, Y(v));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const xStep = niceStep(x1 - x0, cssW < 500 ? 4 : 8);
  for (let v = Math.ceil(x0 / xStep) * xStep; v <= x1 + 1e-9; v += xStep) ctx.fillText(pct(v), X(v), padT + ph + 5);
  ctx.fillText('Density targeting →  (percentile of fuel density where it picks up)', padL + pw / 2, padT + ph + 19);
  ctx.save(); ctx.translate(11, padT + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'middle';
  ctx.fillText('≈ balls / match', 0, 0); ctx.restore();
  // reference lines: typical density + event median
  const sortedY = [...ys].sort((a, b) => a - b), med = sortedY[Math.floor(sortedY.length / 2)];
  ctx.setLineDash([4, 4]); ctx.strokeStyle = c.muted; ctx.globalAlpha = 0.7;
  ctx.beginPath(); ctx.moveTo(X(0.5), padT); ctx.lineTo(X(0.5), padT + ph); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, Y(med)); ctx.lineTo(padL + pw, Y(med)); ctx.stroke();
  ctx.setLineDash([]); ctx.globalAlpha = 1;
  ctx.font = '10px Inter, system-ui, sans-serif'; ctx.fillStyle = c.muted; ctx.textBaseline = 'bottom'; ctx.textAlign = 'left';
  ctx.fillText(`median ${num(med)}`, padL + 4, Y(med) - 2);
  // quadrant labels
  if (cssW >= 420) {
    ctx.font = 'italic 10.5px Inter, system-ui, sans-serif'; ctx.globalAlpha = 0.85;
    ctx.textAlign = 'right'; ctx.textBaseline = 'top'; ctx.fillText('high volume · goes for dense piles', padL + pw - 4, padT + 2);
    ctx.textAlign = 'left'; ctx.fillText('high volume · sweeps sparse fuel', padL + 4, padT + 2);
    ctx.textBaseline = 'bottom'; ctx.fillText('low volume · sparse fuel', padL + 4, padT + ph - 2);
    ctx.textAlign = 'right'; ctx.fillText('finds piles · low volume', padL + pw - 4, padT + ph - 2);
    ctx.globalAlpha = 1;
  }
  // bubbles: big first so small ones stay clickable on top; selected last
  const rOf = s => 3.5 + Math.sqrt(Math.max(0, s) / sMax) * (cssW < 500 ? 11 : 16);
  const items = pts.map((t, k) => ({t, x: X(xs[k]), y: Y(ys[k]), r: rOf(sv[k])}))
    .sort((a, b) => (a.t.team_number === F.team) - (b.t.team_number === F.team) || b.r - a.r);
  for (const it of items) {
    const sel = it.t.team_number === F.team;
    ctx.beginPath(); ctx.arc(it.x, it.y, it.r, 0, Math.PI * 2);
    if (it.t.low_data && !sel) {
      ctx.lineWidth = 1.5; ctx.strokeStyle = c.muted; ctx.stroke();
    } else {
      ctx.globalAlpha = sel ? 1 : 0.6; ctx.fillStyle = sel ? c.sel : c.blue; ctx.fill(); ctx.globalAlpha = 1;
      ctx.lineWidth = sel ? 2 : 1; ctx.strokeStyle = sel ? c.fg : c.card; ctx.stroke();
    }
    F.scatterHits.push(it);
  }
  // direct labels: selected + top volume teams (skip overlaps)
  const placed = [];
  const lab = [...items].sort((a, b) => (b.t.team_number === F.team) - (a.t.team_number === F.team)
    || pick(b.t, 'intake_balls_per_match') - pick(a.t, 'intake_balls_per_match')).slice(0, cssW < 500 ? 5 : 10);
  ctx.font = '600 10.5px Inter, system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  for (const it of lab) {
    const txt = String(it.t.team_number), w = ctx.measureText(txt).width;
    let lx = it.x + it.r + 3, ly = it.y;
    if (lx + w > padL + pw) lx = it.x - it.r - 3 - w;
    const box = [lx - 1, ly - 7, lx + w + 1, ly + 7];
    if (placed.some(b => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]))) continue;
    placed.push(box);
    haloText(ctx, txt, lx, ly, it.t.team_number === F.team ? c.sel : c.fg, c.card);
  }
}
function scatterHit(e) {
  const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  let best = null, bd = 1e9;
  for (const it of F.scatterHits || []) {
    const d = Math.hypot(it.x - x, it.y - y);
    if (d < Math.max(it.r + 3, 7) && d - it.r < bd) { bd = d - it.r; best = it; }
  }
  return {best, x, y};
}

// ------------------------------------------------------------------ 3. drilldown
function renderDrill() {
  if (!F.built) return;
  const body = $('fhDrillBody'), c = colours();
  if (!F.env || F.env.error) { body.innerHTML = ''; return; }
  if (F.team == null) { $('fhDrillTitle').textContent = 'Team drilldown'; $('fhDrillSub').textContent = '';
    body.innerHTML = '<div class="sc-empty">Pick a team (list on the left, or a row / bubble above).</div>'; return; }
  const t = teamRec(F.team);
  $('fhDrillTitle').textContent = `Team drilldown — ${F.team}`;
  if (!t) { $('fhDrillSub').textContent = '';
    body.innerHTML = `<div class="sc-empty">No fuel-harvest data for ${esc(F.team)} (no match with a floor-fuel track).</div>`; return; }
  const ms = (t.matches || []).slice().sort((a, b) => cmpMatch(a.match_key, b.match_key));
  $('fhDrillSub').textContent = `${t.rank != null ? `rank ${t.rank} · ` : ''}${pick(t, 'n_counted', 'n_matches')} of ${t.n_matches} matches counted${t.low_data ? ' · low data' : ''}`;
  const tile = (k, v, sub, title) => `<div class="fh-tile" title="${esc(title || '')}"><div class="v">${v}${sub ? `<small>${sub}</small>` : ''}</div><div class="k">${k}</div></div>`;
  const tiles = [
    tile('≈ balls / match', balls(pick(t, 'intake_balls_per_match')), '', 'Mean ≈ balls intaken per counted match'),
    tile('auto / teleop', `${balls(pick(t, 'auto_balls_per_match'))} / ${balls(pick(t, 'teleop_balls_per_match'))}`, '', '≈ balls per match in auto / teleop'),
    tile('own / neutral zone', `${balls(pick(t, 'own_balls_per_match'))} / ${balls(pick(t, 'neutral_balls_per_match'))}`, '', '≈ balls per match picked up in the own alliance zone / the neutral zone'),
    tile('steals / match', num(pick(t, 'steal_balls_per_match')), pct(stealShare(t)), "≈ balls per match taken from the opponent's alliance zone (and share of all intake)"),
    tile('density targeting', pct(dtOf(t)), '', 'Percentile of local fuel density at its pickups (100% = always the densest pile on the field)'),
    tile('dense share', pct(pick(t, 'dense_share', 'dense_share_per_match')), '', 'Share of intake from dense piles'),
    tile('balls / tracked min', num(pick(t, 'balls_per_min', 'balls_per_min_per_match'), 2), '', '≈ balls per minute the robot was tracked (camera-visible), not per match minute'),
    tile(pick(t, 'path_m_per_match') != null ? `balls / 10 m · ${Math.round(pick(t, 'path_m_per_match'))} m driven/match` : 'balls / 10 m',
         num(pick(t, 'balls_per_10m', 'balls_per_10m_per_match'), 2), '', '≈ balls per 10 m driven, and metres driven per match'),
  ].join('');
  const maxTot = Math.max(1, ...ms.map(m => m.intake_balls || 0));
  const rows = ms.map(m => {
    const tot = m.intake_balls, has = tot != null, playable = has || m.floor_fuel === true;
    const seg = (v, col, name) => v > 0 ? `<span style="width:${(v / maxTot * 100).toFixed(2)}%;background:${col}" title="${name}: ≈ ${num(v)} balls"></span>` : '';
    const sel = PB.key === m.match_key ? ' sel' : '';
    const tip = has ? `${matchLabel(m)}: ≈ ${num(tot)} balls (own ${num(m.own_balls)}, neutral ${num(m.neutral_balls)}, steals ${num(m.steal_balls)}; auto ${num(m.auto_balls)}) · density targeting ${pct(m.density_targeting)} · ${m.n_pickups ?? '?'} pickups · ${m.path_m != null ? Math.round(m.path_m) + ' m driven' : ''} — click to play`
                    : playable ? `${matchLabel(m)}: not counted (too little of this robot tracked) — click to play the match`
                    : `${matchLabel(m)}: no floor-fuel data`;
    return `<button class="fh-mrow${sel}${has ? '' : ' nodata'}" type="button" data-key="${esc(m.match_key)}" title="${esc(tip)}"${playable ? '' : ' disabled'}>
      <span class="mk">${esc(matchLabel(m))}${allianceChip(m.alliance, m.station)}</span>
      <span class="fh-stack" aria-hidden="true">${has ? seg(m.own_balls, c.own, 'own zone') + seg(m.neutral_balls, c.neutral, 'neutral zone') + seg(m.steal_balls, c.steal, 'steals') : ''}</span>
      <span class="tot">${has ? num(tot) : (playable ? 'n/c' : '—')}</span><span class="dt">${playable ? '▶' : ''}</span></button>`;
  }).join('');
  body.innerHTML = `<div class="fh-tiles">${tiles}</div>
    <div class="fh-drill">
      <div class="fh-map">
        <div class="fh-sub-h">Where it picks up <small>all matches, own alliance wall on the left</small></div>
        <div class="fh-wrap" id="fhDrillMapWrap"><canvas id="fhDrillMap" aria-label="Pickup heatmap"></canvas><div class="sc-tip" id="fhDrillTip"></div></div>
        <div class="fh-cap" id="fhDrillCap"></div>
      </div>
      <div>
        <div class="fh-sub-h">Per match <small>≈ balls intaken · click to play</small>
          <span class="fh-legend"><span class="fh-key"><span class="fh-sw" style="background:${c.own}"></span>own zone</span>
          <span class="fh-key"><span class="fh-sw" style="background:${c.neutral}"></span>neutral</span>
          <span class="fh-key"><span class="fh-sw" style="background:${c.steal}"></span>steal</span></span></div>
        <div class="fh-mlist" id="fhMList">${rows || '<div class="sc-empty">No matches.</div>'}</div>
      </div>
    </div>`;
  const g = gridInfo(F.env), cells = t.pickup_map || [];
  const vals = cells.map(x => x[2]), vmax = robustMax(vals, 0.99) || 1, total = vals.reduce((a, b) => a + b, 0);
  const cv = $('fhDrillMap');
  const mp = drawCellMap(cv, cells, {g, tOf: v => Math.min(1, v / vmax),
    labels: ['OWN ZONE', 'NEUTRAL', 'OPPONENT ZONE']});
  const nM = pick(t, 'n_counted', 'n_matches') || 1;
  $('fhDrillCap').innerHTML = `<span class="fh-legend">0<span class="bar" style="background:${FUEL_GRAD}"></span>≥ ${num(vmax, vmax < 10 ? 1 : 0)} balls per ${g.cell} m cell</span>` +
    ` · <b>≈ ${num(total, 0)}</b> balls in ${nM} match${nM === 1 ? '' : 'es'} · linear scale topped at the 99th-percentile cell`;
  attachCellHover(cv, $('fhDrillMapWrap'), $('fhDrillTip'), mp, g, cells, (v, ix, iy) =>
    `<b>≈ ${num(v)} balls</b> picked up in this ${g.cell} m cell<br>(${num(v / nM, 2)} per match) · ${num(ix * g.cell, 2)}–${num((ix + 1) * g.cell, 2)} m from own wall`);
}

function drawCellMap(cv, cells, {g, tOf, labels, labelColours}) {
  const cssW = Math.max(200, cv.parentElement.clientWidth);
  const mp = mapper(g.L, g.W, cssW);
  const ctx = sizeCanvas(cv, cssW, mp.cssH);
  drawFieldBase(ctx, mp, {az: g.az, labels: labels ? [...labels, ...(labelColours || [])] : null});
  drawCells(ctx, mp, cells, g.cell, tOf);
  return mp;
}
function attachCellHover(cv, wrap, tip, mp, g, cells, fmt) {
  const idx = new Map(cells.map(c => [c[0] * 1000 + c[1], c[2]]));
  cv.onmousemove = e => {
    const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const [fx, fy] = mp.from(px, py), ix = Math.floor(fx / g.cell), iy = Math.floor(fy / g.cell);
    const v = idx.get(ix * 1000 + iy);
    if (v == null) { hideTip(tip); return; }
    showTip(tip, wrap, fmt(v, ix, iy), px, py);
  };
  cv.onmouseleave = () => hideTip(tip);
}

// ------------------------------------------------------------------ 5. event maps
function renderEventMaps() {
  if (!F.built || !F.env || F.env.error) return;
  const em = F.env.event_maps || {}, g = gridInfo(F.env), c = colours();
  const defs = [
    {k: 'pickups', title: 'Where fuel gets picked up', hint: 'all teams'},
    {k: 'landings', title: 'Where fuel lands', hint: 'floor gains no robot explains: shots, passes, rolling balls'},
    {k: 'steals', title: 'Steals', hint: "pickups inside the opponent's alliance zone"},
  ];
  const nM = (F.env.match_summaries || []).length || 1;
  $('fhMapsSub').textContent = `${nM} match${nM === 1 ? '' : 'es'} · field view: blue wall left, red wall right`;
  $('fhMapsLegend').innerHTML = `<span>0</span><span class="bar" style="background:${FUEL_GRAD}"></span><span>≥ map top</span>`;
  $('fhMaps').innerHTML = defs.map(d => `<div class="fh-map">
      <h3>${esc(d.title)}<small title="${esc(d.hint)}">${esc(d.hint)}</small></h3>
      <div class="fh-wrap"><canvas data-map="${d.k}"></canvas><div class="sc-tip"></div></div>
      <div class="fh-cap" data-cap="${d.k}"></div></div>`).join('');
  for (const d of defs) {
    const cells = em[d.k] || [], cv = $('fhMaps').querySelector(`canvas[data-map="${d.k}"]`);
    const vals = cells.map(x => x[2]), vmax = robustMax(vals, 0.99) || 1, tot = vals.reduce((a, b) => a + b, 0);
    const mp = drawCellMap(cv, cells, {g, tOf: v => Math.min(1, v / vmax),
      labels: ['BLUE ZONE', 'NEUTRAL', 'RED ZONE'], labelColours: ['#8fb8ff', '#ff9a9a']});
    $('fhMaps').querySelector(`[data-cap="${d.k}"]`).innerHTML = cells.length
      ? `<b>≈ ${num(tot, 0)}</b> balls (${balls(tot / nM)} per match) · map top ${num(vmax, 1)} balls per ${g.cell} m cell`
      : 'no data';
    attachCellHover(cv, cv.parentElement, cv.parentElement.querySelector('.sc-tip'), mp, g, cells, (v, ix, iy) =>
      `<b>≈ ${num(v)} balls</b> over the event (${num(v / nM, 2)} per match)<br>x ${num(ix * g.cell, 2)} m, y ${num(iy * g.cell, 2)} m`);
  }
  $('fhMapsNote').textContent = 'Linear colour scale; each map is topped at its 99th-percentile cell, so a few extreme cells do not wash out the rest. ' +
    'Phase maps share one density scale (≈ balls per m² of floor) so phases compare directly.';
  void c;
}

function loadShiftMaps() {
  if (!F.metrics.includes('floor_fuel') || F.ffState !== 'idle') { renderShiftMaps(); return; }
  F.ffState = 'loading'; renderShiftMaps();
  const tok = F.tok;
  getJSON(`/api/scouting/${ek()}/metric/floor_fuel`).catch(e => ({error: e.message})).then(env => {
    if (tok !== F.tok) return;
    F.ff = env; F.ffState = 'done';
    renderShiftMaps();
  });
}
function renderShiftMaps() {
  if (!F.built) return;
  const box = $('fhShiftMaps');
  if (!F.metrics.includes('floor_fuel')) { box.innerHTML = '<div class="sc-empty">The floor_fuel metric is not available for this event.</div>'; return; }
  if (F.ffState !== 'done') { box.innerHTML = `<div class="sc-empty">${F.ffState === 'loading' ? 'Computing floor-fuel phase maps…' : 'Scroll here to load the phase maps.'}</div>`; return; }
  if (F.ff.error) { box.innerHTML = `<div class="sc-empty">Could not compute floor_fuel: ${esc(F.ff.error)}</div>`; return; }
  const sm = F.ff.shift_maps || {}, g = gridInfo(F.ff.grid ? F.ff : F.env), A = ballArea();
  const keys = SHIFT_ORDER.filter(k => sm[k]);
  if (!keys.length) { box.innerHTML = '<div class="sc-empty">No phase maps (no floor-fuel frames).</div>'; return; }
  box.innerHTML = keys.map(k => `<div class="fh-map" title="${esc(PHASE_HINT[k] || '')}">
      <h3>${esc(PHASE_LABEL[k] || k)}<small>${sm[k].n_frames || 0} snapshots</small></h3>
      <div class="fh-wrap"><canvas data-shift="${k}"></canvas><div class="sc-tip"></div></div>
      <div class="fh-cap" data-scap="${k}"></div></div>`).join('');
  for (const k of keys) {
    const cells = sm[k].cells || [], cv = box.querySelector(`canvas[data-shift="${k}"]`);
    const mp = drawCellMap(cv, cells, {g, tOf: densT});
    const balls = cells.reduce((a, x) => a + x[2], 0) * g.cell * g.cell / A;
    box.querySelector(`[data-scap="${k}"]`).innerHTML = sm[k].n_frames
      ? `avg <b>≈ ${num(balls, 0)}</b> balls on the floor` : 'no snapshots';
    attachCellHover(cv, cv.parentElement, cv.parentElement.querySelector('.sc-tip'), mp, g, cells, (v, ix, iy) =>
      `<b>${pct(v)}</b> of the floor covered on average<br>≈ ${num(v / A, 0)} balls per m² · x ${num(ix * g.cell, 2)} m, y ${num(iy * g.cell, 2)} m`);
  }
  const ms = F.ff.floor_fuel_missing || [];
  if (ms.length) box.insertAdjacentHTML('beforeend', `<div class="fh-cap" style="grid-column:1/-1">${ms.length} match${ms.length === 1 ? '' : 'es'} without floor fuel left out of the phase maps.</div>`);
  box.insertAdjacentHTML('beforeend', `<div class="fh-cap" style="grid-column:1/-1"><span class="fh-legend">0<span class="bar" style="background:${FUEL_GRAD}"></span>≥ ${num(DENS_MAX / A, 0)} balls/m² (${pct(DENS_MAX)} of the floor covered) · square-root scale</span></div>`);
}

// ------------------------------------------------------------------ 4. playback: data
function fillMatchPicker() {
  if (!F.built || !F.env || F.env.error) return;
  const sel = $('fhPbMatch');
  const sums = (F.env.match_summaries || []).slice().sort((a, b) => cmpMatch(a.match_key, b.match_key));
  const t = F.team != null ? teamRec(F.team) : null;
  const mine = t ? (t.matches || []).filter(m => m.intake_balls != null).map(m => m.match_key).sort(cmpMatch) : [];
  const label = s => {
    const ib = s.intake_balls || {};
    return `${matchLabel(s)}${ib.blue != null ? ` — blue ≈ ${num(ib.blue, 0)} · red ≈ ${num(ib.red, 0)} balls` : ''}`;
  };
  const byKey = Object.fromEntries(sums.map(s => [s.match_key, s]));
  let html = '';
  if (mine.length) html += `<optgroup label="${esc(F.team)}'s matches">${mine.map(k => `<option value="${esc(k)}">${esc(label(byKey[k] || {match_key: k}))}</option>`).join('')}</optgroup>`;
  html += `<optgroup label="All matches with floor fuel">${sums.map(s => `<option value="${esc(s.match_key)}">${esc(label(s))}</option>`).join('')}</optgroup>`;
  sel.innerHTML = html;
  const want = PB.key || mine[0] || sums[0]?.match_key;
  if (want) sel.value = want;
  if (!PB.key && !PB.loading) resetPbUI(want ? 'Scroll here or press Play to load the match.' : 'No match with floor fuel.');
}

function decodeB64(s, n) {
  const out = new Uint8Array(n);
  if (!s) return out;
  const bin = atob(s), m = Math.min(n, bin.length);
  for (let i = 0; i < m; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function prepare(data) {
  const g = gridInfo(data), n = g.nx * g.ny;
  const frames = (data.frames || []).filter(f => f.t != null).sort((a, b) => a.t - b.t);
  const P = {raw: data, g, frames, ts: frames.map(f => f.t), A: data.ball_area_m2 || ballArea()};
  P.grids = frames.map(f => decodeB64(f.d, n));
  P.lut = densLUT(g.scale);
  P.zones = frames.map(f => ZONES.map(z => {         // m² (or a full-doc zone object) -> ≈ balls
    const v = f.zones?.[z];
    return (v && typeof v === 'object' ? (v.mass || 0) : (v || 0)) / P.A;
  }));
  // robots by team per frame, for interpolation
  P.robotIdx = frames.map(f => { const m = new Map(); for (const r of f.robots || []) if (r.team != null) m.set(r.team, r); return m; });
  // alliances / stations
  const al = data.alliances || {};
  P.teamInfo = new Map();
  for (const a of ['blue', 'red']) (al[a] || []).forEach((t, k) => { if (t != null) P.teamInfo.set(+t, {alliance: a, station: k + 1}); });
  for (const f of frames) for (const r of f.robots || []) if (r.team != null && !P.teamInfo.has(r.team)) P.teamInfo.set(r.team, {alliance: r.alliance, station: 1});
  P.pickups = (data.pickups || []).filter(p => p.t != null).sort((a, b) => a.t - b.t);
  P.pickTs = P.pickups.map(p => p.t);
  // cumulative intake per team
  P.cum = new Map();
  for (const p of P.pickups) {
    if (p.team == null) continue;
    if (!P.cum.has(p.team)) P.cum.set(p.team, {ts: [], vs: [], steal: 0});
    const c = P.cum.get(p.team), prev = c.vs.length ? c.vs[c.vs.length - 1] : 0;
    c.ts.push(p.t); c.vs.push(prev + (p.balls || 0));
    if (p.zone === 'opponent') c.steal += p.balls || 0;
  }
  for (const t of P.teamInfo.keys()) if (!P.cum.has(t)) P.cum.set(t, {ts: [], vs: [], steal: 0});
  P.totals = data.team_totals || {};
  // phases (spec gives them; derive from period/remaining when missing)
  P.phases = (data.phases && data.phases.length) ? data.phases : derivePhases(frames);
  P.t0 = Math.min(0, P.ts[0] ?? 0); P.t1 = Math.max(P.ts[P.ts.length - 1] ?? 160, ...P.phases.map(p => p.t1 || 0));
  P.unattributed = P.pickups.filter(p => p.team == null).reduce((a, p) => a + (p.balls || 0), 0);
  return P;
}
function derivePhases(frames) {
  const out = [];
  let cur = null;
  for (const f of frames) {
    const n = f.period === 'auto' ? 'auto' : (f.period === 'teleop' && f.remaining != null ? teleopShift(f.remaining) : null);
    if (!n) { cur = null; continue; }
    if (cur && cur.name === n) cur.t1 = f.t;
    else { cur = {name: n, t0: f.t, t1: f.t}; out.push(cur); }
  }
  return out;
}

function ensurePlayback() {
  if (!F.env || F.env.error || PB.key || PB.loading) return;
  const k = $('fhPbMatch').value;
  if (k) loadPlayback(k, false);
}
async function loadPlayback(mk, autoplay) {
  stopPlay();
  const tok = ++PB.tok;
  PB.key = mk; PB.err = null; PB.data = null; PB.loading = true;
  if ($('fhPbMatch').value !== mk) {
    if (![...$('fhPbMatch').options].some(o => o.value === mk)) $('fhPbMatch').insertAdjacentHTML('afterbegin', `<option value="${esc(mk)}">${esc(matchLabel(mk))}</option>`);
    $('fhPbMatch').value = mk;
  }
  resetPbUI(`Loading ${esc(matchLabel(mk))} playback…`);
  markDrillSel();
  let P = PB.cache.get(mk);
  if (!P) {
    try { P = prepare(await getJSON(playbackURL(mk))); }
    catch (e) {
      if (tok !== PB.tok) return;
      PB.loading = false; PB.err = e.message;
      resetPbUI(`No playback for ${esc(matchLabel(mk))}: ${esc(e.message)}`);
      return;
    }
    if (tok !== PB.tok) return;
    PB.cache.set(mk, P);
    if (PB.cache.size > 3) PB.cache.delete(PB.cache.keys().next().value);
  }
  PB.loading = false; PB.data = P; PB.heatI = -1;
  PB.t = P.ts.length ? P.ts[0] : 0;
  $('fhPbMsg').style.display = P.frames.length >= 2 ? 'none' : '';
  if (P.frames.length < 2) $('fhPbMsg').textContent = P.frames.length ? 'Only one floor-fuel snapshot in this match — nothing to play.' : 'This match has no floor-fuel snapshots.';
  const sc = $('fhScrub');
  sc.min = P.ts[0] ?? 0; sc.max = P.ts[P.ts.length - 1] ?? 0; sc.value = PB.t;
  sc.disabled = $('fhPlay').disabled = P.frames.length < 2;
  const s = (F.env?.match_summaries || []).find(x => x.match_key === mk);
  const al = P.raw.alliances || {};
  $('fhPbSub').innerHTML = `${esc(matchLabel(mk))} · <span style="color:${colours().blue}">${esc((al.blue || []).join(' '))}</span> vs <span style="color:${colours().red}">${esc((al.red || []).join(' '))}</span>` +
    ` · ${P.frames.length} snapshots` + (s?.attributed_frac != null ? ` · ${pct(s.attributed_frac)} of floor-fuel drops attributed to a robot` : '');
  layoutPB(); drawPB(true); renderTeamChips();
  if (autoplay && P.frames.length >= 2) startPlay();
}
function resetPbUI(msg) {
  if (!F.built) return;
  $('fhPbMsg').style.display = ''; $('fhPbMsg').innerHTML = msg;
  $('fhPlay').disabled = true; $('fhScrub').disabled = true;
  $('fhTime').textContent = '—'; $('fhZoneRead').innerHTML = ''; $('fhTeamChips').innerHTML = ''; $('fhPbSub').textContent = '';
  // keep a field-shaped placeholder so the layout doesn't jump
  const wrap = $('fhPbWrap'), g = gridInfo(F.env), mp = mapper(g.L, g.W, Math.max(260, wrap.clientWidth));
  const ctx = sizeCanvas($('fhPbField'), mp.cssW, mp.cssH);
  drawFieldBase(ctx, mp, {az: g.az});
  ctx.fillStyle = 'rgba(10,14,26,0.55)'; ctx.fillRect(0, 0, mp.cssW, mp.cssH);
  for (const id of ['fhZoneChart', 'fhIntakeChart']) {
    const cv = $(id); const w = Math.max(260, cv.parentElement.clientWidth);
    sizeCanvas(cv, w, id === 'fhZoneChart' ? 150 : 170).clearRect(0, 0, w, 200);
  }
}
function markDrillSel() {
  document.querySelectorAll('#fhMList .fh-mrow').forEach(b => b.classList.toggle('sel', b.dataset.key === PB.key));
}

// ------------------------------------------------------------------ 4. playback: drawing
function layoutPB() {
  const P = PB.data;
  if (!P) return;
  const wrap = $('fhPbWrap');
  PB.col = colours();                    // cached: drawPB runs every animation frame
  const mp = PB.mp = mapper(P.g.L, P.g.W, Math.max(260, wrap.clientWidth));
  sizeCanvas($('fhPbField'), mp.cssW, mp.cssH);
  // static base: grey field + zone lines + zone labels, at device resolution
  const d = window.devicePixelRatio || 1, base = PB.base = document.createElement('canvas');
  base.width = Math.round(mp.cssW * d); base.height = Math.round(mp.cssH * d);
  const bc = base.getContext('2d'); bc.setTransform(d, 0, 0, d, 0, 0);
  drawFieldBase(bc, mp, {az: P.g.az});
  PB.heat = PB.heat && PB.heat.width === P.g.nx && PB.heat.height === P.g.ny ? PB.heat : Object.assign(document.createElement('canvas'), {width: P.g.nx, height: P.g.ny});
  PB.heatI = -1;
  PB.charts.zone = buildChart($('fhZoneChart'), 'zone');
  PB.charts.intake = buildChart($('fhIntakeChart'), 'intake');
  const c = colours();
  $('fhPbLegend').innerHTML = `<span>0</span><span class="bar" style="background:${FUEL_GRAD}"></span><span>≥ ${num(DENS_MAX / P.A, 0)} balls/m²</span>` +
    `<span class="fh-key"><span class="fh-dot" style="background:${c.blue}"></span><span class="fh-dot" style="background:${c.red}"></span>robots</span>`;
}

function frameAt(P, t) {           // index of the last frame at or before t
  const i = lowerBound(P.ts, t + 1e-6) - 1;
  return clamp(i, 0, P.frames.length - 1);
}

function paintHeat(P, i) {
  if (PB.heatI === i) return;
  PB.heatI = i;
  const {nx, ny} = P.g, grid = P.grids[i], hc = PB.heat.getContext('2d');
  const im = hc.createImageData(nx, ny), px = im.data, lut = P.lut;
  for (let iy = 0; iy < ny; iy++) {
    const row = (ny - 1 - iy) * nx, src = iy * nx;
    for (let ix = 0; ix < nx; ix++) {
      const u = grid[src + ix];
      if (!u) continue;
      const k = lut[u] * 4, p = (row + ix) * 4;
      px[p] = FUEL_LUT[k]; px[p + 1] = FUEL_LUT[k + 1]; px[p + 2] = FUEL_LUT[k + 2]; px[p + 3] = FUEL_LUT[k + 3];
    }
  }
  hc.putImageData(im, 0, 0);
}

function robotsAt(P, i, t) {
  const fa = P.frames[i], fb = P.frames[i + 1];
  if (!fb || fb.t - fa.t > 1.5) return (fa.robots || []).map(r => ({...r}));
  const f = clamp((t - fa.t) / (fb.t - fa.t || 1), 0, 1), nb = P.robotIdx[i + 1];
  const out = [];
  for (const r of fa.robots || []) {
    const q = r.team != null ? nb.get(r.team) : null;
    if (q) out.push({...r, x: r.x + f * (q.x - r.x), y: r.y + f * (q.y - r.y)});
    else if (r.team != null || f < 0.5) out.push({...r});
  }
  for (const q of fb.robots || []) {
    if (q.team == null ? f >= 0.5 : !P.robotIdx[i].has(q.team) && f >= 0.5) out.push({...q});
  }
  return out;
}

function drawPB(full) {
  const P = PB.data;
  if (!P || !PB.mp || !P.frames.length) return;
  const mp = PB.mp, c = PB.col || colours(), t = PB.t, i = frameAt(P, t), fr = P.frames[i];
  const iChanged = i !== PB.i || full;
  PB.i = i;
  const ctx = $('fhPbField').getContext('2d'), d = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(PB.base, 0, 0); ctx.setTransform(d, 0, 0, d, 0, 0);
  const L = PB.layers;
  if (L.heat) {
    paintHeat(P, i);
    const [x0, y0] = mp.to(0, P.g.ny * P.g.cell), [x1, y1] = mp.to(P.g.nx * P.g.cell, 0);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(PB.heat, x0, y0, x1 - x0, y1 - y0);
  }
  if (L.piles) {
    ctx.lineJoin = 'round';
    for (const cl of fr.clusters || []) {
      if (cl.tier !== 'dense' || !(cl.contour_m || []).length) continue;
      ctx.beginPath();
      cl.contour_m.forEach(([x, y], k) => { const [px, py] = mp.to(x, y); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.closePath();
      ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(10,14,26,0.75)'; ctx.stroke();
      ctx.lineWidth = 1.6; ctx.strokeStyle = 'rgb(255,236,150)'; ctx.stroke();
    }
  }
  if (L.pieces) {
    const r = Math.max(1.4, 0.075 * mp.ppm);
    ctx.fillStyle = 'rgba(255,224,102,0.95)'; ctx.strokeStyle = 'rgba(10,14,26,0.7)'; ctx.lineWidth = 0.75;
    ctx.beginPath();
    for (const [x, y] of fr.pieces || []) { const [px, py] = mp.to(x, y); ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, Math.PI * 2); }
    ctx.fill(); if (r > 2) ctx.stroke();
  }
  if (L.pickups) drawPickups(ctx, mp, P, t, c);
  if (L.robots) drawRobots(ctx, mp, P, i, t, c);
  // HUD
  const phase = fr.period === 'auto' ? 'auto' : (fr.period === 'teleop' && fr.remaining != null ? teleopShift(fr.remaining) : null);
  const hud = `${fr.period === 'auto' ? 'Auto' : fr.period === 'teleop' ? 'Teleop' : 'Between periods'} ${clockOf(fr)}${phase && phase !== 'auto' ? ' · ' + PHASE_LABEL[phase] : ''}`;
  ctx.font = `700 ${mp.cssW < 420 ? 10 : 12}px Inter, system-ui, sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
  haloText(ctx, hud, 6, mp.cssH - 5);
  ctx.textAlign = 'right'; haloText(ctx, `t = ${t.toFixed(1)} s`, mp.cssW - 6, mp.cssH - 5);
  // controls + readouts
  if (!PB.scrubbing) $('fhScrub').value = t;
  $('fhTime').innerHTML = `<b>${t.toFixed(1)} s</b> · ${esc(hud)}`;
  if (iChanged) {
    const z = P.zones[i], tot = z[0] + z[1] + z[2], zf = ZONE_FILL(c);
    $('fhZoneRead').innerHTML = `<span>On the floor <b>≈ ${num(tot, 0)}</b> balls:</span>` + ZONES.map((k, j) =>
      `<span class="fh-key"><span class="fh-sw" style="background:${zf[k]}"></span>${ZONE_LABEL[k]} <b>≈ ${num(z[j], 0)}</b></span>`).join('');
  }
  drawChartCursor(PB.charts.zone, t); drawChartCursor(PB.charts.intake, t);
  if (iChanged) updateTeamChips(t);
}

function drawPickups(ctx, mp, P, t, c) {
  const a = lowerBound(P.pickTs, t - PICK_FLASH_S), b = lowerBound(P.pickTs, t + 1e-6);
  ctx.font = '700 10px Inter, system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  for (let k = a; k < b; k++) {
    const p = P.pickups[k], age = clamp((t - p.t) / PICK_FLASH_S, 0, 1);
    const [px, py] = mp.to(p.x, p.y), steal = p.zone === 'opponent';
    const col = steal ? c.steal : (p.alliance === 'red' ? c.red : p.alliance === 'blue' ? c.blue : '#e8eaf0');
    const rr = 5 + age * Math.max(10, (p.balls || 1) ** 0.5 * 5);
    ctx.globalAlpha = 1 - age;
    ctx.setLineDash(steal ? [3, 2] : []);
    ctx.beginPath(); ctx.arc(px, py, rr, 0, Math.PI * 2);
    ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(10,14,26,0.7)'; ctx.stroke();
    ctx.lineWidth = 2.2; ctx.strokeStyle = col; ctx.stroke();
    ctx.setLineDash([]);
    if ((p.balls || 0) >= 1) haloText(ctx, `${steal ? 'steal ' : ''}+${num(p.balls, p.balls >= 10 ? 0 : 1)}`, px, py - rr - 2, steal ? c.steal : '#fff6c4');
    ctx.globalAlpha = 1;
  }
}

function drawRobots(ctx, mp, P, i, t, c) {
  const rad = clamp(0.3 * mp.ppm, 5.5, 17), small = mp.cssW < 480;   // ~0.6 m disc: robot-sized, leaves fuel visible
  // trails (labelled robots only)
  const j0 = Math.max(0, frameAt(P, t - TRAIL_S));
  const cur = robotsAt(P, i, t);
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  for (const r of cur) {
    if (r.team == null) continue;
    const pts = [];
    for (let j = j0; j <= i; j++) { const q = P.robotIdx[j].get(r.team); if (q) pts.push([P.ts[j], q.x, q.y]); }
    pts.push([t, r.x, r.y]);
    const col = r.alliance === 'red' ? c.red : c.blue;
    for (let k = 1; k < pts.length; k++) {
      if (pts[k][0] - pts[k - 1][0] > 1.6) continue;
      ctx.globalAlpha = 0.15 + 0.6 * (1 - (t - pts[k][0]) / TRAIL_S);
      ctx.strokeStyle = col; ctx.lineWidth = Math.max(2, rad * 0.45);
      ctx.beginPath(); ctx.moveTo(...mp.to(pts[k - 1][1], pts[k - 1][2])); ctx.lineTo(...mp.to(pts[k][1], pts[k][2])); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  // markers: anonymous first, selected team last
  cur.sort((a, b) => (a.team != null) - (b.team != null) || (a.team === F.team) - (b.team === F.team));
  ctx.font = `700 ${small ? 9.5 : 11}px Inter, system-ui, sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  for (const r of cur) {
    const [px, py] = mp.to(r.x, r.y);
    const col = r.alliance === 'red' ? c.red : r.alliance === 'blue' ? c.blue : '#8a93a8';
    const sel = r.team != null && r.team === F.team;
    ctx.beginPath(); ctx.arc(px, py, sel ? rad + 1.5 : rad, 0, Math.PI * 2);
    if (r.team == null) {
      ctx.fillStyle = 'rgba(10,14,26,0.7)'; ctx.fill();
      ctx.setLineDash([2, 2]); ctx.lineWidth = 1.5; ctx.strokeStyle = col; ctx.stroke(); ctx.setLineDash([]);
      continue;
    }
    ctx.fillStyle = col; ctx.fill();
    ctx.lineWidth = sel ? 3 : 1.75; ctx.strokeStyle = sel ? c.sel : '#f4f6fb'; ctx.stroke();
    haloText(ctx, String(r.team), px, py - rad - 3, sel ? c.sel : '#ffffff');
  }
  PB.robotsNow = cur;
}

// ---- charts under the field (zone fuel stacked area, cumulative intake lines)
function buildChart(cv, kind) {
  const P = PB.data, c = colours();
  const cssW = Math.max(260, cv.parentElement.clientWidth), cssH = kind === 'zone' ? 150 : (cssW < 500 ? 170 : 190);
  sizeCanvas(cv, cssW, cssH);
  const padL = 40, padR = kind === 'intake' ? 52 : 10, padT = 15, padB = 20;
  const pw = cssW - padL - padR, ph = cssH - padT - padB;
  const X = t => padL + (t - P.t0) / (P.t1 - P.t0 || 1) * pw;
  const ch = {cv, kind, cssW, cssH, padL, padR, padT, padB, pw, ph, X,
              T: px => P.t0 + (px - padL) / pw * (P.t1 - P.t0)};
  const d = window.devicePixelRatio || 1, base = ch.base = document.createElement('canvas');
  base.width = Math.round(cssW * d); base.height = Math.round(cssH * d);
  const ctx = base.getContext('2d'); ctx.setTransform(d, 0, 0, d, 0, 0);
  // y scale
  let yMax;
  if (kind === 'zone') yMax = Math.max(1, ...P.zones.map(z => z[0] + z[1] + z[2]));
  else yMax = Math.max(1, ...[...P.cum.values()].map(v => v.vs.length ? v.vs[v.vs.length - 1] : 0));
  const yStep = niceStep(yMax, 4), yTop = Math.ceil(yMax * 1.05 / yStep) * yStep;
  const Y = v => padT + ph - v / yTop * ph;
  ch.Y = Y; ch.yTop = yTop;
  // phase bands + labels
  ctx.font = '600 10px Inter, system-ui, sans-serif'; ctx.textBaseline = 'top'; ctx.textAlign = 'center';
  // one label style for every band: full names only if the narrowest shift band fits them
  const shiftW = P.phases.filter(p => /^shift/.test(p.name)).map(p => X(p.t1) - X(p.t0));
  const longNames = !shiftW.length || Math.min(...shiftW) > 52;
  P.phases.forEach((p, k) => {
    const a = X(p.t0), b = X(Math.max(p.t1, p.t0 + 0.5));
    ctx.fillStyle = c.fg; ctx.globalAlpha = k % 2 ? 0.035 : 0.075; ctx.fillRect(a, padT, b - a, ph); ctx.globalAlpha = 1;
    ctx.fillStyle = c.muted;
    const lbl = longNames && ctx.measureText(PHASE_LABEL[p.name] || p.name).width < b - a - 4
      ? (PHASE_LABEL[p.name] || p.name) : (PHASE_SHORT[p.name] || p.name);
    if (b - a > 14) ctx.fillText(lbl, (a + b) / 2, 1);
  });
  // y grid
  ctx.font = '10px Inter, system-ui, sans-serif'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.strokeStyle = c.border; ctx.lineWidth = 1;
  for (let v = 0; v <= yTop + 1e-9; v += yStep) {
    ctx.globalAlpha = 0.7; ctx.beginPath(); ctx.moveTo(padL, Math.round(Y(v)) + 0.5); ctx.lineTo(padL + pw, Math.round(Y(v)) + 0.5); ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillStyle = c.muted; ctx.fillText(num(v, 0), padL - 5, Y(v));
  }
  // x ticks
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let t = Math.ceil(P.t0 / 20) * 20; t <= P.t1; t += 20) ctx.fillText(`${t}s`, X(t), padT + ph + 4);
  if (kind === 'zone') {
    const zf = ZONE_FILL(c);
    // stacked areas, split where snapshots are > 1.5 s apart
    const runs = [];
    let run = [0];
    for (let k = 1; k < P.ts.length; k++) {
      if (P.ts[k] - P.ts[k - 1] > 1.5) { runs.push(run); run = []; }
      run.push(k);
    }
    runs.push(run);
    for (let z = 2; z >= 0; z--) {
      ctx.fillStyle = zf[ZONES[z]]; ctx.globalAlpha = 0.78;
      for (const rn of runs) {
        if (rn.length < 2) continue;
        ctx.beginPath();
        rn.forEach((k, q) => { const top = P.zones[k][0] + (z >= 1 ? P.zones[k][1] : 0) + (z >= 2 ? P.zones[k][2] : 0);
          q ? ctx.lineTo(X(P.ts[k]), Y(top)) : ctx.moveTo(X(P.ts[k]), Y(top)); });
        for (let q = rn.length - 1; q >= 0; q--) ctx.lineTo(X(P.ts[rn[q]]), Y(0));
        ctx.closePath(); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    // legend inside, top right
    ctx.font = '10px Inter, system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    let lx = padL + 4;
    for (const z of ZONES) {
      const s = {blue_alliance: 'blue zone', neutral: 'neutral', red_alliance: 'red zone'}[z];
      ctx.fillStyle = zf[z]; ctx.fillRect(lx, padT + 4, 9, 9);
      ctx.fillStyle = c.fg; ctx.fillText(s, lx + 12, padT + 9);
      lx += ctx.measureText(s).width + 24;
    }
  } else {
    const ends = [];
    for (const [team, v] of P.cum) {
      const info = P.teamInfo.get(team) || {alliance: null, station: 1};
      const col = info.alliance === 'red' ? c.red : c.blue, sel = team === F.team;
      ctx.strokeStyle = col; ctx.lineWidth = sel ? 3 : 1.8; ctx.setLineDash(TEAM_DASH[(info.station || 1) - 1] || []);
      ctx.beginPath(); ctx.moveTo(X(P.t0), Y(0));
      let last = 0;
      for (let k = 0; k < v.ts.length; k++) { ctx.lineTo(X(v.ts[k]), Y(last)); last = v.vs[k]; ctx.lineTo(X(v.ts[k]), Y(last)); }
      ctx.lineTo(X(P.t1), Y(last)); ctx.stroke(); ctx.setLineDash([]);
      ends.push({team, y: Y(last), col, sel, last});
    }
    // direct labels at the right end, nudged apart
    ends.sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 11) ends[k].y = ends[k - 1].y + 11;
    const over = ends.length ? ends[ends.length - 1].y - (padT + ph + 4) : 0;
    if (over > 0) ends.forEach(e => { e.y -= over; });
    ctx.font = '600 10px Inter, system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    for (const e of ends) { ctx.fillStyle = e.sel ? c.sel : e.col; ctx.fillText(String(e.team), padL + pw + 4, e.y); }
    if (!P.pickups.length) {
      ctx.fillStyle = c.muted; ctx.textAlign = 'center'; ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText('No pickups attributed in this match.', padL + pw / 2, padT + ph / 2);
    }
  }
  return ch;
}
function cumAt(v, t) { const k = lowerBound(v.ts, t + 1e-6) - 1; return k >= 0 ? v.vs[k] : 0; }
function drawChartCursor(ch, t) {
  if (!ch) return;
  const P = PB.data, c = PB.col || colours(), ctx = ch.cv.getContext('2d'), d = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, ch.cv.width, ch.cv.height); ctx.drawImage(ch.base, 0, 0);
  ctx.setTransform(d, 0, 0, d, 0, 0);
  const x = ch.X(t);
  ctx.strokeStyle = c.fg; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.9;
  ctx.beginPath(); ctx.moveTo(x, ch.padT); ctx.lineTo(x, ch.padT + ch.ph); ctx.stroke(); ctx.globalAlpha = 1;
  if (ch.kind === 'intake') {
    for (const [team, v] of P.cum) {
      const info = P.teamInfo.get(team) || {};
      ctx.beginPath(); ctx.arc(x, ch.Y(cumAt(v, t)), team === F.team ? 4 : 3, 0, Math.PI * 2);
      ctx.fillStyle = info.alliance === 'red' ? c.red : c.blue; ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = c.card; ctx.stroke();
    }
  }
}
function chartTip(ch, e, tip, wrap) {
  const P = PB.data;
  if (!P || !ch) return;
  const r = ch.cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  if (px < ch.padL || px > ch.padL + ch.pw) { hideTip(tip); return; }
  const t = clamp(ch.T(px), P.t0, P.t1), i = frameAt(P, t), c = colours();
  const ph = P.phases.find(p => t >= p.t0 && t <= p.t1);
  let html = `<b>t = ${t.toFixed(1)} s</b>${ph ? ` · ${esc(PHASE_LABEL[ph.name] || ph.name)}` : ''}<br>`;
  if (ch.kind === 'zone') {
    const z = P.zones[i], zf = ZONE_FILL(c);
    html += ZONES.map((k, j) => `<span class="fh-sw" style="background:${zf[k]}"></span> ${ZONE_LABEL[k]}: ≈ ${num(z[j], 0)} balls`).join('<br>') +
      `<br>Total ≈ ${num(z[0] + z[1] + z[2], 0)} balls (snapshot ${P.ts[i].toFixed(1)} s)`;
  } else {
    const rows = [...P.cum].map(([team, v]) => ({team, v: cumAt(v, t), info: P.teamInfo.get(team) || {}}))
      .sort((a, b) => b.v - a.v);
    html += rows.map(r => `<span class="fh-sw" style="background:${r.info.alliance === 'red' ? c.red : c.blue}"></span> ${esc(r.team)}: ≈ ${num(r.v)} balls`).join('<br>');
  }
  showTip(tip, wrap, html, px, py);
}

function renderTeamChips() {
  const P = PB.data, c = colours();
  if (!P) return;
  const order = [...P.cum.keys()].sort((a, b) => {
    const A = P.teamInfo.get(a) || {}, B = P.teamInfo.get(b) || {};
    return (A.alliance === 'red') - (B.alliance === 'red') || (A.station || 9) - (B.station || 9);
  });
  $('fhTeamChips').innerHTML = order.map(team => {
    const info = P.teamInfo.get(team) || {}, col = info.alliance === 'red' ? c.red : c.blue;
    const tot = P.totals[String(team)] || {}, final = P.cum.get(team).vs.slice(-1)[0] || 0;
    const steal = pick(tot, 'steal_balls') ?? P.cum.get(team).steal;
    const dash = (TEAM_DASH[(info.station || 1) - 1] || []).length ? (info.station === 2 ? 'dashed' : 'dotted') : 'solid';
    return `<button class="fh-tchip${team === F.team ? ' on' : ''}" type="button" data-team="${esc(team)}"
      title="${esc(`${team} (${info.alliance || '?'} ${info.station || ''}): ≈ ${num(pick(tot, 'intake_balls') ?? final)} balls intaken this match, ≈ ${num(steal)} stolen — click to select the team`)}">
      <span class="ln" style="border-top-color:${col};border-top-style:${dash}"></span>${esc(team)}
      <span data-now="${esc(team)}">0</span><small>/ ${num(pick(tot, 'intake_balls') ?? final)}${steal ? ` · ${num(steal)} stolen` : ''}</small></button>`;
  }).join('') + (P.unattributed > 0.5 ? `<span class="fh-units" style="align-self:center">+ ≈ ${num(P.unattributed)} balls picked up by unlabelled robots</span>` : '');
  updateTeamChips(PB.t);
}
function updateTeamChips(t) {
  const P = PB.data;
  if (!P) return;
  document.querySelectorAll('#fhTeamChips [data-now]').forEach(el => {
    const v = P.cum.get(+el.dataset.now);
    el.textContent = v ? num(cumAt(v, t)) : '0';
  });
}

// ---- transport
function setT(t) {
  const P = PB.data;
  if (!P || !P.frames.length) return;
  PB.t = clamp(t, P.ts[0], P.ts[P.ts.length - 1]);
  drawPB(false);
}
function startPlay() {
  const P = PB.data;
  if (!P || P.frames.length < 2) return;
  if (PB.t >= P.ts[P.ts.length - 1] - 0.05) PB.t = P.ts[0];      // replay from the start
  PB.playing = true; PB.last = performance.now();
  updatePlayBtn();
  if (!PB.raf) PB.raf = requestAnimationFrame(tick);
}
function stopPlay() {
  PB.playing = false;
  if (PB.raf) cancelAnimationFrame(PB.raf);
  PB.raf = 0;
  updatePlayBtn();
}
function togglePlay() {
  if (!PB.data) { const k = F.built && $('fhPbMatch').value; if (k) loadPlayback(k, true); return; }
  PB.playing ? stopPlay() : startPlay();
}
function updatePlayBtn() {
  if (!F.built) return;
  const b = $('fhPlay');
  b.textContent = PB.playing ? '❚❚ Pause' : '▶ Play';
  b.setAttribute('aria-label', PB.playing ? 'Pause' : 'Play');
}
function tick(now) {
  PB.raf = 0;
  if (!PB.playing || !PB.data) return;
  const P = PB.data, dt = Math.min(0.1, (now - PB.last) / 1000);
  PB.last = now;
  PB.t += dt * PB.speed;
  const end = P.ts[P.ts.length - 1];
  if (PB.t >= end) { PB.t = end; stopPlay(); }
  drawPB(false);
  if (PB.playing) PB.raf = requestAnimationFrame(tick);
}
function step(dir, big) {
  const P = PB.data;
  if (!P) return;
  stopPlay();
  if (big) { setT(PB.t + dir * 5); return; }
  const i = frameAt(P, PB.t);
  const j = dir > 0 ? Math.min(P.frames.length - 1, i + 1) : (PB.t - P.ts[i] > 0.05 ? i : Math.max(0, i - 1));
  setT(P.ts[j]);
}

// ------------------------------------------------------------------ events
function wire() {
  // rankings: sort + select
  $('fhRankBody').addEventListener('click', e => {
    const th = e.target.closest('th[data-sort]');
    if (th) {
      const id = th.dataset.sort, cur = F.sort;
      F.sort = cur.id === id ? {id, dir: -cur.dir} : {id, dir: id === 'rank' || id === 'team' ? 1 : -1};
      renderRankings(); return;
    }
    const row = e.target.closest('tr.sc-rrow');
    if (row) selectTeamGlobal(+row.dataset.team);
  });
  $('fhRankBody').addEventListener('keydown', e => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const th = e.target.closest('th[data-sort]'), row = e.target.closest('tr.sc-rrow');
    if (th || row) { e.preventDefault(); e.target.click(); }
  });
  // scatter
  const sc = $('fhScatter');
  sc.addEventListener('mousemove', e => {
    const {best, x, y} = scatterHit(e), tip = $('fhScatterTip');
    sc.style.cursor = best ? 'pointer' : 'default';
    if (!best) { hideTip(tip); return; }
    const t = best.t;
    showTip(tip, $('fhScatterWrap'), `<b>${esc(t.team_number)}</b>${t.rank != null ? ` · rank ${esc(t.rank)}` : ''}${t.low_data ? ' · <span style="color:var(--st-warning)">low data</span>' : ''}<br>` +
      `≈ ${num(pick(t, 'intake_balls_per_match'))} balls/match (auto ${num(pick(t, 'auto_balls_per_match'))})<br>` +
      `density targeting ${pct(dtOf(t))} · dense share ${pct(pick(t, 'dense_share', 'dense_share_per_match'))}<br>` +
      `steals ≈ ${num(pick(t, 'steal_balls_per_match'))}/match (${pct(stealShare(t))} of intake)<br>` +
      `${pick(t, 'n_counted', 'n_matches')} match(es)`, x, y);
  });
  sc.addEventListener('mouseleave', () => hideTip($('fhScatterTip')));
  sc.addEventListener('click', e => { const {best} = scatterHit(e); if (best) selectTeamGlobal(best.t.team_number); });
  // drilldown match rows -> playback
  $('fhDrillBody').addEventListener('click', e => {
    const b = e.target.closest('.fh-mrow[data-key]');
    if (!b || b.disabled) return;
    loadPlayback(b.dataset.key, true);
    $('fhPbPanel').scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'});
  });
  // playback controls
  $('fhPbMatch').addEventListener('change', e => loadPlayback(e.target.value, false));
  $('fhPlay').addEventListener('click', togglePlay);
  $('fhSpeed').addEventListener('click', e => {
    const b = e.target.closest('[data-speed]');
    if (!b) return;
    PB.speed = +b.dataset.speed;
    $('fhSpeed').querySelectorAll('[data-speed]').forEach(x => { const on = +x.dataset.speed === PB.speed; x.classList.toggle('on', on); x.setAttribute('aria-pressed', on); });
  });
  const scrub = $('fhScrub');
  scrub.addEventListener('input', () => { PB.scrubbing = true; stopPlay(); setT(+scrub.value); PB.scrubbing = false; });
  $('fhLayers').addEventListener('change', e => {
    const k = e.target.dataset?.layer;
    if (!k) return;
    PB.layers[k] = e.target.checked; drawPB(true);
  });
  // field hover: density under the pointer + nearest robot
  const fc = $('fhPbField');
  fc.addEventListener('mousemove', e => {
    const P = PB.data, tip = $('fhPbTip');
    if (!P || !PB.mp) return;
    const r = fc.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const [x, y] = PB.mp.from(px, py), ix = Math.floor(x / P.g.cell), iy = Math.floor(y / P.g.cell);
    const parts = [];
    const near = (PB.robotsNow || []).map(q => ({q, d: Math.hypot(q.x - x, q.y - y)})).sort((a, b) => a.d - b.d)[0];
    if (near && near.d < 0.8) parts.push(`<b>${esc(near.q.team ?? 'Unlabelled robot')}</b>${near.q.alliance ? ` (${esc(near.q.alliance)})` : ''}`);
    if (ix >= 0 && iy >= 0 && ix < P.g.nx && iy < P.g.ny) {
      const u = P.grids[PB.i][iy * P.g.nx + ix], dens = u / P.g.scale;
      parts.push(u ? `${pct(dens)} of floor covered · ≈ ${num(dens / P.A, 0)} balls/m²` : 'no fuel seen here');
    }
    const cl = (P.frames[PB.i].clusters || []).find(k => k.tier === 'dense' && Math.hypot(k.cx - x, k.cy - y) < 0.8);
    if (cl) parts.push(`dense pile ≈ ${num(cl.mass / P.A, 0)} balls`);
    if (!parts.length) { hideTip(tip); return; }
    showTip(tip, $('fhPbWrap'), parts.join('<br>') + `<br><span style="opacity:.7">x ${num(x, 1)} m, y ${num(y, 1)} m</span>`, px, py);
  });
  fc.addEventListener('mouseleave', () => hideTip($('fhPbTip')));
  fc.addEventListener('click', () => { $('fhPbPanel').focus({preventScroll: true}); togglePlay(); });
  // charts: hover readout, click / drag to seek
  for (const [id, key, tipId, wrapId] of [['fhZoneChart', 'zone', 'fhZoneTip', 'fhZoneWrap'], ['fhIntakeChart', 'intake', 'fhIntakeTip', 'fhIntakeWrap']]) {
    const cv = $(id);
    let drag = false;
    const seek = e => { const ch = PB.charts[key], P = PB.data; if (!ch || !P) return;
      const r = cv.getBoundingClientRect(); stopPlay(); setT(ch.T(e.clientX - r.left)); };
    cv.addEventListener('pointerdown', e => { if (!PB.data) return; drag = true; cv.setPointerCapture(e.pointerId); seek(e); });
    cv.addEventListener('pointermove', e => { if (drag) seek(e); chartTip(PB.charts[key], e, $(tipId), $(wrapId)); });
    cv.addEventListener('pointerup', () => { drag = false; });
    cv.addEventListener('pointerleave', () => hideTip($(tipId)));
    cv.style.cursor = 'col-resize'; cv.style.touchAction = 'pan-y';
  }
  $('fhTeamChips').addEventListener('click', e => {
    const b = e.target.closest('[data-team]');
    if (b) selectTeamGlobal(+b.dataset.team);
  });
  // keyboard: space = play/pause, arrows = step (shift = 5 s); only while the
  // playback panel is on screen and focus isn't in a text field / list
  document.addEventListener('keydown', e => {
    if (!PB.data || !F.pbVisible || e.altKey || e.ctrlKey || e.metaKey) return;
    const tg = e.target, tag = (tg.tagName || '').toLowerCase();
    if (tag === 'textarea' || tag === 'select' || tg.isContentEditable) return;
    if (tag === 'input' && tg.type !== 'range' && tg.type !== 'checkbox') return;
    const inPanel = tg === document.body || $('fhPbPanel').contains(tg);
    if (!inPanel) return;
    if (e.key === ' ' || e.code === 'Space') {
      if (tag === 'button' && tg.id !== 'fhPlay' && $('fhPbPanel').contains(tg)) return;   // let other buttons click
      if (tg.id === 'fhPlay') return;                                                     // native click toggles
      e.preventDefault(); togglePlay();
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault(); step(e.key === 'ArrowRight' ? 1 : -1, e.shiftKey);
    }
  });
  // lazy loads when sections come into view
  const io = new IntersectionObserver(entries => {
    for (const en of entries) {
      if (en.target.id === 'fhPbPanel') { F.pbVisible = en.isIntersecting; if (en.isIntersecting) ensurePlayback(); }
      if (en.target.id === 'fhMapsPanel' && en.isIntersecting && !F.mapsSeen) { F.mapsSeen = true; if (F.env) loadShiftMaps(); }
    }
  }, {rootMargin: '200px 0px'});
  io.observe($('fhPbPanel')); io.observe($('fhMapsPanel'));
  // resize: re-layout canvases (debounced)
  let rt = null, lastW = 0;
  new ResizeObserver(() => {
    const w = $('fuelRoot').clientWidth;
    if (w === lastW) return;
    lastW = w;
    clearTimeout(rt); rt = setTimeout(redrawAll, 120);
  }).observe($('fuelRoot'));
}

})();
