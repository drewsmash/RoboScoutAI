// Small DOM + formatting helpers shared by every view.

/** h('a.cls#id', {href, onclick}, ...children). Children: nodes, strings, arrays, null. */
export function h(sel, attrs, ...kids) {
  if (attrs == null || typeof attrs !== 'object' || attrs instanceof Node || Array.isArray(attrs)) {
    kids.unshift(attrs); attrs = {};
  }
  const m = sel.match(/^([a-z0-9-]+)?((?:[.#][\w-]+)*)$/i);
  const el = document.createElement((m && m[1]) || 'div');
  if (m && m[2]) {
    for (const part of m[2].match(/[.#][\w-]+/g)) {
      if (part[0] === '.') el.classList.add(part.slice(1)); else el.id = part.slice(1);
    }
  }
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className += (el.className ? ' ' : '') + v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  append(el, kids);
  return el;
}

function append(el, kids) {
  for (const k of kids) {
    if (k == null || k === false) continue;
    if (Array.isArray(k)) append(el, k);
    else el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
}

export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

export function num(v, d = 0) {
  if (!isNum(v)) return '–';
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}
export function pct(v, d = 0) { return isNum(v) ? `${num(v * 100, d)}%` : '–'; }

/** Format a value with its unit the way leader boards and tables need it. */
export function fmtUnit(v, unit) {
  if (!isNum(v)) return '–';
  if (unit === '%') return pct(v);
  if (unit === 'm/s') return `${num(v, 2)} m/s`;
  if (unit === 'balls/s') return `${num(v, v >= 10 ? 0 : 1)}/s`;
  if (unit === 'pts') return num(v, 0);
  if (unit === 'balls') return num(v, 0);
  return num(v, Math.abs(v) < 10 ? 2 : 1);
}

export function fmtDateRange(a, b) {
  if (!a) return null;
  const opt = { month: 'short', day: 'numeric' };
  const da = new Date(`${a}T12:00:00`), db = b ? new Date(`${b}T12:00:00`) : null;
  if (Number.isNaN(da.getTime())) return null;
  const y = da.getFullYear();
  if (!db || Number.isNaN(db.getTime()) || a === b) return `${da.toLocaleDateString('en-US', opt)}, ${y}`;
  if (da.getMonth() === db.getMonth()) return `${da.toLocaleDateString('en-US', opt)}–${db.getDate()}, ${y}`;
  return `${da.toLocaleDateString('en-US', opt)} – ${db.toLocaleDateString('en-US', opt)}, ${y}`;
}

export function fmtClock(sec) {
  if (!isNum(sec)) return '–';
  const s = Math.max(0, sec);
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

export const ALLIANCE_NAME = { red: 'Red', blue: 'Blue' };

/** "Red 1" style station tag: colour plus the word, so colour is never the only cue. */
export function stationTag(alliance, station) {
  return h(`span.tag.tag-${alliance === 'red' ? 'red' : 'blue'}`,
    `${ALLIANCE_NAME[alliance] || alliance}${station ? ` ${station}` : ''}`);
}

export function teamLink(ev, team, cls = 'team-link') {
  return h(`a.${cls}`, { href: `/events/${encodeURIComponent(ev)}/teams/${team}` }, String(team));
}

export function loading(label = 'Loading') {
  return h('div.state.state-loading', { role: 'status' }, h('span.spinner', { 'aria-hidden': 'true' }), `${label}…`);
}

export function errorState(err, retry) {
  return h('div.state.state-error', { role: 'alert' },
    h('p', h('strong', 'This page could not load its data. '), err && err.message ? err.message : String(err)),
    retry ? h('button.btn', { type: 'button', onclick: retry }, 'Try again') : null);
}

/** Click-to-load YouTube embed. No iframe (and no request to youtube.com) until clicked. */
export function youtubePoster(key, { title = 'YouTube video', start = 0, caption = null } = {}) {
  const box = h('div.yt');
  const btn = h('button.yt-play', { type: 'button', 'aria-label': `Play ${title} (loads YouTube)` },
    h('img', { src: `https://i.ytimg.com/vi/${encodeURIComponent(key)}/hqdefault.jpg`, alt: '', loading: 'lazy', width: 480, height: 360 }),
    h('span.yt-badge', { 'aria-hidden': 'true' }, h('span.yt-tri')),
    h('span.yt-note', 'Plays from YouTube'));
  btn.addEventListener('click', () => {
    const q = new URLSearchParams({ autoplay: '1', rel: '0' });
    if (start > 0) q.set('start', String(Math.floor(start)));
    const frame = h('iframe', {
      src: `https://www.youtube-nocookie.com/embed/${encodeURIComponent(key)}?${q}`,
      title, allow: 'autoplay; encrypted-media; picture-in-picture; fullscreen', allowfullscreen: true,
      referrerpolicy: 'strict-origin-when-cross-origin',
    });
    btn.replaceWith(frame);
    frame.focus();
  });
  box.append(btn);
  return caption ? h('figure.yt-figure', box, h('figcaption', caption)) : box;
}

export function matchHref(ev, mk) { return `/events/${encodeURIComponent(ev)}/matches/${encodeURIComponent(mk)}`; }
export function teamHref(ev, t) { return `/events/${encodeURIComponent(ev)}/teams/${t}`; }
export function eventHref(ev) { return `/events/${encodeURIComponent(ev)}`; }

// JSON downloads: the server sends these as attachments (showcase/app.py /download/...).
export function matchDownloadHref(ev, mk) { return `/download/events/${encodeURIComponent(ev)}/matches/${encodeURIComponent(mk)}.json`; }
export function eventDownloadHref(ev) { return `/download/events/${encodeURIComponent(ev)}.json`; }
export const DATA_FORMAT_URL = 'https://github.com/Paradox2102/frc-vision-scorer/blob/main/showcase/DATA.md';

/** Download button + "Data format" link, with an optional muted note under them. */
export function downloadRow(href, label, note = null) {
  return h('div.download-row',
    h('a.btn.btn-quiet', { href, download: true }, label),
    h('a.download-format', { href: DATA_FORMAT_URL, target: '_blank', rel: 'noopener' },
      'Data format', h('span.sr-only', ' (opens in a new tab)')),
    note ? h('p.download-note', note) : null);
}

// ---- robot archetypes (event.json teams[].archetype)
export const BUILD_NAME = { trench: 'Trench bot', bump: 'Bump bot' };
export const SHOOTER_NAME = { drum: 'Drum', turret: 'Turret' };
/** "21.3 in", or "27–29 in" when the height is only known as a range; null without a height. */
export function archHeight(a) {
  if (!a) return null;
  const rg = a.height_range_in;
  if (Array.isArray(rg) && isNum(rg[0]) && isNum(rg[1])) {
    // a range that rounds to one whole inch reads as one figure
    return Math.round(rg[0]) === Math.round(rg[1]) ? `${num(rg[1])} in` : `${num(rg[0])}–${num(rg[1])} in`;
  }
  return isNum(a.height_in) ? `${num(a.height_in, 1)} in` : null;
}
/** One number to sort heights by (the middle of a range). */
export function archHeightValue(a) {
  if (!a) return null;
  const rg = a.height_range_in;
  if (Array.isArray(rg) && isNum(rg[0]) && isNum(rg[1])) return (rg[0] + rg[1]) / 2;
  return isNum(a.height_in) ? a.height_in : null;
}
export function archTag(kind, value) {
  const name = (kind === 'build' ? BUILD_NAME : SHOOTER_NAME)[value];
  return name ? h(`span.tag.tag-${value}`, name) : h('span.arch-none', kind === 'build' ? 'undecided' : 'not clear');
}

export const prefersReducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
