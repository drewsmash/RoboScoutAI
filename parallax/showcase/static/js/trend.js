// A team's matches across events: one strip of dots per event on a shared value axis,
// with each event's average drawn as a line. Pure helpers first (tested in node), DOM after.

import { h, num, isNum } from './ui.js';

export const TREND_METRICS = [
  ['points', 'HUB points', 0],
  ['shots', 'Shots', 0],
  ['avg_speed_mps', 'Average speed (m/s)', 2],
  ['cycles', 'Cycles', 0],
];

/** "FIRST California Southern State Championship presented by Qualcomm" -> "California Southern State Championship". */
export function shortEventName(name) {
  return String(name || '').replace(/\s+presented by\b.*$/i, '').replace(/^FIRST\s+/, '').trim();
}

/** A round axis maximum and its ticks for values in 0..max: {max, ticks}. */
export function niceScale(max, target = 4) {
  if (!(max > 0)) return { max: 1, ticks: [0, 1] };
  const raw = max / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const top = Math.ceil(max / step - 1e-9) * step;
  const ticks = [];
  for (let v = 0; v <= top + step * 1e-6; v += step) ticks.push(Number(v.toFixed(6)));
  return { max: top, ticks };
}

/** Per event: the numeric values of one metric, in play order, and their mean. */
export function trendSeries(events, key) {
  return (events || []).map((e) => {
    const points = (e.matches || []).filter((m) => isNum(m[key])).map((m) => ({ label: m.label || m.match_key, value: m[key] }));
    const mean = points.length ? points.reduce((a, p) => a + p.value, 0) / points.length : null;
    return { event_key: e.event_key, name: shortEventName(e.name) || e.event_key, year: e.year, points, mean };
  });
}

/** Metrics with values at two or more events. */
export function availableMetrics(events) {
  return TREND_METRICS.filter(([k]) => trendSeries(events, k).filter((s) => s.points.length).length >= 2);
}

const NS = 'http://www.w3.org/2000/svg';
function s(tag, attrs, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const k of kids) if (k != null) el.append(k);
  return el;
}

const FULL_W = 760, NARROW_W = 520, M = { l: 46, r: 12, t: 16, b: 44 }, DOT = '#c98a1e';

/**
 * The chart element for one metric. `series` = trendSeries(...), `title` names the metric.
 * `width` is the pixel width it will be shown at: the chart is drawn at that size, not scaled
 * to it, so its labels stay readable on a phone.
 */
export function trendChart(series, title, decimals = 0, width = FULL_W) {
  const W = Math.round(Math.min(Math.max(width || FULL_W, 280), FULL_W));
  const narrow = W < NARROW_W;
  const H = narrow ? 240 : 280, GAP = narrow ? 14 : 28;
  const shown = series.filter((x) => x.points.length);
  const all = shown.flatMap((x) => x.points.map((p) => p.value));
  const { max, ticks } = niceScale(Math.max(...all, 0));
  const plotW = W - M.l - M.r, plotH = H - M.t - M.b;
  const y = (v) => M.t + plotH - (v / max) * plotH;
  const total = shown.reduce((a, x) => a + Math.max(x.points.length, 4), 0);
  const usable = plotW - GAP * (shown.length - 1);

  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'trend-svg', role: 'img',
    'aria-label': `${title} in each match, by event. ${shown.map((x) => `${x.name}: ${x.points.length} matches, average ${num(x.mean, decimals)}`).join('. ')}.` });
  for (const t of ticks) {
    svg.append(s('line', { x1: M.l, x2: W - M.r, y1: y(t), y2: y(t), class: t === 0 ? 'trend-base' : 'trend-grid' }));
    const lab = s('text', { x: M.l - 8, y: y(t) + 4, class: 'trend-tick', 'text-anchor': 'end' });
    lab.textContent = num(t, t % 1 ? 1 : 0);
    svg.append(lab);
  }
  const tip = h('div.trend-tip', { hidden: true });
  const wrap = h('div.trend', svg, tip);
  const showTip = (dot, p, ev) => {
    tip.replaceChildren(h('strong.tnum', num(p.value, decimals)), h('span', `${p.label}, ${ev.name}`));
    tip.hidden = false;
    const box = wrap.getBoundingClientRect(), d = dot.getBoundingClientRect();
    const half = tip.offsetWidth / 2;
    const cx = Math.min(Math.max(d.left + d.width / 2 - box.left, half + 4), box.width - half - 4);
    tip.style.left = `${cx}px`;
    tip.style.top = `${d.top - box.top - 8}px`;
  };
  let x0 = M.l;
  for (const ev of shown) {
    const w = usable * Math.max(ev.points.length, 4) / total;
    const stepX = w / ev.points.length;
    if (isNum(ev.mean)) svg.append(s('line', { x1: x0, x2: x0 + w, y1: y(ev.mean), y2: y(ev.mean), class: 'trend-mean' }));
    ev.points.forEach((p, i) => {
      const cx = x0 + stepX * (i + 0.5), cy = y(p.value);
      const dot = s('circle', { cx, cy, r: narrow ? 3.5 : 4.5, fill: DOT, class: 'trend-dot' });
      const hit = s('circle', { cx, cy, r: 12, class: 'trend-hit' });
      hit.addEventListener('pointerenter', () => { dot.classList.add('is-on'); showTip(dot, p, ev); });
      hit.addEventListener('pointerleave', () => { dot.classList.remove('is-on'); tip.hidden = true; });
      svg.append(dot, hit);
    });
    const maxChars = Math.max(6, Math.floor(w / 6.6));
    const full = `${ev.name}${ev.year ? ` ${ev.year}` : ''}`;
    const name = s('text', { x: x0, y: H - M.b + 20, class: 'trend-event' });
    name.textContent = full.length > maxChars ? `${full.slice(0, maxChars - 1).trimEnd()}…` : full;
    name.append(s('title', {}, full));
    const sub = s('text', { x: x0, y: H - M.b + 36, class: 'trend-tick' });
    const avg = isNum(ev.mean) ? num(ev.mean, decimals) : null;
    sub.textContent = narrow
      ? `${ev.points.length}${avg != null ? ` · avg ${avg}` : ''}`
      : `${ev.points.length} ${ev.points.length === 1 ? 'match' : 'matches'}${avg != null ? `, average ${avg}` : ''}`;
    svg.append(name, sub);
    x0 += w + GAP;
  }
  return wrap;
}
