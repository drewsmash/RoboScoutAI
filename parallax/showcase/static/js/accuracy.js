// Accuracy figures for the "How it works" page, all read from /data/accuracy.json
// (DATA.md "Accuracy numbers"). Nothing here hard-codes a measured number: a missing or
// null value drops the sentence or the element that would have shown it.
import { h, isNum, eventHref } from './ui.js';
import { getJSON, dataUrl } from './data.js';

export async function loadAccuracy() {
  try {
    const acc = await getJSON('accuracy.json');
    return acc && typeof acc === 'object' ? acc : null;
  } catch (_) {
    return null;            // 404 or a broken file: the page falls back to prose without numbers
  }
}

// ---------------------------------------------------------------- formatting

// Shares: whole percent, one decimal below 2% so "0.8%" does not round to "1%" or "0%".
export function pc(v) {
  if (!isNum(v)) return null;
  const p = v * 100;
  if (p === 0) return '0%';
  return Math.abs(p) < 2 ? `${p.toFixed(1)}%` : `${Math.round(p)}%`;
}
export const metres = (v) => (isNum(v) ? `${v.toFixed(2)} m` : null);
// A match's year, unless its label already says it ("Hopper 2025 Qual 2").
const yearIfNew = (r) => (r.year && !String(r.label || '').includes(String(r.year)) ? r.year : null);
const dec1 = (v) => (isNum(v) ? (Number.isInteger(v) ? String(v) : v.toFixed(1)) : null);
export const secs = (v) => (isNum(v) ? `${v >= 10 ? Math.round(v) : v.toFixed(1)} s` : null);
const int = (v) => (isNum(v) ? Math.round(v).toLocaleString('en-US') : null);

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// "2026-12-05" or an ISO timestamp -> "Dec 5 2026"; read the date part as written (no time zone shift).
export function day(iso, withYear = true) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(iso || ''));
  if (!m) return null;
  return `${MONTHS[+m[2] - 1]} ${+m[3]}${withYear ? ` ${m[1]}` : ''}`;
}
const sameYear = (a, b) => String(a || '').slice(0, 4) === String(b || '').slice(0, 4);

// Change between two shares in percentage points, said plainly in either direction.
export function change(then, now) {
  if (!isNum(then) || !isNum(now)) return null;
  // One decimal, so a 1.5-point move between two rounded shares is not shown as 1 or 2.
  const r = Math.round((now - then) * 1000) / 10;
  if (r === 0) return 'no change';
  const n = Math.abs(r);
  const s = Number.isInteger(n) ? String(n) : n.toFixed(1);
  return `${s} point${n === 1 ? '' : 's'} ${r > 0 ? 'higher' : 'lower'}`;
}

// A sentence is kept only when every value in it is present.
export function S(...parts) {
  if (parts.some((p) => p === null || p === undefined || p === false)) return null;
  return parts;
}
// A paragraph of sentences, dropping the missing ones; null when none survive.
function para(...sentences) {
  const kept = sentences.filter(Boolean);
  if (!kept.length) return null;
  const out = [];
  kept.forEach((s, i) => { if (i) out.push(' '); out.push(...s); });
  return h('p', ...out);
}
const B = (t) => (t === null ? null : h('strong', t));
const plural = (n, one, many = `${one}s`) => (n === 1 ? one : many);

// "2026cur_qm37" -> "Qual 37"; finals and semis likewise; anything else as written.
export function matchName(key) {
  const k = String(key || '').replace(/^[^_]*_/, '');
  let m;
  if ((m = /^qm(\d+)$/.exec(k))) return `Qual ${m[1]}`;
  if ((m = /^sf(\d+)m(\d+)$/.exec(k))) return `Semifinal ${m[1]}`;
  if ((m = /^f(\d+)m(\d+)$/.exec(k))) return `Final ${m[2]}`;
  if ((m = /^qf(\d+)m(\d+)$/.exec(k))) return `Quarterfinal ${m[1]}`;
  return key;
}

const gt = (acc) => (acc && acc.ground_truth && typeof acc.ground_truth === 'object' ? acc.ground_truth : null);
const shares = (r) => r && ['tracked', 'right_team', 'no_team', 'wrong_team', 'missed'].every((k) => isNum(r[k]));

// ---------------------------------------------------------------- results summary

// The headline paragraphs for "How well it works". Without data: the same claims, without numbers.
export function summary(acc) {
  const g = gt(acc);
  const m = g && g.mean;
  if (!m) {
    return [
      h('p', 'We measure the pipeline against matches we tracked by hand, robot by robot. On those, it tracks most of the time a robot is visible to at least one camera and names most of what it tracks. It is rarely wrong about the team, because it leaves a robot unnamed rather than guess: a confidently wrong label does more damage than no label.'),
      h('p', 'We also run whole events straight from the videos, with no manual fixes, and they land in line with the hand-tracked matches. The measured numbers for the current pipeline are being refreshed and will appear here.'),
    ];
  }
  const where = g.n_events && g.n_seasons
    ? [`, from ${g.n_events} different ${plural(g.n_events, 'event')} across ${g.n_seasons} ${plural(g.n_seasons, 'season')}`] : [''];
  return [
    para(
      S('On ', isNum(g.n_matches) ? `${g.n_matches}` : null, ' matches we tracked by hand', ...where, ', the pipeline tracks ', B(pc(m.tracked) && `${pc(m.tracked)} of robot time`),
        ' (time a robot is visible to at least one camera).'),
      S('For ', B(pc(m.right_team) && `${pc(m.right_team)} of robot time`), ' it also has the right team number, and for ', B(pc(m.wrong_team)), ' the wrong one.'),
      S('The rest of the tracked time', pc(m.no_team) ? ` (${pc(m.no_team)})` : '', ' has no team yet, and that is on purpose: a confidently wrong label does more damage than no label.')),
    para(S('Counted in time, a robot carries the wrong team for ', B(secs(m.misid_s)), ' per match on average.')),
    para(S('Where it tracks a robot, its position is within ', metres(m.pos_err_med_m), ' of the hand track half the time, and within ', metres(m.pos_err_p90_m), ' nine times out of ten.')),
  ].filter(Boolean);
}

// ---------------------------------------------------------------- ground-truth chart

const SEGS = [
  ['right_team', 'right team', 'acc-right'],
  ['no_team', 'no team yet', 'acc-none'],
  ['wrong_team', 'wrong team', 'acc-wrong'],
  ['missed', 'missed', 'acc-missed'],
];
const pos = (v) => `${Math.max(0, Math.min(1, v)) * 100}%`;

function barRow(r, { label, sub, prev, mean = false }) {
  const segs = SEGS.map(([k, , cls]) => h(`span.acc-seg.${cls}`, { style: { flexGrow: String(Math.max(0, r[k])) } },
    k === 'right_team' && r[k] >= 0.12 ? h('span.acc-seg-label', pc(r[k])) : null));
  const marks = [];
  if (prev && isNum(prev.right_team)) {
    marks.push(h('span.acc-prev', { style: { left: pos(prev.right_team) }, title: `Right team on the earlier test: ${pc(prev.right_team)}` }));
  }
  const ranges = [];
  const sp = r.spread || null;
  for (const [k, cls] of [['right_team', 'acc-range-right'], ['tracked', 'acc-range-tracked']]) {
    const s = sp && sp[k];
    if (Array.isArray(s) && isNum(s[0]) && isNum(s[1]) && s[1] >= s[0]) {
      ranges.push(h(`span.acc-range.${cls}`, { style: { left: pos(s[0]), width: `calc(${pos(s[1] - s[0])} + 2px)` } }));
    }
  }
  const words = SEGS.map(([k, name]) => `${pc(r[k])} ${name}`).join(' · ');
  return h(`div.acc-row${mean ? '.acc-row-mean' : ''}`,
    h('div.acc-row-head', h('span.acc-row-label', label), sub ? h('span.acc-row-sub', sub) : null),
    h('div.acc-track', h('div.acc-bar', segs), marks, ranges.length ? h('div.acc-ranges', ranges) : null),
    h('p.acc-row-words', words));
}

function table(g, prevDay) {
  const prev = g.previous && g.previous.matches ? g.previous.matches : {};
  const head = ['Match', 'Right team', 'No team yet', 'Wrong team', 'Missed', 'Tracked'];
  if (prevDay) head.push(`Right team, ${prevDay} runs`);
  const hasMis = isNum((g.mean || {}).misid_s) || (g.matches || []).some((r) => isNum(r.misid_s));
  if (hasMis) head.push('Wrong team, s per match');
  head.push('Position error (median / 90th pct)');
  const rows = [];
  const cells = (r, p) => {
    const c = [pc(r.right_team), pc(r.no_team), pc(r.wrong_team), pc(r.missed), pc(r.tracked)];
    if (prevDay) c.push(p && isNum(p.right_team) ? pc(p.right_team) : '–');
    if (hasMis) c.push(secs(r.misid_s));
    c.push(metres(r.pos_err_med_m) && metres(r.pos_err_p90_m) ? `${metres(r.pos_err_med_m)} / ${metres(r.pos_err_p90_m)}` : '–');
    return c.map((t) => h('td.num', t || '–'));
  };
  (g.matches || []).filter(shares).forEach((r) => {
    rows.push(h('tr', h('th', { scope: 'row' }, `${r.label || r.match_key}${yearIfNew(r) ? ` (${r.year})` : ''}`), cells(r, prev[r.match_key])));
  });
  if (shares(g.mean)) rows.push(h('tr.acc-mean-tr', h('th', { scope: 'row' }, 'Mean'), cells(g.mean, g.previous && g.previous.mean)));
  return h('div.table-scroll', h('table.data-table.acc-table',
    h('caption.sr-only', 'Share of robot time per hand-tracked match'),
    h('thead', h('tr', head.map((t, i) => h(`th${i ? '.num' : ''}`, { scope: 'col' }, t)))),
    h('tbody', rows)));
}

export function gtChart(acc) {
  const g = gt(acc);
  if (!g || !shares(g.mean)) return null;
  const rows = (g.matches || []).filter(shares);
  const prevDay = g.previous ? dateSpan(g.previous.replay_dates, g.previous.as_of, acc.pipeline && acc.pipeline.as_of) : null;
  const prevM = g.previous && g.previous.matches ? g.previous.matches : {};
  const anySpread = rows.some((r) => r.spread && (r.spread.right_team || r.spread.tracked));
  const anyPrev = !!prevDay && (rows.some((r) => prevM[r.match_key] && isNum(prevM[r.match_key].right_team))
    || (g.previous.mean && isNum(g.previous.mean.right_team)));

  const legend = h('ul.legend.acc-legend',
    SEGS.map(([, name, cls]) => h('li', h(`span.acc-swatch.${cls}`), name)),
    anyPrev ? h('li', h('span.acc-swatch-prev'), `right team in the ${prevDay} runs`) : null,
    anySpread ? h('li', h('span.acc-swatch-range'), `range over ${isNum(g.runs_per_match) ? `the ${g.runs_per_match} runs` : 'the runs'} of each match`) : null);

  const bars = h('div.acc-bars', { 'aria-hidden': 'true' },
    barRow(g.mean, { label: 'Mean', sub: rows.length ? `of ${rows.length} ${plural(rows.length, 'match', 'matches')}` : null, prev: g.previous && g.previous.mean, mean: true }),
    rows.map((r) => barRow(r, {
      label: r.label || r.match_key,
      sub: [yearIfNew(r), isNum(r.robots) ? `${r.robots} ${plural(r.robots, 'robot')}` : null].filter(Boolean).join(' · '),
      prev: prevM[r.match_key],
    })));

  const how = [];
  if (isNum(g.runs_per_match)) how.push(`each match is the average of its newest ${g.runs_per_match} ${plural(g.runs_per_match, 'run')}`);
  if (isNum(g.match_radius_m)) how.push(`a robot counts as tracked within ${g.match_radius_m} m of the hand track`);
  if (isNum(g.grid_s)) how.push(`checked every ${g.grid_s} s`);
  return h('figure.ex-fig.ex-wide.acc-fig',
    h('h3.scene-title', 'Against the hand-tracked matches'),
    legend, bars,
    h('details.acc-details', h('summary', 'The same numbers as a table'), table(g, anyPrev ? prevDay : null)),
    h('figcaption', `Share of robot time while a robot is visible to at least one camera${how.length ? `; ${how.join(', ')}` : ''}.`));
}

// "Then vs now" for the mean of the hand-tracked matches, previous (re-scored like for like) vs now.
function dateSpan(rd, fallback, refIso) {
  if (rd && rd.first && rd.last && rd.first !== rd.last) {
    const a = /^(\d{4})-(\d{2})/.exec(rd.first), b = /^(\d{4})-(\d{2})/.exec(rd.last);
    if (a && b && a[1] === b[1] && a[2] === b[2]) return `${day(rd.first, false)}–${String(+rd.last.slice(8, 10))}`;
    return `${day(rd.first, false)}–${day(rd.last, false)}`;
  }
  return day((rd && rd.last) || fallback, !sameYear((rd && rd.last) || fallback, refIso));
}
const mChange = (a, b) => {
  const d = Math.round((b - a) * 100) / 100;
  return d === 0 ? 'no change' : `${Math.abs(d).toFixed(2)} m ${d > 0 ? 'larger' : 'smaller'}`;
};
const sChange = (a, b) => {
  const d = Math.round((b - a) * 10) / 10;
  return d === 0 ? 'no change' : `${secs(Math.abs(d))} ${d > 0 ? 'more' : 'less'}`;
};

export function thenNow(acc) {
  const g = gt(acc);
  const p = g && g.previous && g.previous.mean;
  if (!g || !p || !g.mean) return null;
  const nowIso = acc.pipeline && acc.pipeline.as_of;
  const nowDay = day(nowIso, false);
  const thenDay = dateSpan(g.previous.replay_dates, g.previous.as_of, nowIso);
  if (!nowDay || !thenDay) return null;
  const rows = [
    ['tracked', 'Tracked', pc, change],
    ['right_team', 'Right team', pc, change],
    ['no_team', 'No team yet', pc, change],
    ['wrong_team', 'Wrong team', pc, change],
    ['misid_s', 'Seconds with the wrong team, per match', secs, sChange],
    ['pos_err_med_m', 'Position error, median', metres, mChange],
    ['pos_err_p90_m', 'Position error, 90th percentile', metres, mChange],
  ].filter(([k]) => isNum(p[k]) && isNum(g.mean[k]));
  if (!rows.length) return null;
  const noise = runNoise(acc);
  const m = g.mean;
  // Where the right-team share went, said only when the numbers show it.
  let where = null;
  if (isNum(p.right_team) && isNum(m.right_team) && isNum(p.no_team) && isNum(m.no_team) && m.right_team < p.right_team && m.no_team > p.no_team) {
    const wr = isNum(p.wrong_team) && isNum(m.wrong_team) ? [p.wrong_team, m.wrong_team] : null;
    where = h('p', `The right-team share that went is in “no team yet”, which grew from ${pc(p.no_team)} to ${pc(m.no_team)}: more robots are tracked but left unnamed, rather than named wrongly.`,
      wr ? (wr[1] > wr[0] ? ` Wrong-team time did rise a little too, from ${pc(wr[0])} to ${pc(wr[1])}${isNum(p.misid_s) && isNum(m.misid_s) ? ` (${secs(p.misid_s)} to ${secs(m.misid_s)} per match)` : ''}.` : ` Wrong-team time went from ${pc(wr[0])} to ${pc(wr[1])}.`) : '');
  }
  return h('div.acc-then-now',
    h('h3.scene-title', 'Then and now'),
    h('p.acc-then-now-lede', `The same hand-tracked matches, scored the same way: the pipeline’s default runs from ${thenDay} against today’s runs (newest ${nowDay}). Mean of the matches.`),
    h('div.table-scroll', h('table.data-table.acc-table',
      h('thead', h('tr', h('th', { scope: 'col' }, 'Share of robot time, unless noted'), h('th.num', { scope: 'col' }, thenDay),
        h('th.num', { scope: 'col' }, nowDay), h('th', { scope: 'col' }, 'Change'))),
      h('tbody', rows.map(([k, name, f, c]) => h('tr', h('th', { scope: 'row' }, name),
        h('td.num', f(p[k])), h('td.num', f(m[k])), h('td', c(p[k], m[k]))))))),
    where,
    noise && noise.hi > 0 ? h('p.acc-note', `For scale: the two runs of a match currently differ by up to ${noise.hi} ${noise.hi === 1 ? 'point' : 'points'} of right-team share, so a change smaller than that is within the noise.`) : null,
    typeof g.previous.note === 'string' && g.previous.note.trim() ? h('p.acc-note', g.previous.note) : null);
}

// ---------------------------------------------------------------- whole events

function eventCard(e, browsable, since) {
  const nm = `${e.name || e.event_key}${e.year ? ` ${e.year}` : ''}`;
  const notMeasured = (label, why) => h('div.acc-ev-stat.acc-ev-none', h('dt', label), h('dd', 'Not measured', why ? h('span.acc-row-sub', why) : null));
  const cur = e.current_pipeline && isNum(e.current_pipeline.tracked) ? e.current_pipeline : null;
  const audit = e.wrong_team_audit && isNum(e.wrong_team_audit.rate) ? e.wrong_team_audit : null;
  const rd = e.replay_dates || {};
  const kv = (label, r, n) => (r && isNum(r.tracked) ? h('div.acc-ev-stat',
    h('dt', label, isNum(n) ? h('span.acc-row-sub', `${n} ${plural(n, 'match', 'matches')}`) : null),
    h('dd', h('span.acc-big', pc(r.tracked)), ' tracked', isNum(r.named) ? [h('span.acc-sep', ' · '), h('span.acc-big', pc(r.named)), ' of that named'] : null)) : null);

  const lost = Array.isArray(e.lost) ? e.lost.filter((x) => x && x.match_key) : [];
  const still = audit && isNum(audit.n_replays_still_current) ? audit.n_replays_still_current : null;
  return h('article.acc-event',
    h('h3', browsable.has(e.event_key) ? h('a', { href: eventHref(e.event_key) }, nm) : nm),
    para(
      S('We ran ', int(e.n_processed), ' of its ', int(e.n_scheduled), ' matches straight from the videos, with no manual fixes', isNum(e.n_scored) ? `; ${int(e.n_scored)} of them have real match footage and are counted here.` : '.'),
      rd.first && rd.last ? S('The replays were made between ', day(rd.first, !sameYear(rd.first, rd.last)), ' and ', day(rd.last), '.') : null),
    h('dl.acc-ev-stats',
      kv('Every replay', e, e.n_scored),
      cur ? kv('Re-run on the current pipeline', cur, e.n_current_pipeline)
        : notMeasured('Re-run on the current pipeline', isNum(e.n_current_pipeline) ? `${int(e.n_current_pipeline)} ${plural(e.n_current_pipeline, 'match', 'matches')} so far, too few` : null)),
    cur && isNum(e.n_current_pipeline) ? para(S(`${int(e.n_current_pipeline)} ${plural(e.n_current_pipeline, 'match has', 'matches have')} been re-run on the current pipeline so far; the rest of the event is from earlier versions.`)) : null,
    audit ? para(
      S('An automated audit on ', day(audit.as_of), ' found the wrong team on ', pc(audit.rate), ' of named time',
        isNum(audit.n_items) ? `, from ${int(audit.n_items)} sampled moments` : '', '.'),
      isNum(audit.judge_coverage) ? S('It can only judge moments where a bumper is readable from some camera, about ', pc(audit.judge_coverage), ' of the time.') : null,
      still !== null && isNum(e.n_scored) ? S('It still describes ', int(still), ' of the ', int(e.n_scored), ' replays; the others have been re-run since and were not re-audited.') : null,
      cur && isNum(e.n_current_pipeline) && audit.audited_replays && audit.audited_replays.last && since && audit.audited_replays.last < since
        ? S(e.n_current_pipeline === 1 ? 'The one current-pipeline replay has not' : `None of the ${int(e.n_current_pipeline)} current-pipeline replays has`, ' been audited.') : null)
      : para(S('Wrong-team audit: not measured for this event.')),
    lost.length ? h('div.acc-lost', h('p', `${lost.length === 1 ? 'One match was' : `${lost.length} matches were`} lost outright:`),
      h('ul', lost.map((x) => h('li', h('strong', matchName(x.match_key)), x.why ? `: ${x.why}` : '')))) : null);
}

export function eventCards(acc, browsable = new Set()) {
  const evs = acc && Array.isArray(acc.events) ? acc.events.filter((e) => e && isNum(e.tracked)) : [];
  if (!evs.length) return null;
  return h('div.acc-events', evs.map((e) => eventCard(e, browsable, acc.pipeline && acc.pipeline.since)));
}

// Runtime sentence for the intro, from the top-level runtime block only.
export function runtimeSentence(acc) {
  const rt = acc && acc.runtime && typeof acc.runtime === 'object' ? acc.runtime : null;
  if (!rt) return null;
  const r = Array.isArray(rt.per_match_min) && isNum(rt.per_match_min[0]) && isNum(rt.per_match_min[1]) ? rt.per_match_min : null;
  const gpu = rt.gpu ? ` on one ${rt.gpu}` : '';
  let s;
  if (r) s = `A full match currently takes ${Math.round(r[0])} to ${Math.round(r[1])} minutes${gpu}`;
  else if (isNum(rt.median_min)) s = `A full match currently takes about ${Math.round(rt.median_min)} minutes${gpu}`;
  else return null;
  if (r && isNum(rt.median_min)) s += ` (median ${dec1(rt.median_min)})`;
  const tail = [isNum(rt.n_runs) ? `over ${int(rt.n_runs)} ${plural(rt.n_runs, 'run')}` : null, rt.as_of && day(rt.as_of) ? `measured ${day(rt.as_of)}` : null].filter(Boolean);
  return h('p', `${s}${tail.length ? `, ${tail.join(', ')}` : ''}.`);
}

// ---------------------------------------------------------------- blind spots

const TIERS = [
  ['main', 'The main camera sees it', 'acc-tier-main'],
  ['corner_only', 'Only the corner cameras see it', 'acc-tier-corner'],
  ['none', 'No camera sees it', 'acc-tier-none'],
];

export function blindSpots(acc) {
  const list = acc && Array.isArray(acc.blind_spots) ? acc.blind_spots.filter((b) => b && b.tiers) : [];
  if (!list.length) return null;
  const names = new Map((acc.events || []).map((e) => [e.event_key, `${e.name || e.event_key}${e.year ? ` ${e.year}` : ''}`]));
  return h('div.acc-blind', list.map((b) => {
    const nm = names.get(b.event_key) || b.event_key;
    const tiers = TIERS.filter(([k]) => isNum(b.tiers[k]));
    if (!tiers.length) return null;
    const src = b.image ? dataUrl(b.image) : null;
    const prev = b.previous && b.previous.tiers ? b.previous : null;
    const prevDay = prev ? day(prev.as_of, !sameYear(prev.as_of, b.as_of)) : null;
    return h('figure.ex-fig.acc-blind-fig',
      h('h3.scene-title', `Where the cameras can see: ${nm}`),
      h('p', `Share of robot time a robot went unseen, by what can see that part of the field${isNum(b.n_matches) ? `, over ${int(b.n_matches)} matches` : ''}. This counts the time the tracker lost a robot entirely, mostly behind other robots.`),
      h('div.acc-tiers', tiers.map(([k, name, cls]) => h('div.acc-tier',
        h('span.acc-tier-name', h(`span.acc-swatch.${cls}`), name),
        h('span.acc-tier-track', h(`span.acc-tier-fill.${cls}`, { style: { width: pos(b.tiers[k]) } })),
        h('span.acc-tier-val', `${pc(b.tiers[k])} unseen`,
          prev && prevDay && isNum(prev.tiers[k]) ? h('span.acc-tier-prev', `${prevDay}: ${pc(prev.tiers[k])}`) : null)))),
      para(S('Over the whole field, robots went unseen ', pc(b.unseen_overall), ' of the time',
        prev && prevDay && isNum(prev.unseen_overall) ? `, against ${pc(prev.unseen_overall)} on the ${prevDay} runs` : '', '.')),
      missedWhere(acc),
      src ? h('img', { src, alt: `Top-down map of the field at ${nm}, shaded by which cameras can see each part of it, measured from every tracked robot position.`, loading: 'lazy', decoding: 'async' }) : null,
      h('figcaption', `Measured from every robot position at ${nm}${b.as_of ? `, as of ${day(b.as_of)}` : ''}.${src ? ' On the map, each colour is one of the tiers above; the lines are each camera’s view of the floor.' : ''}`));
  }));
}

// Where the hand-tracked misses are, against how much of the time robots spend there.
function missedWhere(acc) {
  const mw = acc && acc.missed_where;
  if (!mw) return null;
  const c = mw.corners, w = mw.near_alliance_walls;
  return para(
    c ? S('On the hand-tracked matches, the four corners of the field hold ', pc(c.share_of_time), ' of robot time but ', pc(c.share_of_misses), ' of the misses.') : null,
    w ? S('The strips within ', isNum(w.within_m) ? `${w.within_m} m` : null, ' of the alliance walls hold ', pc(w.share_of_time), ' of the time and ', pc(w.share_of_misses), ' of the misses.') : null);
}

// One sentence on the output push, from push_effect.
export function pushEffect(acc) {
  const pe = acc && acc.push_effect;
  if (!pe || !pe.with || !pe.without) return null;
  return S('On the hand-tracked matches it takes the median position error from ', metres(pe.without.pos_err_med_m), ' to ', metres(pe.with.pos_err_med_m),
    ', and the 90th percentile from ', metres(pe.without.pos_err_p90_m), ' to ', metres(pe.with.pos_err_p90_m), '.');
}

// ---------------------------------------------------------------- testing facts and limits

// "So far: 4 matches, 23 robots, from 4 events across 2 seasons."
export function groundTruthSize(acc) {
  const g = gt(acc);
  if (!g || !isNum(g.n_matches)) return null;
  const bits = [`${g.n_matches} ${plural(g.n_matches, 'match', 'matches')}`];
  if (isNum(g.n_robots)) bits.push(`${g.n_robots} robots`);
  let s = bits.join(', ');
  if (isNum(g.n_events)) s += `, from ${g.n_events} ${plural(g.n_events, 'event')}`;
  if (isNum(g.n_seasons)) s += ` across ${g.n_seasons} ${plural(g.n_seasons, 'season')}`;
  return s;
}
export const gtParams = (acc) => gt(acc) || {};

// Hardest and easiest hand-tracked match by right-team share, or null.
export function spreadOfMatches(acc) {
  const rows = ((gt(acc) || {}).matches || []).filter((r) => isNum(r.right_team));
  if (rows.length < 2) return null;
  const sorted = [...rows].sort((a, b) => a.right_team - b.right_team);
  return { worst: sorted[0], best: sorted[sorted.length - 1] };
}

// Spread between runs of the same match, in points of right-team share: [min, max] over matches.
export function runNoise(acc) {
  const w = ((gt(acc) || {}).matches || []).map((r) => r.spread && r.spread.right_team)
    .filter((s) => Array.isArray(s) && isNum(s[0]) && isNum(s[1])).map((s) => Math.round((s[1] - s[0]) * 100));
  if (!w.length) return null;
  return { lo: Math.min(...w), hi: Math.max(...w) };
}

export function lostMatches(acc) {
  return (acc && Array.isArray(acc.events) ? acc.events : []).flatMap((e) =>
    (Array.isArray(e.lost) ? e.lost : []).map((x) => ({ ...x, event: e.name || e.event_key })));
}

// ---------------------------------------------------------------- about these numbers

export function aboutNumbers(acc) {
  if (!acc) return null;
  const p = acc.pipeline || {};
  const items = [];
  if (p.as_of || p.commit) {
    items.push(h('li', 'Measured ', p.as_of ? day(p.as_of) : '', p.commit ? [' on commit ', h('code', String(p.commit))] : '', '.'));
  }
  // A timestamp is shown in the reader's own time zone; a bare date as written.
  let gen = null;
  const t = /T/.test(String(acc.generated_at || '')) ? new Date(acc.generated_at) : null;
  if (t && !Number.isNaN(t.getTime())) gen = `${MONTHS[t.getMonth()]} ${t.getDate()} ${t.getFullYear()}`;
  else gen = day(acc.generated_at);
  if (gen) items.push(h('li', `These figures were last regenerated on ${gen}.`));
  (Array.isArray(acc.notes) ? acc.notes : []).filter((n) => typeof n === 'string' && n.trim()).forEach((n) => items.push(h('li', n)));
  if (!items.length) return null;
  return h('aside.acc-about', { 'aria-labelledby': 'acc-about-h' },
    h('h3#acc-about-h', 'About these numbers'),
    h('ul', items));
}
