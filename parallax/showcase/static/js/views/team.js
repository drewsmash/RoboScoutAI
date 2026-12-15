import { h, num, pct, isNum, fmtUnit, fmtClock, fmtDateRange, stationTag, matchHref, teamHref, eventHref, prefersReducedMotion, archHeight, archTag, ALLIANCE_NAME } from '../ui.js';
import { getEvent, getTeam, getTeamIndex, mediaUrl } from '../data.js';
import { availableMetrics, trendSeries, trendChart, shortEventName } from '../trend.js';
import { loadField, FieldView, drawCells, drawHub, allianceExtent, season, COLORS, DEFAULT_FIELD_M } from '../field.js';

const STATS = [
  ['points_per_match', 'HUB points per match', 'pts'],
  ['shots_per_match', 'Shots per match', 'balls', null],
  ['peak_fire_rate_bps', 'Peak fire rate', 'balls/s'],
  ['intake_balls_per_match', 'Fuel collected per match', 'balls'],
  ['avg_speed_mps', 'Average speed', 'm/s'],
  ['max_sustained_mps', 'Top sustained speed', 'm/s'],
  ['moving_frac', 'Time moving', '%'],
  ['cycles_per_min', 'Cycles per minute', null],
  ['opp_side_frac', 'Time on the opponent’s side', '%'],
  ['coverage', 'Share of match time tracked', '%'],
];

// Routine colours: kept clear of alliance red and blue.
const CLUSTER_COLORS = ['#f5b83d', '#5fd4e0', '#c79bff', '#9be36d', '#ff9bd2', '#ffd9a0', '#7fe0b8', '#d0d4e0'];
const BUCKETS = [['auto', 'Auto'], ['transition', 'Transition'], ['active', 'Hub active'], ['inactive', 'Hub inactive'], ['endgame', 'Endgame']];

const ordinal = (n) => {
  const s = ['th', 'st', 'nd', 'rd'], v = n % 100;
  return `${n}${s[(v - 20) % 10] || s[v] || s[0]}`;
};
const letter = (i) => String.fromCharCode(65 + (i % 26));

export async function render({ ev, team }) {
  const [event, data, index] = await Promise.all([getEvent(ev), getTeam(ev, team), getTeamIndex(team).catch(() => null)]);
  const field = await loadField(event.field);
  const views = [];
  const cleanups = [];
  const s = data.summary || {};
  const ranks = data.ranks || {};
  const nRanked = data.n_ranked;
  const L = (event.field && event.field.field_m && event.field.field_m[0]) || DEFAULT_FIELD_M[0];
  const evName = `${event.name || event.event_key}${event.year ? ` ${event.year}` : ''}`;

  // ---- summary
  const statItems = STATS.filter(([k]) => isNum(s[k])).map(([k, label, unit]) => h('div.stat',
    h('dt', label),
    h('dd', h('span.stat-val.tnum', fmtUnit(s[k], unit)),
      isNum(ranks[k]) && isNum(nRanked) ? h('span.stat-rank', `${ordinal(ranks[k])} of ${nRanked}`) : null)));
  const profile = s.role_profile ? h('p.page-meta', `Role from its shooting and passing: ${s.role_profile}.`) : null;

  // ---- archetype: trench or bump bot, drum or turret (tracking only)
  const arch = s.archetype;
  let archRow = null;
  if (arch) {
    const crossed = isNum(arch.crossings) && arch.crossings > 0;
    const ht = archHeight(arch);
    archRow = h('dl.arch-row',
      h('div.arch-item', h('dt', 'Build'), h('dd', archTag('build', arch.height_class),
        h('span.arch-why', [
          crossed ? `${num(arch.trench_crossings)} of ${num(arch.crossings)} barrier crossings went under the trench` : 'too few barrier crossings to tell from its paths',
          ht ? `measured about ${ht} tall` : null,
        ].filter(Boolean).join('; ')))),
      h('div.arch-item', h('dt', 'Shooter'), h('dd', archTag('shooter', arch.shooter),
        h('span.arch-why', isNum(arch.side_by_side_rel)
          ? `its balls fly side by side ${num(arch.side_by_side_rel, 2)}× as often as the typical robot here${arch.shooter ? '' : ', which is not clear either way'}`
          : 'too few tracked balls to tell'))),
      h('p.arch-more', h('a', { href: '/how-it-works#archetypes' }, 'How these are worked out')));
  }

  const facts = Array.isArray(data.facts) ? data.facts.filter((f) => f && f.text) : [];
  const allEvents = index && Array.isArray(index.events) ? index.events : [];
  const others = allEvents.filter((e) => e.event_key !== ev);
  const alsoAt = others.length ? h('p.page-meta.also-at', 'Also tracked at ',
    others.map((e, i) => [i ? ', ' : '', h('a', { href: teamHref(e.event_key, team) }, `${shortEventName(e.name) || e.event_key}${e.year ? ` ${e.year}` : ''}`)]),
    '. ', h('a', { href: '#across-title' }, 'See what changed'), '.') : null;

  const header = h('header.page-head',
    h('p.crumbs', h('a', { href: '/events' }, 'Events'), ' / ', h('a', { href: eventHref(ev) }, evName)),
    h('h1.page-title', `Team ${data.team_number ?? team}`, h('span.title-year', ` at ${evName}`)),
    isNum(s.n_matches) ? h('p.page-meta', `${num(s.n_matches)} matches at this event.`) : null,
    alsoAt,
    facts.length ? null : profile,
    s.low_data ? h('p.notice', 'We tracked this team for too little of its matches to rank it. Treat these numbers as rough.') : null,
    facts.length ? null : archRow,
    statItems.length ? h('dl.stat-grid', statItems) : null,
    statItems.length && isNum(nRanked) ? h('p.section-note', `Ranks are out of the ${nRanked} teams with enough tracked time. Rates, not totals, because tracked time varies.`) : null);

  // ---- auto paths
  let autoSec = null;
  const auto = data.auto;
  if (auto && Array.isArray(auto.paths) && auto.paths.length) {
    const clusters = Array.isArray(auto.clusters) ? auto.clusters : [];
    const cIndex = new Map(clusters.map((c, i) => [c.id, i]));
    const paths = auto.paths.filter((p) => Array.isArray(p.points) && p.points.length >= 2);
    const maxX = Math.max(...paths.flatMap((p) => p.points.map((q) => q[1])));
    const maxT = Math.max(...paths.flatMap((p) => p.points.map((q) => q[0])));
    let tNow = null, raf = 0;
    const colourOf = (p) => (p.cluster != null && cIndex.has(p.cluster) ? CLUSTER_COLORS[cIndex.get(p.cluster) % CLUSTER_COLORS.length] : COLORS.muted);
    const fv = new FieldView({
      field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: allianceExtent(L, maxX), margin: 0.2,
      label: `Auto paths for team ${team}, alliance perspective: ${clusters.length} repeated routine${clusters.length === 1 ? '' : 's'} and ${paths.filter((p) => p.cluster == null).length} one-off paths.`,
      draw: (ctx, mp) => drawAutoPaths(ctx, mp, paths, colourOf, tNow),
    });
    views.push(fv);
    const replayBtn = h('button.btn', { type: 'button' }, 'Replay the autos');
    const tOut = h('span.replay-time.tnum', { 'aria-live': 'off' });
    const stop = () => { cancelAnimationFrame(raf); tNow = null; tOut.textContent = ''; replayBtn.textContent = 'Replay the autos'; fv.draw(); };
    replayBtn.addEventListener('click', () => {
      if (tNow != null) { stop(); return; }
      replayBtn.textContent = 'Stop';
      const speed = prefersReducedMotion() ? 4 : 1.5;
      let start = null;
      const step = (now) => {
        if (start == null) start = now;
        tNow = (now - start) / 1000 * speed;
        tOut.textContent = `${num(Math.min(tNow, maxT), 1)} s into auto`;
        fv.draw();
        if (tNow >= maxT + 0.5) { stop(); return; }
        raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    });
    cleanups.push(() => cancelAnimationFrame(raf));
    const legend = h('ul.legend.cluster-legend',
      clusters.map((c, i) => {
        const members = paths.filter((p) => p.cluster === c.id).map((p) => p.label || p.match_key);
        return h('li', h('span.key-line', { style: { background: CLUSTER_COLORS[i % CLUSTER_COLORS.length] }, 'aria-hidden': 'true' }),
          h('span', h('b', `Routine ${letter(i)}`), `: ${c.n ?? members.length} ${(c.n ?? members.length) === 1 ? 'match' : 'matches'}`, members.length ? h('span.legend-sub', ` (${members.join(', ')})`) : null));
      }),
      paths.some((p) => p.cluster == null) ? h('li', h('span.key-line.key-dashed', { 'aria-hidden': 'true' }),
        h('span', h('b', 'One-offs'), `: ${paths.filter((p) => p.cluster == null).map((p) => p.label || p.match_key).join(', ')}`)) : null);
    autoSec = h('section.section', { 'aria-labelledby': 'auto-title' },
      h('h2#auto-title', 'Auto paths'),
      h('p.section-note', 'Every auto we tracked, folded onto one side so red and blue matches line up (own alliance wall on the left). Paths that repeat are grouped into routines. A dot marks where each path starts.'),
      h('div.map-with-legend', h('div.map-main', fv.el, h('div.map-tools', replayBtn, tOut)), legend));
  }

  // ---- heatmap
  let heatSec = null;
  const heat = data.heat;
  if (heat && heat.buckets) {
    const g = heat.grid || { cell_m: 0.5 };
    const avail = BUCKETS.filter(([k]) => Array.isArray(heat.buckets[k]) && heat.buckets[k].length);
    if (avail.length) {
      let cur = avail.some(([k]) => k === 'active') ? 'active' : avail[0][0];
      const all = avail.flatMap(([k]) => heat.buckets[k]);
      const maxX = Math.max(...all.map((c) => (c[0] + 1) * (g.cell_m || 0.5)));
      const fv = new FieldView({
        field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: allianceExtent(L, maxX), margin: 0.15,
        label: '', draw: (ctx, mp) => drawCells(ctx, mp, g, heat.buckets[cur], { rgb: [245, 184, 61] }),
      });
      views.push(fv);
      const summary = h('p.zone-summary', { 'aria-live': 'polite' });
      const update = () => {
        const z = zoneShares(heat.buckets[cur], g, event.year, L);
        const name = avail.find(([k]) => k === cur)[1];
        const txt = z ? `${name}: ${pct(z.own)} of this time in its own alliance zone, ${pct(z.neutral)} in the neutral zone, ${pct(z.opp)} in the opponent’s alliance zone.` : `${name}.`;
        summary.textContent = txt;
        fv.setLabel(`Heatmap of where team ${team} spent time, ${txt}`);
        fv.draw();
      };
      const seg = h('div.seg', { role: 'group', 'aria-label': 'Part of the match' }, avail.map(([k, l]) => {
        const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(k === cur) }, l);
        b.addEventListener('click', () => { cur = k; seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); update(); });
        return b;
      }));
      update();
      heatSec = h('section.section', { 'aria-labelledby': 'heat-title' },
        h('h2#heat-title', 'Where it spends its time'),
        h('p.section-note', 'Seconds spent in each half-metre cell across all its matches, own alliance wall on the left. Brighter is more time. Dashed lines mark the alliance zones.'),
        seg, h('div.map-solo', fv.el), summary);
    }
  }

  // ---- shooting
  let shootSec = null;
  const sh = data.shooting;
  if (sh && (sh.shoot_cells?.length || sh.pass_cells?.length || sh.shoot_dist_hist?.length)) {
    const g = sh.grid || { cell_m: 0.5 };
    const all = [...(sh.shoot_cells || []), ...(sh.pass_cells || [])];
    const xr = allianceExtent(L, Math.max(...all.map((c) => (c[0] + 1) * (g.cell_m || 0.5))));
    const hub = sh.hub_pos || season(event.year)?.hub;
    const mk = (cells, rgb, label) => {
      const fv = new FieldView({ field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: xr, margin: 0.15, label,
        draw: (ctx, mp) => { drawCells(ctx, mp, g, cells, { rgb }); drawHub(ctx, mp, hub); } });
      views.push(fv);
      return fv.el;
    };
    shootSec = h('section.section', { 'aria-labelledby': 'shoot-title' },
      h('h2#shoot-title', 'Shooting and passing'),
      h('p.section-note', 'Where its volleys started, own alliance wall on the left. The cross is its HUB, with rings at 2 m and 4 m.'),
      h('div.map-pair',
        sh.shoot_cells?.length ? h('figure.map-fig', mk(sh.shoot_cells, [245, 184, 61], `Where team ${team} shot from.`), h('figcaption', h('span.key-swatch.key-shot', { 'aria-hidden': 'true' }), 'Shooting')) : null,
        sh.pass_cells?.length ? h('figure.map-fig', mk(sh.pass_cells, [95, 212, 224], `Where team ${team} passed from.`), h('figcaption', h('span.key-swatch.key-pass', { 'aria-hidden': 'true' }), 'Passing')) : null),
      histogram(sh.dist_bins_m, sh.shoot_dist_hist));
  }

  // ---- matches
  const ms = Array.isArray(data.matches) ? data.matches : [];
  const has = (k) => ms.some((m) => isNum(m[k]));
  const matchSec = h('section.section', { 'aria-labelledby': 'tm-title' },
    h('h2#tm-title', 'Matches'),
    ms.length ? h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-label': 'Match table, scrolls sideways' },
      h('table.data-table',
        h('thead', h('tr', h('th', { scope: 'col' }, 'Match'), h('th', { scope: 'col' }, 'Station'),
          has('tracked_s') ? h('th', { scope: 'col' }, 'Tracked') : null,
          has('avg_speed_mps') ? h('th', { scope: 'col' }, 'Avg speed') : null,
          has('cycles') ? h('th', { scope: 'col' }, 'Cycles') : null,
          has('opp_side_s') ? h('th', { scope: 'col' }, 'Opp. side') : null,
          has('points') ? h('th', { scope: 'col' }, 'HUB pts') : null,
          has('shots') ? h('th', { scope: 'col' }, 'Shots') : null,
          h('th', { scope: 'col' }, h('span.sr-only', 'Replay video')))),
        h('tbody', ms.map((m) => h('tr',
          h('th', { scope: 'row' }, h('a', { href: matchHref(ev, m.match_key) }, m.label || m.match_key)),
          h('td', m.alliance ? stationTag(m.alliance, m.station) : '–'),
          has('tracked_s') ? h('td.tnum', isNum(m.tracked_s) ? fmtClock(m.tracked_s) : '–') : null,
          has('avg_speed_mps') ? h('td.tnum', fmtUnit(m.avg_speed_mps, 'm/s')) : null,
          has('cycles') ? h('td.tnum', num(m.cycles)) : null,
          has('opp_side_s') ? h('td.tnum', isNum(m.opp_side_s) ? `${num(m.opp_side_s)} s` : '–') : null,
          has('points') ? h('td.tnum', num(m.points)) : null,
          has('shots') ? h('td.tnum', num(m.shots)) : null,
          h('td', m.has_video ? h('span.flag-video', 'Replay') : '')))))) : h('p.empty', 'No matches for this team.'));

  const node = h('div.wrap.page-pad.team-page', header,
    factsSection(facts, arch), photoSection(data.photos, ev, team, cleanups), highlightSection(data.highlights, ev, team),
    acrossSection(allEvents, index, ev, team, cleanups),
    autoSec, heatSec, shootSec, matchSec);
  return {
    title: `Team ${team}, ${evName}`,
    node,
    destroy() { cleanups.forEach((f) => f()); views.forEach((v) => v.destroy()); },
  };
}

// ---- what we know: one sentence per thing the tracking says (written by the publisher)
function factsSection(facts, arch) {
  if (!facts.length) return null;
  const tagFor = (f) => (f.key === 'build' && arch ? archTag('build', arch.height_class)
    : f.key === 'shooter' && arch ? archTag('shooter', arch.shooter) : null);
  return h('section.section', { 'aria-labelledby': 'know-title' },
    h('h2#know-title', 'What we know about this robot'),
    h('p.section-note', 'Worked out from the match video alone: where the robot drove, what it shot and how its fuel flew. No scouting notes and nothing the team told anyone. ',
      h('a', { href: '/how-it-works#archetypes' }, 'How the build and shooter are worked out'), '.'),
    h('dl.fact-list', facts.map((f) => h('div.fact',
      h('dt', f.label, tagFor(f) ? [' ', tagFor(f)] : null),
      h('dd', f.text)))));
}

// ---- robot photos: crops of the broadcast around the tracker's box
function photoSection(photos, ev, team, cleanups) {
  const list = Array.isArray(photos) ? photos.filter((p) => p && p.url) : [];
  if (!list.length) return null;
  const big = h('img', { alt: '' });
  const cap = h('p.lightbox-cap');
  const close = h('button.btn.btn-quiet', { type: 'button' }, 'Close');
  const dlg = h('dialog.lightbox', { 'aria-label': `Photo of team ${team}'s robot` }, big, h('div.lightbox-row', cap, close));
  close.addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
  cleanups.push(() => { if (dlg.open) dlg.close(); });
  const bumper = (p) => (p.alliance ? `${(ALLIANCE_NAME[p.alliance] || p.alliance).toLowerCase()} bumpers` : null);
  // which camera of the broadcast the crop is from (files written before `camera` existed are the main one)
  const camera = (p) => (p.camera && p.camera !== 'main' ? 'corner camera' : 'main camera');
  const sub = (p) => [camera(p), bumper(p)].filter(Boolean).join(', ');
  const alt = (p) => `Team ${team}'s robot in ${p.label}, from the ${sub(p)}.`;
  const open = (p) => {
    big.src = mediaUrl(p.url);
    big.alt = alt(p);
    cap.replaceChildren(h('a', { href: matchHref(ev, p.match_key) }, p.label), `, ${sub(p)}`);
    if (typeof dlg.showModal === 'function') dlg.showModal(); else dlg.setAttribute('open', '');
  };
  return h('section.section', { 'aria-labelledby': 'photos-title' },
    h('h2#photos-title', 'The robot'),
    h('p.section-note', 'One photo per view of the robot: the high main camera with it on different sides of the field, and the low corner cameras. Each is cut from the broadcast at a moment when the tracker had read this team’s number off its bumper and no other robot was close. They are picked by the software, so now and then one may show a neighbour.'),
    h('ul.photo-grid', list.map((p) => h('li', h('figure.photo',
      h('button.photo-btn', { type: 'button', 'aria-label': `Enlarge the photo from ${p.label}`, onclick: () => open(p) },
        h('img', { src: mediaUrl(p.url), alt: alt(p), loading: 'lazy', width: p.width || 480, height: p.height || 480 })),
      h('figcaption', h('a', { href: matchHref(ev, p.match_key) }, p.label), h('span.photo-sub', sub(p))))))),
    dlg);
}

// ---- highlights: short clips with the robot bracketed
function highlightSection(highlights, ev, team) {
  const list = Array.isArray(highlights) ? highlights.filter((c) => c && c.url) : [];
  if (!list.length) return null;
  const videos = [];
  const cards = list.map((c) => {
    const v = h('video', { src: mediaUrl(c.url), poster: c.poster ? mediaUrl(c.poster) : null, controls: true, muted: true, loop: true, playsinline: true, preload: 'none',
      width: c.width || 960, height: c.height || 540, 'aria-label': `${c.title}: ${c.caption}` });
    v.muted = true;
    v.addEventListener('play', () => videos.forEach((o) => { if (o !== v) o.pause(); }));
    videos.push(v);
    return h('li', h('figure.clip',
      v,
      h('figcaption', h('h3.clip-title', c.title), h('p.clip-cap', c.caption, ' ', h('a', { href: matchHref(ev, c.match_key) }, 'Open the match')))));
  });
  return h('section.section', { 'aria-labelledby': 'clips-title' },
    h('h2#clips-title', 'Highlights'),
    h('p.section-note', `The moments that stand out most in the tracking, cut from the broadcast. The white brackets are the tracker’s box for team ${team}; gold trails are balls it counted as shots, pale blue ones as passes. No sound.`),
    h('ul.clip-grid', cards));
}

// ---- across events: the same numbers at every event we tracked this team at
const ACROSS = [
  ['points_per_match', 'HUB points per match', 'pts'],
  ['shots_per_match', 'Shots per match', 'balls'],
  ['peak_fire_rate_bps', 'Peak fire rate', 'balls/s'],
  ['intake_balls_per_match', 'Fuel collected per match', 'balls'],
  ['avg_speed_mps', 'Average speed', 'm/s'],
  ['max_sustained_mps', 'Top sustained speed', 'm/s'],
  ['cycles_per_min', 'Cycles per minute', null],
  ['opp_side_frac', 'Time on the opponent’s side', '%'],
  ['coverage', 'Share of match time tracked', '%'],
];

/** "▲ +12", "▼ −0.3", "no change" from first to last value, in the stat's own unit. */
function changeText(a, b, unit) {
  if (!isNum(a) || !isNum(b)) return '–';
  const d = unit === '%' ? (b - a) * 100 : b - a;
  const digits = unit === '%' || unit === 'pts' || unit === 'balls' ? 0 : unit === 'm/s' ? 2 : Math.abs(d) < 10 ? 1 : 0;
  const shown = num(Math.abs(d), digits);
  if (Number(shown.replace(/,/g, '')) === 0) return 'no change';
  return `${d > 0 ? '▲ +' : '▼ −'}${shown}${unit === '%' ? ' pts' : ''}`;
}

function acrossSection(events, index, ev, team, cleanups) {
  if (!Array.isArray(events) || events.length < 2) return null;
  const sum = (e) => e.summary || {};
  const first = events[0], last = events[events.length - 1];
  const rows = ACROSS.filter(([k]) => events.filter((e) => isNum(sum(e)[k])).length >= 2);
  const head = h('tr', h('th.th-left', { scope: 'col' }, 'Stat'),
    events.map((e) => h('th', { scope: 'col' },
      e.event_key === ev ? h('span', shortEventName(e.name) || e.event_key) : h('a', { href: teamHref(e.event_key, team) }, shortEventName(e.name) || e.event_key),
      h('span.th-sub', [fmtDateRange(e.start_date, e.end_date), e.event_key === ev ? 'this page' : null].filter(Boolean).join(' · ')))),
    h('th', { scope: 'col' }, 'Change', h('span.th-sub', events.length > 2 ? 'first to last' : 'between them')));
  const cell = (e, k, unit) => {
    const v = sum(e)[k], rk = (e.ranks || {})[k];
    return h('td.tnum', fmtUnit(v, unit), isNum(rk) && isNum(e.n_ranked) ? h('span.cell-rank', `${rk} of ${e.n_ranked}`) : null);
  };
  const archCell = (e, kind) => {
    const a = sum(e).archetype;
    if (!a) return h('td', '–');
    const ht = kind === 'build' ? archHeight(a) : null;
    return h('td', archTag(kind, kind === 'build' ? a.height_class : a.shooter), ht ? h('span.cell-rank', ht) : null);
  };
  const hasArch = events.some((e) => sum(e).archetype);
  const table = h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-label': 'Stats by event, scrolls sideways' },
    h('table.data-table.across-table',
      h('thead', head),
      h('tbody',
        h('tr', h('th', { scope: 'row' }, 'Matches'), events.map((e) => h('td.tnum', num(sum(e).n_matches))), h('td', '')),
        hasArch ? h('tr', h('th', { scope: 'row' }, 'Build'), events.map((e) => archCell(e, 'build')), h('td', '')) : null,
        hasArch ? h('tr', h('th', { scope: 'row' }, 'Shooter'), events.map((e) => archCell(e, 'shooter')), h('td', '')) : null,
        rows.map(([k, label, unit]) => h('tr', h('th', { scope: 'row' }, label), events.map((e) => cell(e, k, unit)),
          h('td.tnum.cell-change', changeText(sum(first)[k], sum(last)[k], unit)))))));

  // per-match chart, one metric at a time
  const metrics = availableMetrics(events);
  let chartBlock = null;
  if (metrics.length) {
    let cur = metrics[0][0];
    const holder = h('div.trend-holder');
    let width = 0;
    const draw = () => {
      const [k, title, dec] = metrics.find(([key]) => key === cur);
      holder.replaceChildren(trendChart(trendSeries(events, k), title, dec, width || undefined));
    };
    // drawn at the holder's real width (known only once it is in the page), so labels keep their size
    const ro = new ResizeObserver(() => {
      const w = Math.round(holder.clientWidth);
      if (w && Math.abs(w - width) > 8) { width = w; draw(); }
    });
    ro.observe(holder);
    cleanups.push(() => ro.disconnect());
    const seg = h('div.seg', { role: 'group', 'aria-label': 'What to plot' }, metrics.map(([k, title]) => {
      const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(k === cur) }, title);
      b.addEventListener('click', () => { cur = k; seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); draw(); });
      return b;
    }));
    draw();
    chartBlock = h('figure.trend-fig',
      h('figcaption', h('h3.sub-head', 'Match by match'),
        h('span.section-note', 'One dot per match, in the order they were played, grouped by event. The line is that event’s average. Every match is listed on each event’s team page.')),
      seg, holder);
  }
  const notes = index && Array.isArray(index.notes) ? index.notes : [];
  return h('section.section', { 'aria-labelledby': 'across-title' },
    h('h2#across-title', 'Across events'),
    h('p.section-note', `Team ${team} at the ${events.length} events we have tracked it at, oldest first. Ranks are within each event. A difference between events mixes real change with how much of each broadcast we could track, so read the tracked share with it.`),
    notes.length ? h('ul.across-notes', notes.map((n) => h('li', n))) : null,
    table, chartBlock);
}

function drawAutoPaths(ctx, mp, paths, colourOf, tNow) {
  ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  const order = [...paths].sort((a, b) => (a.cluster == null ? 0 : 1) - (b.cluster == null ? 0 : 1));
  for (const p of order) {
    const col = colourOf(p);
    const pts = tNow == null ? p.points : p.points.filter((q) => q[0] <= tNow);
    if (!pts.length) continue;
    const cp = pts.map((q) => mp.to(q[1], q[2]));
    if (tNow != null && pts.length < p.points.length) {     // interpolate the head
      const a = p.points[pts.length - 1], b = p.points[pts.length];
      const u = (tNow - a[0]) / Math.max(1e-6, b[0] - a[0]);
      cp.push(mp.to(a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u));
    }
    const stroke = (w, style, alpha) => {
      ctx.globalAlpha = alpha; ctx.lineWidth = w; ctx.strokeStyle = style;
      ctx.beginPath(); ctx.moveTo(...cp[0]); for (let i = 1; i < cp.length; i++) ctx.lineTo(...cp[i]); ctx.stroke();
    };
    ctx.setLineDash(p.cluster == null ? [4, 5] : []);
    stroke(4.5, 'rgba(14,18,35,0.8)', 0.7);
    stroke(2.2, col, p.cluster == null ? 0.7 : 0.9);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    const [sx, sy] = cp[0];
    ctx.beginPath(); ctx.arc(sx, sy, 3.5, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    ctx.lineWidth = 1.2; ctx.strokeStyle = 'rgba(14,18,35,0.9)'; ctx.stroke();
    if (tNow != null) {
      const [hx, hy] = cp[cp.length - 1];
      ctx.beginPath(); ctx.arc(hx, hy, 5, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff'; ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/** Shares of heat-cell seconds in own / neutral / opponent alliance zone (alliance perspective). */
function zoneShares(cells, g, year, L) {
  const s = season(year);
  if (!s || !cells || !cells.length) return null;
  const cell = g.cell_m || 0.5;
  let own = 0, neu = 0, opp = 0;
  for (const [ix, , v] of cells) {
    const xc = (ix + 0.5) * cell;
    if (xc < s.ownMaxX) own += v; else if (xc > s.oppMinX) opp += v; else neu += v;
  }
  const t = own + neu + opp;
  return t > 0 ? { own: own / t, neutral: neu / t, opp: opp / t } : null;
}

function histogram(bins, counts) {
  if (!Array.isArray(bins) || !Array.isArray(counts) || !counts.length) return null;
  const total = counts.reduce((a, b) => a + (b || 0), 0);
  if (!total) return null;
  const max = Math.max(...counts);
  const label = (i) => (isNum(bins[i]) && isNum(bins[i + 1]) ? `${bins[i]}–${bins[i + 1]} m` : isNum(bins[i]) ? `${bins[i]} m+` : String(bins[i] ?? ''));
  return h('figure.histo',
    h('figcaption', h('h3.sub-head', 'How far from the HUB it shoots'),
      h('span.section-note', `Shots counted at each distance, ${num(total)} in all.`)),
    h('table.histo-table',
      h('thead.sr-only', h('tr', h('th', { scope: 'col' }, 'Distance'), h('th', { scope: 'col' }, 'Shots'))),
      h('tbody', counts.map((c, i) => h('tr',
        h('th', { scope: 'row' }, label(i)),
        h('td', h('span.histo-bar', { style: { width: `${c ? Math.max(1.5, c / max * 100) : 0}%` }, 'aria-hidden': 'true' }), h('span.histo-n.tnum', num(c))))))));
}
