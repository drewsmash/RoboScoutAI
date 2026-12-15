import { h, pct, isNum, youtubePoster, matchHref, eventHref, matchDownloadHref, downloadRow } from '../ui.js';
import { getEvent, getMatch } from '../data.js';
import { loadField } from '../field.js';
import { createMatchPlayer, lineupPanel } from '../player.js';

export async function render({ ev, mk }) {
  const [event, match] = await Promise.all([getEvent(ev), getMatch(ev, mk)]);
  const field = await loadField(event.field);
  const player = createMatchPlayer({ ev, match, field, year: event.year, compact: false });

  const order = Array.isArray(event.matches) ? event.matches : [];
  const i = order.findIndex((m) => m.match_key === mk);
  const prev = i > 0 ? order[i - 1] : null;
  const next = i >= 0 && i < order.length - 1 ? order[i + 1] : null;
  const evName = `${event.name || event.event_key}${event.year ? ` ${event.year}` : ''}`;
  const label = match.label || (i >= 0 && order[i].label) || mk;
  const hasVideo = !!(match.video && match.video.url);
  const src = match.source || {};

  const pager = h('nav.pager', { 'aria-label': 'Other matches' },
    prev ? h('a.pager-link', { href: matchHref(ev, prev.match_key), rel: 'prev' }, h('span.pager-dir', 'Previous'), h('span', prev.label || prev.match_key)) : h('span'),
    next ? h('a.pager-link.pager-next', { href: matchHref(ev, next.match_key), rel: 'next' }, h('span.pager-dir', 'Next'), h('span', next.label || next.match_key)) : h('span'));

  const notes = [];
  if (isNum(match.labelled_frac)) notes.push(`A team number is on ${pct(match.labelled_frac)} of the time robots were tracked in this match.`);
  if (!hasVideo) notes.push('We have not published a replay video for this match, so the map plays from the tracking data alone.');
  if (match.shots === null) notes.push('There is no shooting data for this season.');

  const broadcast = src.youtube_key ? h('section.section.broadcast', { 'aria-labelledby': 'bc-title' },
    h('h2#bc-title', 'Source broadcast'),
    h('p.section-note', 'The event stream this match was analysed from, as uploaded by the broadcaster.'),
    youtubePoster(src.youtube_key, { title: `${label} broadcast`, start: src.youtube_start_s || 0 })) : null;

  const node = h('div.wrap.wrap-wide.page-pad.match-page',
    h('header.page-head',
      h('p.crumbs', h('a', { href: '/events' }, 'Events'), ' / ', h('a', { href: eventHref(ev) }, evName)),
      h('h1.page-title', label),
      h('p.page-meta.lineup-line',
        h('span.cap-red', `Red: ${(match.alliances?.red || []).join(', ') || 'unknown'}`), ' ',
        h('span.cap-blue', `Blue: ${(match.alliances?.blue || []).join(', ') || 'unknown'}`))),
    h('section.match-player', { 'aria-label': 'Replay and field map' }, player.el),
    h('div.match-below',
      h('section.section-tight', { 'aria-labelledby': 'lineup-title' },
        h('h2#lineup-title', 'Lineup'),
        h('p.section-note', 'Turn on a team’s path to draw its whole match on the map and dim the others.'),
        lineupPanel(ev, match, player)),
      h('aside.match-notes', { 'aria-label': 'About this data' },
        h('h2', 'Reading the map'),
        h('ul.notes',
          h('li', 'Blue alliance wall on the left, red on the right, seen from above.'),
          h('li', 'A short fading trail shows the last few seconds. A robot disappears where we lost track of it, rather than being guessed.'),
          ...notes.map((n) => h('li', n))),
        downloadRow(matchDownloadHref(ev, mk), 'Download match data (JSON)'))),
    broadcast,
    pager);

  return {
    title: `${label}, ${evName}`,
    node,
    destroy() { player.destroy(); },
  };
}
