import { h, num, isNum, fmtDateRange, eventHref } from '../ui.js';
import { getIndex } from '../data.js';

export function eventCard(e) {
  const when = fmtDateRange(e.start_date, e.end_date);
  const where = [when, e.city].filter(Boolean).join(', ');
  const facts = [
    isNum(e.n_matches) ? `${num(e.n_matches)} matches` : null,
    isNum(e.n_teams) ? `${num(e.n_teams)} teams` : null,
    isNum(e.n_videos) && e.n_videos > 0 ? `${num(e.n_videos)} with replay video` : null,
  ].filter(Boolean);
  return h('a.event-card', { href: eventHref(e.event_key) },
    h('span.event-year.tnum', e.year ? String(e.year) : ''),
    h('span.event-name', e.name || e.event_key),
    where ? h('span.event-where', where) : null,
    facts.length ? h('span.event-facts', facts.join(', ')) : null);
}

export async function render() {
  const index = await getIndex();
  const events = Array.isArray(index.events) ? index.events : [];
  return {
    title: 'Events',
    node: h('div.wrap.page-pad',
      h('h1.page-title', 'Events'),
      h('p.lede', 'Every event we have run through the pipeline and published. Each one has every match we could process, a page per team, and replay videos for a few matches.'),
      events.length
        ? h('ul.event-grid', events.map((e) => h('li', eventCard(e))))
        : h('p.empty', 'No events are published yet. Check back once the next event has been processed.')),
  };
}
