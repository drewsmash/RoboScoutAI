import { h, num, isNum, youtubePoster, matchHref, loading, errorState } from '../ui.js';
import { getIndex, getEvent, getMatch } from '../data.js';
import { loadField } from '../field.js';
import { createMatchPlayer } from '../player.js';
import { eventCard } from './events.js';

const STAGES = [
  ['calibration', 'Set up', 'Solve where each broadcast camera is and how its lens bends the image, from the AprilTags and the field layout. Read the scoreboard clock.'],
  ['detection', 'See', 'Our detectors find red and blue bumpers, robots, fuel and people in every camera view.'],
  ['tracking', 'Follow', 'All three views are projected onto the field in metres and merged into one tracker.'],
  ['identity', 'Name', 'Read bumper numbers to put a team on each track, then relabel the whole match with hindsight.'],
  ['output', 'Use', 'Paths become auto routines, heatmaps, speed, cycles, defense, and shooting and passing maps.'],
];

const isKey = (v) => typeof v === 'string' && v !== '';

// The site-level pin, when its event is still published; else null.
function pinnedMatch(index, events) {
  const pin = index.home_match;
  if (!pin || typeof pin !== 'object' || !isKey(pin.event_key) || !isKey(pin.match_key)) return null;
  return events.some((e) => e.event_key === pin.event_key) ? { ev: pin.event_key, match: pin.match_key } : null;
}

// The first event with a featured match (newest event first).
function autoMatch(events) {
  const e = events.find((x) => x.featured_match);
  return e ? { ev: e.event_key, match: e.featured_match } : null;
}

export async function render() {
  const index = await getIndex();
  const totals = index.totals || {};
  const events = Array.isArray(index.events) ? index.events : [];
  let player = null;

  const auto = autoMatch(events);
  const pick = pinnedMatch(index, events) || auto;
  const featureSlot = h('div.feature-slot');

  const hero = h('section.hero', { 'aria-labelledby': 'hero-title' },
    h('div.wrap',
      h('h1.hero-title#hero-title', 'We track all six robots in an FRC match from the broadcast video.'),
      h('p.hero-sub',
        'Parallax works out where each camera is, follows every robot across the main and corner camera views, ' +
        'reads bumper numbers to say which team is which, and turns the paths into scouting data. ' +
        'No scouters, no equipment at the event: just the stream.')),
    pick ? h('div.wrap', featureSlot) : null);

  const facts = [];
  if (isNum(totals.matches)) facts.push([num(totals.matches), totals.matches === 1 ? 'match' : 'matches']);
  if (isNum(totals.events)) facts.push([num(totals.events), totals.events === 1 ? 'event' : 'events']);
  if (isNum(totals.teams)) facts.push([num(totals.teams), 'teams']);
  if (isNum(totals.robot_hours_tracked)) facts.push([num(totals.robot_hours_tracked, 1), 'robot-hours tracked']);
  if (isNum(totals.shots_counted)) facts.push([num(totals.shots_counted), 'shots counted']);

  const totalsSec = facts.length ? h('section.totals', { 'aria-label': 'Published so far' },
    h('div.wrap', h('p.totals-line', 'Published so far: ',
      facts.map(([v, l], i) => [h('strong.tnum', v), ` ${l}`, i < facts.length - 2 ? ', ' : i === facts.length - 2 ? ' and ' : '.'])))) : null;

  const stages = h('section.section.stages', { 'aria-labelledby': 'stages-title' },
    h('div.wrap',
      h('div.section-head',
        h('h2#stages-title', 'How it works'),
        h('a.more', { href: '/how-it-works' }, 'Read the full explainer')),
      h('ol.stage-list', STAGES.map(([id, name, text]) =>
        h('li.stage', h('a.stage-link', { href: `/how-it-works#${id}` }, h('span.stage-name', name), h('span.stage-text', text)))))));

  const eventsSec = h('section.section', { 'aria-labelledby': 'events-title' },
    h('div.wrap',
      h('div.section-head', h('h2#events-title', 'Published events'), events.length > 3 ? h('a.more', { href: '/events' }, 'All events') : null),
      events.length
        ? h('ul.event-grid', events.slice(0, 6).map((e) => h('li', eventCard(e))))
        : h('p.empty', 'No events are published yet.')));

  const reel = index.reel_youtube_key ? h('section.reel#reel', { 'aria-labelledby': 'reel-title' },
    h('div.wrap.reel-grid',
      h('div.reel-text',
        h('h2#reel-title', 'The three-minute version'),
        h('p', 'Our sizzle reel. The first 47 seconds show every layer on the live picture; the rest explains how each one works, on Final 1 of the 2026 Curie Division.')),
      youtubePoster(index.reel_youtube_key, { title: 'Parallax: FRC Vision Scouting (sizzle reel)' }))) : null;

  const node = h('div.home', hero, reel, totalsSec, stages, eventsSec);

  const loadPick = (p) => Promise.all([getEvent(p.ev), getMatch(p.ev, p.match)]);

  async function mountFeature() {
    if (!pick) return;
    featureSlot.replaceChildren(loading('Loading the featured match'));
    try {
      let loaded;
      try {
        loaded = await loadPick(pick);
      } catch (err) {
        // a stale pin must not blank the home page
        if (!auto || (auto.ev === pick.ev && auto.match === pick.match)) throw err;
        loaded = await loadPick(auto);
      }
      const [ev, match] = loaded;
      const field = await loadField(ev.field);
      if (!featureSlot.isConnected) return;
      player = createMatchPlayer({ ev: ev.event_key, match, field, year: ev.year, compact: true });
      const lineup = (al) => ((match.alliances && match.alliances[al]) || []).join(', ');
      featureSlot.replaceChildren(
        player.el,
        h('p.feature-caption',
          h('span', `${match.label || match.match_key}, ${ev.name || ev.event_key} ${ev.year || ''}. `),
          h('span.cap-red', `Red: ${lineup('red')}. `), h('span.cap-blue', `Blue: ${lineup('blue')}. `),
          h('a', { href: matchHref(ev.event_key, match.match_key) }, 'Open the full match page')));
    } catch (err) {
      featureSlot.replaceChildren(errorState(err, mountFeature));
    }
  }

  return {
    title: null,
    node,
    mounted: mountFeature,
    destroy() { if (player) player.destroy(); },
  };
}
