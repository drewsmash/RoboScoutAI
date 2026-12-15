// History-API router: same-origin link clicks render in place, every URL also works on load.

import { matchRoute, isAppPath } from './routes.js';
import { h, loading, errorState } from './ui.js';
import { NotFound } from './data.js';

const VIEWS = {
  home: () => import('./views/home.js'),
  how: () => import('./views/explainer.js'),
  events: () => import('./views/events.js'),
  event: () => import('./views/event.js'),
  match: () => import('./views/match.js'),
  team: () => import('./views/team.js'),
  notfound: () => import('./views/notfound.js'),
};

const main = document.getElementById('main');
const announcer = document.getElementById('route-announcer');
let token = 0;
let current = null;     // {destroy}
let firstRender = true;

if ('scrollRestoration' in history) history.scrollRestoration = 'manual';

function setNav(name) {
  for (const a of document.querySelectorAll('.site-nav a')) {
    const on = (a.dataset.nav === 'how-it-works' && name === 'how')
      || (a.dataset.nav === 'events' && ['events', 'event', 'match', 'team'].includes(name));
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
}

async function render({ restoreY = null, focus = true } = {}) {
  const my = ++token;
  const route = matchRoute(location.pathname);
  setNav(route.name);
  if (current && current.destroy) { try { current.destroy(); } catch (_) { /* ignore */ } }
  current = null;

  const spinTimer = setTimeout(() => {
    if (my === token) main.replaceChildren(h('div.wrap.page-pad', loading()));
  }, 120);

  let out;
  try {
    const mod = await VIEWS[route.name]();
    out = await mod.render(route.params, { isStale: () => my !== token });
  } catch (err) {
    if (err instanceof NotFound) {
      const nf = await VIEWS.notfound();
      out = await nf.render({ missing: err.path });
    } else {
      console.warn(err);
      out = {
        title: 'Could not load',
        node: h('div.wrap.page-pad', h('h1.page-title', { tabindex: -1 }, 'Something went wrong'),
          errorState(err, () => render())),
      };
    }
  }
  clearTimeout(spinTimer);
  if (my !== token) { if (out && out.destroy) out.destroy(); return; }

  main.replaceChildren(out.node);
  current = out;
  document.title = out.title ? `${out.title} | Parallax` : 'Parallax: FRC robot tracking from broadcast video';
  if (out.mounted) out.mounted();

  if (restoreY != null) window.scrollTo(0, restoreY);
  else if (location.hash) {
    const t = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (t) t.scrollIntoView(); else window.scrollTo(0, 0);
  } else window.scrollTo(0, 0);

  if (!firstRender && focus) {
    const h1 = main.querySelector('h1');
    const target = location.hash ? document.getElementById(decodeURIComponent(location.hash.slice(1))) : null;
    const el = target || h1 || main;
    if (!el.hasAttribute('tabindex')) el.setAttribute('tabindex', '-1');
    el.focus({ preventScroll: true });
    announcer.textContent = out.title || 'Parallax';
  }
  firstRender = false;
}

function saveScroll() {
  history.replaceState({ ...(history.state || {}), y: window.scrollY }, '');
}

export function navigate(url, { replace = false } = {}) {
  saveScroll();
  if (replace) history.replaceState({ y: 0 }, '', url); else history.pushState({ y: 0 }, '', url);
  render();
}

document.addEventListener('click', (e) => {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest && e.target.closest('a[href]');
  if (!a || a.target && a.target !== '_self' || a.hasAttribute('download') || a.dataset.native != null) return;
  const url = new URL(a.href, location.href);
  if (!isAppPath(url, location.origin)) return;
  e.preventDefault();
  if (url.pathname === location.pathname && url.search === location.search) {
    if (url.hash) {
      history.pushState(history.state, '', url.href);
      const t = document.getElementById(decodeURIComponent(url.hash.slice(1)));
      if (t) { t.scrollIntoView(); if (!t.hasAttribute('tabindex')) t.setAttribute('tabindex', '-1'); t.focus({ preventScroll: true }); }
    } else window.scrollTo(0, 0);
    return;
  }
  navigate(url.pathname + url.search + url.hash);
});

window.addEventListener('popstate', (e) => {
  render({ restoreY: e.state && typeof e.state.y === 'number' ? e.state.y : 0 });
});

let scrollT = 0;
window.addEventListener('scroll', () => {
  clearTimeout(scrollT);
  scrollT = setTimeout(saveScroll, 150);
}, { passive: true });

render({ restoreY: history.state && typeof history.state.y === 'number' ? history.state.y : null, focus: false });
