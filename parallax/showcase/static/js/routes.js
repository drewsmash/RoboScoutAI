// Route table and matcher. Pure (no DOM) so it can be tested in node.

const SEG = '([^/]+)';
export const ROUTES = [
  { name: 'home', re: /^\/$/ },
  { name: 'how', re: /^\/how-it-works\/?$/ },
  { name: 'events', re: /^\/events\/?$/ },
  { name: 'event', re: new RegExp(`^/events/${SEG}/?$`), keys: ['ev'] },
  { name: 'match', re: new RegExp(`^/events/${SEG}/matches/${SEG}/?$`), keys: ['ev', 'mk'] },
  { name: 'team', re: new RegExp(`^/events/${SEG}/teams/(\\d{1,5})/?$`), keys: ['ev', 'team'] },
];

/** Path -> {name, params}; unknown paths -> {name: 'notfound'}. */
export function matchRoute(pathname) {
  let path = pathname || '/';
  if (path.length > 1 && path.endsWith('//')) path = path.replace(/\/+$/, '/');
  for (const r of ROUTES) {
    const m = path.match(r.re);
    if (!m) continue;
    const params = {};
    try {
      (r.keys || []).forEach((k, i) => { params[k] = decodeURIComponent(m[i + 1]); });
    } catch (_) { return { name: 'notfound', params: {} }; }
    if (params.team) params.team = Number(params.team);
    return { name: r.name, params };
  }
  return { name: 'notfound', params: {} };
}

/** Should a click on this URL be handled by the router? */
export function isAppPath(url, origin) {
  if (url.origin !== origin) return false;
  return !/^\/(static|data|media|api)\//.test(url.pathname) && !/\.[a-z0-9]{2,5}$/i.test(url.pathname);
}
