// JSON fetching from /data/..., cached in memory for the session.

export class NotFound extends Error {
  constructor(path) { super(`Not found: ${path}`); this.name = 'NotFound'; this.path = path; }
}

const cache = new Map();

export function getJSON(path) {
  const url = `/data/${path}`;
  if (cache.has(url)) return cache.get(url);
  const p = fetch(url, { headers: { Accept: 'application/json' } }).then(async (res) => {
    if (res.status === 404) throw new NotFound(path);
    if (!res.ok) throw new Error(`The server answered ${res.status} for ${path}.`);
    try { return await res.json(); }
    catch (_) { throw new Error(`${path} is not valid JSON.`); }
  });
  cache.set(url, p);
  p.catch(() => cache.delete(url));   // let a retry fetch again
  return p;
}

const enc = encodeURIComponent;
export const getIndex = () => getJSON('index.json');
export const getEvent = (ev) => getJSON(`events/${enc(ev)}/event.json`);
export const getTeam = (ev, team) => getJSON(`events/${enc(ev)}/teams/${enc(team)}.json`);
/** One team across every published event (change over time); null when the site has no index for it. */
export const getTeamIndex = (team) => getJSON(`teams/${enc(team)}.json`).catch((e) => { if (e instanceof NotFound) return null; throw e; });
export const getMatch = (ev, mk) => getJSON(`events/${enc(ev)}/matches/${enc(mk)}.json`);

// Published paths are opaque: encode the path segments, keep any query (e.g. "?v=<hash>") as given,
// and pass through a URL that is already absolute.
function under(root, p) {
  if (!p) return null;
  const s = String(p);
  if (/^(https?:)?\/\//i.test(s) || s.startsWith(`${root}/`)) return s;
  const q = s.search(/[?#]/);
  const path = q < 0 ? s : s.slice(0, q);
  const rest = q < 0 ? '' : s.slice(q);
  return `${root}/${path.replace(/^\/+/, '').split('/').map(enc).join('/')}${rest}`;
}
export const mediaUrl = (p) => under('/media', p);
export const dataUrl = (p) => under('/data', p);
