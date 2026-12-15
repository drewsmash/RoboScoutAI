// Pure timing / interpolation logic, shared by the match player and tested in node.
// Video time <-> source frame follows DATA.md "Lining the field map up with the replay video".

/** Index of the last element in a sorted numeric array that is <= v (-1 if none). */
export function lastLE(arr, v, key = (x) => x) {
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (key(arr[mid]) <= v) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

/** Replay video frame index shown at video time T (seconds). */
export function videoFrameIndex(video, T) {
  const n = video.n_frames || Math.round((video.duration_s || 0) * video.fps) || 1;
  const i = Math.floor(T * video.fps + 1e-6);
  return Math.max(0, Math.min(n - 1, i));
}

/** Source frame shown at replay-video time T. */
export function videoTimeToSourceFrame(video, T) {
  const i = videoFrameIndex(video, T);
  const sync = video.sync && video.sync.length ? video.sync : [[0, 0]];
  const k = Math.max(0, lastLE(sync, i, (s) => s[0]));
  const [i0, f0] = sync[k];
  return f0 + (i - i0) * (video.step || 1);
}

/**
 * Video time that shows source frame f. Inside a run: the matching video frame.
 * In a gap between runs (frames that were never analysed): the start of the next run.
 * Returns the middle of that video frame, so floor(T * fps) lands on it.
 */
export function sourceFrameToVideoTime(video, f) {
  const sync = video.sync && video.sync.length ? video.sync : [[0, 0]];
  const n = video.n_frames || Math.round((video.duration_s || 0) * video.fps) || 1;
  const step = video.step || 1;
  let k = lastLE(sync, f, (s) => s[1]);
  let i;
  if (k < 0) i = sync[0][0];
  else {
    const [i0, f0] = sync[k];
    const runEnd = k + 1 < sync.length ? sync[k + 1][0] - 1 : n - 1;
    const want = i0 + Math.round((f - f0) / step);
    i = want <= runEnd ? want : (k + 1 < sync.length ? sync[k + 1][0] : runEnd);
  }
  i = Math.max(0, Math.min(n - 1, i));
  return (i + 0.5) / video.fps;
}

/** Source frame range covered by the replay video: [first, last]. */
export function videoSourceSpan(video) {
  const n = video.n_frames || Math.round((video.duration_s || 0) * video.fps) || 1;
  const sync = video.sync && video.sync.length ? video.sync : [[0, 0]];
  const [iL, fL] = sync[sync.length - 1];
  return [sync[0][1], fL + (n - 1 - iL) * (video.step || 1)];
}

/**
 * Prepare a robot for fast lookup: segment id per point (-1 = not in any segment).
 * segments are inclusive index ranges [a, b].
 */
export function prepareRobot(r) {
  const n = (r.frame || []).length;
  const seg = new Int32Array(n).fill(-1);
  (r.segments || []).forEach(([a, b], s) => {
    for (let i = Math.max(0, a); i <= Math.min(n - 1, b); i++) seg[i] = s;
  });
  return { ...r, frame: r.frame || [], x: r.x || [], y: r.y || [], seg };
}

/**
 * Position of a prepared robot at source frame f, or null when it is not tracked there.
 * Interpolates only between two points of the same segment.
 * Returns {x, y, j} where j is the index of the point at or before f.
 */
export function robotAt(r, f) {
  const fr = r.frame, n = fr.length;
  if (!n || f < fr[0] || f > fr[n - 1]) return null;
  const j = lastLE(fr, f);
  if (j < 0 || r.seg[j] < 0) return null;
  if (fr[j] === f || j === n - 1) {
    return fr[j] === f ? { x: r.x[j], y: r.y[j], j } : null;
  }
  if (r.seg[j + 1] !== r.seg[j]) return null;
  const t = (f - fr[j]) / (fr[j + 1] - fr[j]);
  return { x: r.x[j] + (r.x[j + 1] - r.x[j]) * t, y: r.y[j] + (r.y[j + 1] - r.y[j]) * t, j };
}

/** Phase that contains source frame f (latest-starting match wins), or null. */
export function phaseAt(phases, f) {
  let best = null;
  for (const p of phases || []) {
    if (f >= p.start_frame && f < p.end_frame && (!best || p.start_frame >= best.start_frame)) best = p;
  }
  return best;
}
