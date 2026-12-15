"""Match-order parsing and calibration-epoch selection (pure, no IO).

Match order is the FRC convention parsed from the match key — qual before playoff,
then ascending set/match number — NOT wall-clock time. Calibrations are anchored to
a start match and apply forward in this order until the next epoch.
"""
from __future__ import annotations
import re

# comp_level rank (lower = earlier in the event)
_LEVEL_RANK = {"qm": 0, "ef": 1, "qf": 2, "sf": 3, "f": 4}
_KEY_RE = re.compile(r".*_(qm|ef|qf|sf|f)(\d+)(?:m(\d+))?$")


def match_sort_key(match_key: str) -> tuple:
    """Sortable (level_rank, set_number, match_number) for an FRC match key like
    '2026hop_qm72' or '2026hop_sf1m1'. Unknown/garbage keys sort last."""
    m = _KEY_RE.match(match_key or "")
    if not m:
        return (99, 0, 0)
    level, n1, n2 = m.group(1), int(m.group(2)), m.group(3)
    if n2 is None:                      # quals: '_qm72' -> n1 is the match number
        return (_LEVEL_RANK[level], 0, n1)
    return (_LEVEL_RANK[level], n1, int(n2))   # playoffs: setN matchM


SEGMENT_METHOD = "auto_segment"


def is_segment_version(v) -> bool:
    """A camera_segments version (source.method "auto_segment"): the calibration of
    one steady segment of ONE match, before a mid-match camera move. It is loaded
    by version id only (job slices, HUD) and never becomes an epoch."""
    return ((v or {}).get("source") or {}).get("method") == SEGMENT_METHOD


def is_mid_match_version(v, match_key) -> bool:
    """A version adopted for a LATER steady segment of ``match_key`` (camera_segments:
    the last segment's adoption is anchored at the match it moved in, with
    ``source.segment``). It describes the post-move framing, so it covers the NEXT
    match but not the start of a re-run of ``match_key`` itself."""
    seg = ((v or {}).get("source") or {}).get("segment") or {}
    return bool(match_key) and seg.get("match_key") == match_key


def select_start_epoch(versions, match_key):
    """``select_epoch`` for the START of ``match_key``: skips versions this same
    match adopted for a post-move segment (``is_mid_match_version``), so a re-run
    checks its pre-move footage against the pre-move framing. Falls back to
    ``select_epoch`` when nothing else covers."""
    pre = [v for v in (versions or []) if not is_mid_match_version(v, match_key)]
    return select_epoch(pre, match_key) or select_epoch(versions, match_key)


def select_epoch(versions, match_key):
    """Return the calibration version whose epoch covers ``match_key``.

    versions: list of dicts with at least 'start_match' (a match key or None) and
    'version_id'; 'created_at' used as a tiebreak / for the None-key fallback.
    Rule: pick the greatest start_match that sorts <= match_key. A None start_match
    (legacy) sorts before all matches (covers from the start). If every version
    starts AFTER match_key, the earliest still wins (earliest extends back to the
    start). Returns None only if versions is empty. If match_key is None, return the
    most recently created version.

    camera_segments "auto_segment" versions (``is_segment_version``) are never
    selected: None when they are all there is.
    """
    versions = [v for v in (versions or []) if not is_segment_version(v)]
    if not versions:
        return None
    if match_key is None:
        return max(versions, key=lambda v: v.get("created_at") or "")
    target = match_sort_key(match_key)

    def start_key(v):
        sm = v.get("start_match")
        return (-1, 0, 0) if sm is None else match_sort_key(sm)

    covering = [v for v in versions if start_key(v) <= target]
    pool = covering if covering else versions   # else: earliest extends backward
    # Tie-break equal start keys (e.g. several start_match=None versions) toward
    # the most recently created — so recalibrating actually takes effect and a
    # stale/broken earlier stub is never preferred over a newer good version.
    return max(pool, key=lambda v: (start_key(v), v.get("created_at") or "",
                                    v.get("version_id") or ""))
