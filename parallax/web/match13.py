"""Match13 API client and local cache for per-team Expected Points (xP) priors.

Fetches and caches ``GET https://actions.match13.com/v1/events/{event_key}/matches``
using ``Authorization: Bearer $MATCH13_API_KEY`` (from environment or repo ``.env``).

Used as the principled fallback prior when two or more robots on the same
alliance shoot simultaneously and visual fire-rate separation is ambiguous:
actual match points are split in proportion to each active shooter's Match13
teleop xP (``xTelePre`` / ``xTelePost``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import httpx

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://actions.match13.com/v1"
DEFAULT_CACHE_DIR = REPO / "data" / "match13_cache"
LEGACY_CACHE_DIRS = (REPO / "docs" / "blog" / "cmp" / "data",)

# In-process memo: (event_key, cache_dir_str) -> raw JSON payload or None
_MEMO: dict[tuple[str, str], Optional[dict]] = {}


def get_api_key() -> str:
    """Read MATCH13_API_KEY from environment or repo .env without raising."""
    key = os.environ.get("MATCH13_API_KEY", "").strip()
    if key:
        return key
    env_path = REPO / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("MATCH13_API_KEY="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            pass
    return ""


def get_base_url() -> str:
    return (os.environ.get("MATCH13_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("matches"), list):
            return data
    except (OSError, ValueError):
        pass
    return None


def _write_json_atomic(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def clear_cache() -> None:
    """Clear in-process memoization (for tests or forced refresh)."""
    _MEMO.clear()


def load_event_matches(
    event_key: str,
    *,
    allow_network: bool = True,
    refresh: bool = False,
    cache_dir: Optional[Path] = None,
    timeout_s: float = 10.0,
) -> Optional[dict]:
    """Load Match13 event match ratings from cache or live API.

    Fails softly (returns ``None``) if unconfigured, offline, or the event does
    not exist on Match13.
    """
    ev = str(event_key or "").strip()
    if not ev:
        return None
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    mkey = (ev, str(cdir))
    if not refresh and mkey in _MEMO:
        return _MEMO[mkey]

    primary = cdir / f"match13_{ev}_matches.json"
    if not refresh:
        for cand in (primary, *(d / f"match13_{ev}_matches.json" for d in LEGACY_CACHE_DIRS)):
            doc = _read_json(cand)
            if doc is not None:
                _MEMO[mkey] = doc
                return doc

    if not allow_network:
        _MEMO[mkey] = None
        return None

    api_key = get_api_key()
    if not api_key:
        _MEMO[mkey] = None
        return None

    url = f"{get_base_url()}/events/{ev}/matches"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
            resp.raise_for_status()
            doc = resp.json()
        if isinstance(doc, dict) and isinstance(doc.get("matches"), list):
            _write_json_atomic(primary, doc)
            _MEMO[mkey] = doc
            return doc
    except Exception:
        pass

    _MEMO[mkey] = None
    return None


def _extract_team_entry(raw: Mapping[str, Any], prefer_pre: bool) -> dict[str, Any]:
    def _pick(pre_k: str, post_k: str) -> Optional[float]:
        keys = (pre_k, post_k) if prefer_pre else (post_k, pre_k)
        for k in keys:
            v = raw.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return None

    return {
        "teleop_xp": _pick("xTelePre", "xTelePost"),
        "auto_xp": _pick("xAutoPre", "xAutoPost"),
        "endgame_xp": _pick("xEndPre", "xEndPost"),
        "total_xp": _pick("xpPre", "xpPost"),
        "source": "pre" if prefer_pre and raw.get("xTelePre") is not None else "post",
    }


def _match_sort_key(m: Mapping[str, Any]) -> tuple[int, int, int]:
    key = str(m.get("key") or "")
    tail = key.split("_", 1)[1] if "_" in key else key
    if tail.startswith("qm"):
        try:
            return (0, 1, int(tail[2:]))
        except ValueError:
            return (0, 1, 0)
    for idx, prefix in enumerate(("ef", "qf", "sf", "f"), start=1):
        if tail.startswith(prefix):
            rest = tail[len(prefix):]
            if "m" in rest:
                a, b = rest.split("m", 1)
                try:
                    return (idx, int(a), int(b))
                except ValueError:
                    return (idx, 0, 0)
            try:
                return (idx, 1, int(rest))
            except ValueError:
                return (idx, 0, 0)
    return (9, 0, 0)


def get_match_team_xp(
    event_key: str,
    match_key: Optional[str] = None,
    *,
    prefer_pre: bool = True,
    allow_network: bool = True,
    cache_dir: Optional[Path] = None,
) -> dict[str, dict[str, Any]]:
    """Return ``{team_str: {"teleop_xp", "auto_xp", "endgame_xp", "total_xp", "source"}}``.

    When ``match_key`` is found in the Match13 event payload, returns that match's
    ratings (preferring pre-match ``xTelePre`` / ``xAutoPre`` so there is no
    target leakage from the match being scored). For teams not listed in that
    match (or when ``match_key`` is omitted/not found), falls back to each team's
    latest available rating in the event.
    """
    doc = load_event_matches(
        event_key, allow_network=allow_network, cache_dir=cache_dir,
    )
    if not doc:
        return {}

    matches = sorted(doc.get("matches") or (), key=_match_sort_key)
    latest: dict[str, dict[str, Any]] = {}
    exact: dict[str, dict[str, Any]] = {}
    for m in matches:
        teams = m.get("teams") or {}
        if not isinstance(teams, dict):
            continue
        is_target = bool(match_key and str(m.get("key") or "") == str(match_key))
        for team_str, vals in teams.items():
            if not isinstance(vals, dict):
                continue
            tkey = str(team_str).strip()
            latest[tkey] = _extract_team_entry(vals, prefer_pre=False)
            if is_target:
                exact[tkey] = _extract_team_entry(vals, prefer_pre=prefer_pre)

    out = dict(latest)
    out.update(exact)
    return out


def xp_ratios(
    teams: Sequence[str],
    team_xp: Optional[Mapping[str, Mapping[str, Any]]],
    *,
    period: str = "teleop",
    min_xp: float = 5.0,
) -> tuple[dict[str, float], bool]:
    """Compute normalized attribution shares across ``teams`` from Match13 xP.

    Returns ``(weights_by_team, used_match13)`` where weights sum to 1.0.
    Uses ``teleop_xp`` by default (or ``auto_xp`` when ``period == "auto"``,
    falling back to ``teleop_xp`` if ``auto_xp`` is absent). If no team in
    ``teams`` has a usable Match13 rating, returns uniform weights and
    ``used_match13=False``.
    """
    uniq = list(dict.fromkeys(str(t) for t in teams))
    if not uniq:
        return {}, False
    if len(uniq) == 1:
        return {uniq[0]: 1.0}, bool(team_xp and uniq[0] in team_xp)

    raw: dict[str, Optional[float]] = {}
    has_any = False
    for t in uniq:
        rec = (team_xp or {}).get(t)
        val = None
        if isinstance(rec, Mapping):
            if period == "auto":
                val = rec.get("auto_xp")
                if val is None or float(val) <= 0.0:
                    val = rec.get("teleop_xp")
            else:
                val = rec.get("teleop_xp")
                if val is None or float(val) <= 0.0:
                    val = rec.get("total_xp")
        if val is not None:
            try:
                fval = float(val)
                if fval == fval:  # finite / not NaN
                    raw[t] = fval
                    has_any = True
                    continue
            except (TypeError, ValueError):
                pass
        raw[t] = None

    if not has_any:
        eq = 1.0 / len(uniq)
        return {t: eq for t in uniq}, False

    known_vals = [max(min_xp, float(v)) for v in raw.values() if v is not None]
    default_unknown = float(sum(known_vals) / len(known_vals)) if known_vals else min_xp
    pos = {
        t: (max(min_xp, float(v)) if v is not None else default_unknown)
        for t, v in raw.items()
    }
    tot = sum(pos.values())
    if tot <= 0.0:
        eq = 1.0 / len(uniq)
        return {t: eq for t in uniq}, False
    return {t: pos[t] / tot for t in uniq}, True
