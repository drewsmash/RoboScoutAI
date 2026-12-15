"""Scouting metric registry.

A metric is a ``Metric`` subclass decorated with ``@register``:

    @register
    class MyMetric(Metric):
        key = "my_metric"
        title = "My metric"
        version = 1
        years = None            # None = every season, else a tuple of years
        description = "..."
        default_params = {"threshold": 1.0}

        def compute(self, matches, params) -> dict:
            return {"teams": {"3128": {...}}, "params": params}

``compute`` takes the loader's ``list[MatchData]`` and returns plain JSON. The
``teams`` dict (keyed by team number as a string) is required — the export
envelope and the one-team API filter both read it. Any other top-level keys
(e.g. a ``legend``) pass through unchanged.

Adding a metric = one module under ``web/scouting/metrics/`` + one import line
in ``metrics/__init__.py``.

``run_metric(..., exclude_dead=True)`` leaves out the matches the announcer said a
team's robot was dead (``metrics/announcer.dead_teams``) from THAT team's own
numbers, for metrics with ``honors_exclude_dead = True``: their ``compute`` gets
shallow copies of those matches with ``MatchData.excluded_teams`` set and must
skip those teams' own per-match rows / per-team sums, while the robot stays in
the match for everyone else (alliance totals, attribution, defense, event maps).
"""
from __future__ import annotations

import copy
import math
import threading
from collections import OrderedDict
from typing import Optional

_REGISTRY: dict = {}
_CACHE: "OrderedDict" = OrderedDict()      # LRU of metric envelopes
_LOAD_CACHE: "OrderedDict" = OrderedDict() # LRU of loaded events
_CACHE_MAX = 64
_LOAD_CACHE_MAX = 8
_CACHE_LOCK = threading.Lock()


class Metric:
    key: str = ""
    title: str = ""
    version: int = 1
    years: Optional[tuple] = None
    description: str = ""
    default_params: dict = {}
    # {param: (lo, hi)} inclusive bounds for numeric params. Overrides outside
    # them (or non-finite) are rejected: grid / cell sizes drive array sizes.
    param_bounds: dict = {}
    # True when compute() skips each match's ``MatchData.excluded_teams`` in those
    # teams' own rows and sums (and only there): run_metric's exclude_dead.
    honors_exclude_dead: bool = False

    def applies_to(self, year: int) -> bool:
        return self.years is None or int(year) in self.years

    def compute(self, matches: list, params: dict) -> dict:   # pragma: no cover
        raise NotImplementedError

    def info(self) -> dict:
        return {"key": self.key, "title": self.title, "version": self.version,
                "years": list(self.years) if self.years else None,
                "description": self.description, "default_params": dict(self.default_params),
                "param_bounds": {k: list(v) for k, v in self.param_bounds.items()},
                "honors_exclude_dead": bool(self.honors_exclude_dead)}


def register(cls):
    inst = cls()
    if not inst.key:
        raise ValueError(f"{cls.__name__} has no key")
    _REGISTRY[inst.key] = inst
    return cls


def _ensure_loaded() -> None:
    import web.scouting.metrics  # noqa: F401  (registers the built-in metrics)


def get_metric(key: str) -> Optional[Metric]:
    _ensure_loaded()
    return _REGISTRY.get(key)


def all_metrics() -> list:
    _ensure_loaded()
    return list(_REGISTRY.values())


def available_metrics(year: int) -> list:
    return [m for m in all_metrics() if m.applies_to(year)]


def check_param(metric: Metric, key: str, value):
    """``value`` if acceptable for ``key``, else ValueError (non-finite or out of
    ``metric.param_bounds``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    lo, hi = metric.param_bounds.get(key, (None, None))
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ValueError(f"{key}={value} outside [{lo}, {hi}]")
    return value


def merged_params(metric: Metric, params: Optional[dict]) -> dict:
    """Defaults overlaid with typed, bounds-checked overrides (ValueError on a
    bad value)."""
    out = dict(metric.default_params)
    for k, v in (params or {}).items():
        if k not in out or v is None:
            continue
        if isinstance(out[k], bool):
            out[k] = v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(out[k], (int, float)):
            out[k] = check_param(metric, k, type(out[k])(v))
        else:
            out[k] = v
    return out


def _lru_put(cache: OrderedDict, key, value, cap: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        cache.popitem(last=False)


def run_metric(event_key: str, key: str, params: Optional[dict] = None, db_path=None,
               use_cache: bool = True, exclude_dead: bool = False) -> dict:
    """Load the event (cached on the replay set) and run one metric -> envelope.

    ``exclude_dead``: leave each team's dead-robot matches out of its own numbers
    (see the module docstring). Applied only when the metric honors it; the
    envelope's ``exclude_dead`` says whether it was applied and, when it was,
    ``excluded`` lists the left-out (team, match) pairs with the announcer's quotes."""
    from web.scouting.export import envelope
    from web.scouting.loader import event_season_year, load_event, source_fingerprint

    metric = get_metric(key)
    if metric is None:
        raise KeyError(f"unknown metric {key!r}")
    year = event_season_year(event_key)
    if not metric.applies_to(year):
        raise ValueError(f"metric {key!r} does not apply to {year}")
    p = merged_params(metric, params)
    applied = bool(exclude_dead) and bool(metric.honors_exclude_dead)
    fp = source_fingerprint(event_key, db_path)
    ck = (event_key, key, metric.version, tuple(sorted(p.items())), fp, str(db_path), applied)
    with _CACHE_LOCK:
        if use_cache and ck in _CACHE:
            _CACHE.move_to_end(ck)
            return _CACHE[ck]
    matches, skipped = _load_cached(event_key, fp, db_path, load_event)
    if applied:
        run_on, excluded = dead_excluded(matches)
    else:
        run_on, excluded = matches, None
    result = metric.compute(run_on, p)
    env = envelope(metric, event_key, year, matches, skipped, result, p,
                   exclude_dead=applied, excluded=excluded)
    with _CACHE_LOCK:
        # drop entries for stale fingerprints of this event, then bound the LRU
        for k in [k for k in _CACHE if k[0] == event_key and k[4] != fp]:
            _CACHE.pop(k, None)
        _lru_put(_CACHE, ck, env, _CACHE_MAX)
    return env


def dead_excluded(matches: list) -> tuple:
    """(matches to compute on, excluded pairs). Every match with a team the announcer
    said was dead becomes a shallow copy with ``excluded_teams`` set (the cached
    MatchData is never changed); the others are passed as they are. Pairs:
    [{team, match_key, comp_level, set_number, match_number, quotes}] in match
    order, then team."""
    from web.scouting.metrics.announcer import dead_teams
    from web.scouting.ranking import LEVEL_ORDER

    out, pairs = [], []
    for md in matches:
        dead = dead_teams(md)
        if not dead:
            out.append(md)
            continue
        cp = copy.copy(md)
        cp.excluded_teams = frozenset(dead)
        out.append(cp)
        for team, quotes in dead.items():
            pairs.append({"team": int(team), "match_key": md.match_key,
                          "comp_level": md.comp_level, "set_number": md.set_number,
                          "match_number": md.match_number, "quotes": list(quotes)})
    pairs.sort(key=lambda x: (LEVEL_ORDER.get(x["comp_level"], 9), x["set_number"],
                              x["match_number"], x["match_key"], x["team"]))
    return out, pairs


def _load_cached(event_key, fp, db_path, load_event) -> tuple:
    k = (event_key, fp, str(db_path))
    with _CACHE_LOCK:
        hit = _LOAD_CACHE.get(k)
        if hit is not None:
            _LOAD_CACHE.move_to_end(k)
            return hit
    out = load_event(event_key, db_path)
    with _CACHE_LOCK:
        for old in [o for o in _LOAD_CACHE if o[0] == event_key]:
            _LOAD_CACHE.pop(old, None)
        _lru_put(_LOAD_CACHE, k, out, _LOAD_CACHE_MAX)
    return out
