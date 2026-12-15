"""Floor-fuel documents for the scouting loader: source resolution + a compact,
disk-cached form that 138 matches can share one process with.

A full floor-fuel doc (``web/field/floor_fuel.build_document``) is ~17 MB of
JSON per match, almost all of it per-frame ``pieces`` and sparse ``cells``.
The scouting metrics only need the per-frame zone/cluster summaries and the
density/confidence grids, so the loader keeps a COMPACT doc in
``MatchData.floor_fuel``:

* same top-level keys as the source (``grid``, ``field_m``, ``sample_hz``,
  ``volleys``, ``meta``, ...);
* each frame keeps ``frame_num, t_match, period, remaining, zones, launches``
  plus the counts ``n_pieces``, ``n_clusters``, ``n_dense`` of the dropped
  ``pieces`` / ``clusters`` lists (clusters alone were ~2 MB of Python objects
  per match; the playback endpoint reads them from the full doc,
  ``MatchData.floor_fuel_path``);
* ``cells`` is replaced by two read-only uint8 (ny, nx) views ``_d_u8`` /
  ``_c_u8`` into one (2, F, ny, nx) array per match, exactly what
  ``decode_grid`` would rebuild from ``cells`` (cells not stored = 0 / 0).
  ``web.field.floor_fuel.decode_grid`` reads them when present.

The compact form is cached next to the source as ``<stem>.compact.json`` (light
JSON) + ``<stem>.compact.npy`` (the grids, uncompressed so they are
memory-mapped: clean file-backed pages, not process heap). The JSON records
the source's size + mtime_ns and ``COMPACT_VERSION``; any mismatch rebuilds.
A source dir that is not writable just skips the cache.

Source priority for a match (``resolve``):
  1. ``<replay_dir>/floor_fuel.json.gz`` (or ``.json``): the live pipeline sidecar;
  2. ``<backfill_dir>/<event_key>/<match_key>.json.gz`` (``.json``), written by
     ``scripts/floor_fuel_batch.py``; ``backfill_dir`` = env
     ``FLOOR_FUEL_BACKFILL_DIR`` or ``data/floor_fuel``.
"""
from __future__ import annotations

import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BACKFILL_DIR = REPO / "data" / "floor_fuel"
COMPACT_VERSION = 2
_FRAME_KEYS = ("frame_num", "t_match", "period", "remaining", "zones", "launches")
_SIDECAR_NAMES = ("floor_fuel.json.gz", "floor_fuel.json")


def backfill_dir() -> Path:
    env = os.environ.get("FLOOR_FUEL_BACKFILL_DIR")
    return Path(env) if env else DEFAULT_BACKFILL_DIR


def resolve(replay_dir, event_key: str, match_key: str) -> Optional[Path]:
    """The floor-fuel doc for one match (sidecar first, then back-fill), or None."""
    if replay_dir:
        for name in _SIDECAR_NAMES:
            cand = Path(replay_dir) / name
            if cand.is_file():
                return cand
    if event_key and match_key:
        base = backfill_dir() / str(event_key)
        for ext in (".json.gz", ".json"):
            cand = base / f"{match_key}{ext}"
            if cand.is_file():
                return cand
    return None


def backfill_fingerprint(event_key: str) -> tuple:
    """((name, size, mtime_ns), ...) of an event's back-fill docs (cache key part)."""
    base = backfill_dir() / str(event_key)
    out = []
    try:
        for e in os.scandir(base):
            if e.name.endswith((".json.gz", ".json")) and ".compact." not in e.name:
                st = e.stat()
                out.append((e.name, int(st.st_size), int(st.st_mtime_ns)))
    except OSError:
        return ()
    return tuple(sorted(out))


def _stem(src: Path) -> str:
    name = src.name
    for ext in (".json.gz", ".json"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def cache_paths(src: Path) -> tuple:
    """(light json, grids npy) cache files for a source doc."""
    s = _stem(src)
    return src.with_name(f"{s}.compact.json"), src.with_name(f"{s}.compact.npy")


def read_doc(src: Path) -> dict:
    if src.name.endswith(".gz"):
        with gzip.open(src, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(src.read_text(encoding="utf-8"))


def compact_doc(doc: dict) -> tuple:
    """(light doc without grids, uint8 array (2, F, ny, nx)) from a full doc."""
    g = doc.get("grid") or {}
    nx, ny = int(g.get("nx") or 0), int(g.get("ny") or 0)
    frames = doc.get("frames") or []
    arr = np.zeros((2, len(frames), max(ny, 0), max(nx, 0)), np.uint8)
    out_frames = []
    for i, fr in enumerate(frames):
        cells = fr.get("cells") or ()
        if cells and nx > 0 and ny > 0:
            c = np.asarray(cells, dtype=np.int64).reshape(-1, 4)
            ok = (c[:, 0] >= 0) & (c[:, 0] < nx) & (c[:, 1] >= 0) & (c[:, 1] < ny)
            c = c[ok]
            arr[0, i, c[:, 1], c[:, 0]] = np.clip(c[:, 2], 0, 255)
            arr[1, i, c[:, 1], c[:, 0]] = np.clip(c[:, 3], 0, 255)
        light = {k: fr.get(k) for k in _FRAME_KEYS if k in fr}
        clusters = fr.get("clusters") or ()
        light["n_clusters"] = len(clusters)
        light["n_dense"] = sum(1 for cl in clusters if cl.get("tier") == "dense")
        light["n_pieces"] = len(fr.get("pieces") or ())
        out_frames.append(light)
    top = {k: v for k, v in doc.items() if k != "frames"}
    top["frames"] = out_frames
    return top, arr


def attach_grids(light: dict, arr: np.ndarray) -> dict:
    """Give every frame its ``_d_u8`` / ``_c_u8`` (ny, nx) views into ``arr``."""
    for i, fr in enumerate(light.get("frames") or []):
        fr["_d_u8"] = arr[0, i]
        fr["_c_u8"] = arr[1, i]
    return light


def _src_key(src: Path) -> dict:
    st = src.stat()
    return {"compact_version": COMPACT_VERSION, "source_size": int(st.st_size),
            "source_mtime_ns": int(st.st_mtime_ns)}


def _cache_valid(src: Path) -> bool:
    """Cheap check (first line of the light json only) that the cache matches ``src``."""
    jp, npy = cache_paths(src)
    try:
        if not (jp.is_file() and npy.is_file()):
            return False
        with open(jp, "r", encoding="utf-8") as fh:
            return json.loads(fh.readline()) == _src_key(src)
    except (OSError, ValueError):
        return False


def _read_cache(src: Path) -> Optional[dict]:
    jp, npy = cache_paths(src)
    try:
        if not (jp.is_file() and npy.is_file()):
            return None
        with open(jp, "r", encoding="utf-8") as fh:
            if json.loads(fh.readline()) != _src_key(src):
                return None
            light = json.loads(fh.read())
        arr = np.load(npy, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 4 or arr.shape[1] != len(light.get("frames") or []):
            return None
        return attach_grids(light, arr)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_cache(src: Path, light: dict, arr: np.ndarray) -> bool:
    jp, npy = cache_paths(src)
    tag = f".tmp{os.getpid()}"
    try:
        key = _src_key(src)
        tmp_npy = npy.with_name(npy.name + tag)
        with open(tmp_npy, "wb") as fh:
            np.save(fh, np.ascontiguousarray(arr), allow_pickle=False)
        tmp_jp = jp.with_name(jp.name + tag)
        # line 1 = validation key (read alone by _cache_valid), line 2 = the doc
        tmp_jp.write_text(json.dumps(key) + "\n" + json.dumps(light, separators=(",", ":")),
                          encoding="utf-8")
        os.replace(tmp_npy, npy)
        os.replace(tmp_jp, jp)     # json last: it is what validates the pair
        return True
    except (OSError, ValueError, TypeError):
        for p in (npy.with_name(npy.name + tag), jp.with_name(jp.name + tag)):
            try:
                p.unlink()
            except OSError:
                pass
        return False


def build_cache(src) -> bool:
    """Build (or refresh) the compact cache for one source; True if it is valid after."""
    src = Path(src)
    if _cache_valid(src):
        return True
    try:
        light, arr = compact_doc(read_doc(src))
    except (OSError, ValueError):
        return False
    return _write_cache(src, light, arr)


def load_compact(src, use_cache: bool = True) -> Optional[dict]:
    """The compact doc for ``src`` (cache hit, else built and cached), or None
    when the source is missing / unreadable / has no frames."""
    if src is None:
        return None
    src = Path(src)
    if not src.is_file():
        return None
    if use_cache:
        hit = _read_cache(src)
        if hit is not None:
            return hit if hit.get("frames") else None
    try:
        light, arr = compact_doc(read_doc(src))
    except (OSError, ValueError):
        return None
    if not light.get("frames"):
        return None
    if use_cache and _write_cache(src, light, arr):
        hit = _read_cache(src)          # re-open memory-mapped
        if hit is not None:
            return hit
    return attach_grids(light, arr)


def prebuild(sources: Iterable, workers: Optional[int] = None) -> int:
    """Build missing/stale caches for ``sources`` in parallel (spawned worker
    processes: JSON parsing is CPU bound). Returns how many were (re)built.
    Falls back to serial on any pool failure."""
    todo = []
    for s in sources:
        if s is None:
            continue
        s = Path(s)
        if not _cache_valid(s):
            todo.append(str(s))
    if not todo:
        return 0
    n = workers or min(8, max(1, (os.cpu_count() or 2) // 2), len(todo))
    if n > 1 and len(todo) > 2:
        try:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
                return sum(bool(ok) for ok in ex.map(build_cache, todo, chunksize=2))
        except Exception:
            pass
    return sum(build_cache(s) for s in todo)
