"""Check the archetype metric against pit scouting (Manta), from the cache only.

Manta pit scouting is a TEST SET: the scouting metric, loader and web app never
read it, and this script never calls the API. It reads the cached
``data/manta_cache/pit_{year}_{team}.json`` docs (partner data, git-ignored;
fetch missing ones with ``scripts/manta_client.py EVENT --pit --teams ...``),
runs ``run_metric(event, "archetype")`` read-only, joins on team number and
prints, per event:

  * pit coverage (and the fetch command for the teams with no cached doc);
  * height: pit trench/bump x our trench/bump/unknown, disagreements listed;
  * shooter: pit drum/turret/single x our ``shooter.computed_type`` (the rule's
    own answer, not ``type``, so scout labels don't flatter it). A "single"
    shooter feeds single file without a turret, so a "turret" guess on it counts
    as right. ``computed_type`` is the metric's confident tier: accuracy over
    the calls made, also restricted to teams whose pit entries agree, and the
    coverage (confident calls / teams at the event); the AUC of
    ``side_by_side_rel`` for pit drum vs pit turret;
  * the verify tier: how many teams need a person, and how often their
    ``lean`` hint matches pit scouting;
  * scout labels (known_shooters.json) whose pit class differs.

Always exits 0: it is a report, not a gate. ``--json OUT`` writes the numbers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_CACHE = REPO / "data" / "manta_cache"
PIT_CLASSES = ("drum", "turret", "single")
GUESSES = ("drum", "turret", "unknown")
_MULTI = re.compile(r"\b(double|triple|quad|drum|full[ -]?width|shotgun|wide)\b|\d+\s*(wide|balls)")


# ------------------------------------------------------------------ pit truth
def archetype_class(text) -> Optional[str]:
    """One pit "Robot Archetype" answer -> "drum" | "turret" | "single" | None.
    Turret (incl. "Double Turret") unless it also says drum ("turreted drum" is
    a drum); multi-wide shooters (double/triple/quad, drum, full width, N wide,
    shotgun) are drums; "Single-Shooter" is single file without a turret;
    anything else (dumper, defence, free text) is None."""
    a = str(text or "").strip().lower()
    if not a:
        return None
    if "turret" in a and "drum" not in a:
        return "turret"
    if "single" in a:
        return "single"
    if _MULTI.search(a):
        return "drum"
    return None


def _responses(doc: dict) -> list:
    return [((e or {}).get("data") or {}).get("responses") or {} for e in (doc or {}).get("entries") or ()]


def shooter_truth(doc: dict) -> dict:
    """Majority class over a team's pit entries: {"class", "conflict", "answers"}.
    A tie between classes gives class None (conflict True)."""
    answers = [r.get("Robot Archetype") for r in _responses(doc)]
    classes = [c for c in (archetype_class(a) for a in answers) if c]
    cls = None
    if classes:
        top = Counter(classes).most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            cls = top[0][0]
    return {"class": cls, "conflict": len(set(classes)) > 1,
            "answers": [a for a in answers if a not in (None, "")]}


def height_truth(doc: dict) -> dict:
    """{"class", "answered", "trench"}: "bump" if no answering entry lists
    "Cross Trench", "trench" if at least half do, None if none answered (or
    fewer than half but some do)."""
    navs = [r.get("Obstacle Navigation") for r in _responses(doc)]
    navs = [n if isinstance(n, list) else [n] for n in navs if n]
    k = sum("Cross Trench" in n for n in navs)
    cls = None
    if navs:
        cls = "bump" if k == 0 else ("trench" if 2 * k >= len(navs) else None)
    return {"class": cls, "answered": len(navs), "trench": k}


def load_pit(cache_dir: Path, year: int, team: int) -> Optional[dict]:
    p = Path(cache_dir) / f"pit_{year}_{team}.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------- scoring
def call_right(guess: str, pit_cls: str) -> bool:
    return (guess == "drum" and pit_cls == "drum") or (guess == "turret" and pit_cls in ("turret", "single"))


def shooter_confusion(rows: list) -> dict:
    """rows: [{"team", "pit", "conflict", "guess", "rel", ...}] (pit not None).
    -> confusion {pit: {guess: n}}, calls/right overall and for non-conflicting
    teams, wrong rows."""
    conf = {p: {g: 0 for g in GUESSES} for p in PIT_CLASSES}
    calls = right = calls_ok = right_ok = 0
    wrong = []
    for r in rows:
        g = r["guess"] if r["guess"] in ("drum", "turret") else "unknown"
        conf[r["pit"]][g] += 1
        if g == "unknown":
            continue
        ok = call_right(g, r["pit"])
        calls += 1
        right += ok
        if not r.get("conflict"):
            calls_ok += 1
            right_ok += ok
        if not ok:
            wrong.append(r)
    return {"confusion": conf, "calls": calls, "right": right,
            "calls_no_conflict": calls_ok, "right_no_conflict": right_ok, "wrong": wrong}


def lean_check(rows: list) -> dict:
    """Verify-tier rows (``confidence`` "verify") with a pit class: how often the
    ``lean`` hint matches pit scouting ("single" counts as turret-like)."""
    v = [r for r in rows if r.get("confidence") == "verify"]
    with_lean = [r for r in v if r.get("lean") in ("drum", "turret")]
    right = sum(call_right(r["lean"], r["pit"]) for r in with_lean)
    return {"verify_with_pit": len(v), "with_lean": len(with_lean), "lean_right": right,
            "lean_wrong": [r for r in with_lean if not call_right(r["lean"], r["pit"])]}


def height_confusion(rows: list) -> dict:
    """rows: [{"team", "pit", "ours", ...}] (pit not None)."""
    conf = {p: {o: 0 for o in ("trench", "bump", "unknown")} for p in ("trench", "bump")}
    disagree = []
    for r in rows:
        o = r["ours"] if r["ours"] in ("trench", "bump") else "unknown"
        conf[r["pit"]][o] += 1
        if o != "unknown" and o != r["pit"]:
            disagree.append(r)
    decided = sum(conf[p][o] for p in conf for o in ("trench", "bump"))
    return {"confusion": conf, "decided": decided, "agree": decided - len(disagree), "disagree": disagree}


def auc(pos: list, neg: list) -> Optional[float]:
    """P(pos > neg), ties half; None without both classes."""
    pos = [float(v) for v in pos if v is not None]
    neg = [float(v) for v in neg if v is not None]
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(s / (len(pos) * len(neg)), 3)


def _pct(a, b):
    return f"{a}/{b}" + (f" ({100 * a / b:.0f}%)" if b else "")


# --------------------------------------------------------------------- event
def check_event(event: str, year: int, cache_dir: Path, result: Optional[dict] = None) -> dict:
    if result is None:
        from web.scouting.registry import run_metric
        result = run_metric(event, "archetype")
    from web.scouting.metrics.archetype import known_shooters
    T = result.get("teams") or {}
    teams = sorted(int(t) for t in T)
    pit = {t: load_pit(cache_dir, year, t) for t in teams}
    missing = [t for t in teams if pit[t] is None]

    h_rows, s_rows = [], []
    for t in teams:
        if pit[t] is None:
            continue
        row = T[str(t)]
        ht, st = height_truth(pit[t]), shooter_truth(pit[t])
        sh = row.get("shooter") or {}
        if ht["class"]:
            h_rows.append({"team": t, "pit": ht["class"], "ours": (row.get("height") or {}).get("class"),
                           "height_in": ((row.get("height") or {}).get("image") or {}).get("height_in"),
                           "pit_nav": [r.get("Obstacle Navigation") for r in _responses(pit[t])]})
        if st["class"]:
            s_rows.append({"team": t, "pit": st["class"], "conflict": st["conflict"],
                           "guess": sh.get("computed_type"), "rel": sh.get("side_by_side_rel"),
                           "peak_rel": sh.get("peak_rel"), "lean": sh.get("lean"),
                           "confidence": sh.get("confidence"),
                           "pit_answers": st["answers"]})
    h = height_confusion(h_rows)
    s = shooter_confusion(s_rows)
    rel = {c: [r["rel"] for r in s_rows if r["pit"] == c] for c in PIT_CLASSES}
    labels = known_shooters(year)
    label_diff = []
    for t, lab in sorted(labels.items()):
        if str(t) in T and pit.get(t) is not None:
            st = shooter_truth(pit[t])
            if st["class"] and not call_right(lab, st["class"]):
                label_diff.append({"team": t, "label": lab, "pit": st["class"], "pit_answers": st["answers"]})
    return {"event": event, "teams": len(teams), "with_pit": len(teams) - len(missing), "missing": missing,
            "fetch_cmd": (f"scripts/manta_client.py {event} --pit --teams {','.join(map(str, missing))}"
                          if missing else None),
            "height": h, "shooter": s,
            "confident_calls": sum(1 for t in T.values() if (t.get("shooter") or {}).get("computed_type")),
            "verify_teams": sum(1 for t in T.values() if (t.get("shooter") or {}).get("confidence") == "verify"),
            "verify_lean": lean_check(s_rows),
            "auc_side_rel_drum_vs_turret": auc(rel["drum"], rel["turret"]),
            "auc_side_rel_drum_vs_turret_or_single": auc(rel["drum"], rel["turret"] + rel["single"]),
            "label_vs_pit": label_diff}


def report(r: dict) -> str:
    L = [f"=== {r['event']}: {r['with_pit']} of {r['teams']} teams have cached pit data"]
    if r["missing"]:
        L.append(f"  no pit doc: {r['missing']}")
        L.append(f"  fetch: {r['fetch_cmd']}")
    h = r["height"]
    L.append(f"HEIGHT  pit \\ ours   trench  bump  unknown")
    for p, row in h["confusion"].items():
        L.append(f"        {p:<11} {row['trench']:>6} {row['bump']:>5} {row['unknown']:>8}")
    L.append(f"  agree {_pct(h['agree'], h['decided'])} of the teams we decided")
    for d in h["disagree"]:
        L.append(f"  x {d['team']}: ours {d['ours']} ({d['height_in']} in), pit {d['pit']}, nav {d['pit_nav']}")
    s = r["shooter"]
    L.append(f"SHOOTER pit \\ guess   drum  turret  unknown   (computed_type = confident tier)")
    for p, row in s["confusion"].items():
        L.append(f"        {p:<11} {row['drum']:>5} {row['turret']:>7} {row['unknown']:>8}")
    L.append(f"  calls right {_pct(s['right'], s['calls'])}; pit entries agreeing: "
             f"{_pct(s['right_no_conflict'], s['calls_no_conflict'])}  (single counts as turret-like)")
    L.append(f"  coverage: {r['confident_calls']} confident calls of {r['teams']} teams at the event")
    for w in s["wrong"]:
        L.append(f"  x {w['team']}: guess {w['guess']} (rel {w['rel']}, peak_rel {w.get('peak_rel')}), "
                 f"pit {w['pit']}{' [conflict]' if w['conflict'] else ''} {w['pit_answers']}")
    L.append(f"  AUC side_by_side_rel pit drum vs turret: {r['auc_side_rel_drum_vs_turret']}; "
             f"vs turret+single: {r['auc_side_rel_drum_vs_turret_or_single']}")
    vl = r["verify_lean"]
    L.append(f"VERIFY  {r['verify_teams']} teams need a person ({vl['verify_with_pit']} with a pit class); "
             f"lean matches pit {_pct(vl['lean_right'], vl['with_lean'])}")
    for w in vl["lean_wrong"]:
        L.append(f"  ~ {w['team']}: lean {w['lean']} (rel {w['rel']}, peak_rel {w.get('peak_rel')}), "
                 f"pit {w['pit']}{' [conflict]' if w['conflict'] else ''} {w['pit_answers']}")
    if r["label_vs_pit"]:
        L.append("SCOUT LABELS that pit scouting contradicts:")
        for d in r["label_vs_pit"]:
            L.append(f"  {d['team']}: label {d['label']}, pit {d['pit']} {d['pit_answers']}")
    else:
        L.append("SCOUT LABELS: none contradicted by pit scouting (at this event)")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("events", nargs="+")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    a = ap.parse_args(argv)
    out = []
    for ev in a.events:
        try:
            r = check_event(ev, a.year, a.cache_dir)
        except Exception as e:                       # a report, not a gate
            print(f"=== {ev}: failed: {e!r}")
            continue
        out.append(r)
        print(report(r))
        print()
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=str))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
