"""Load an event's finished replays into ``MatchData`` for the scouting metrics.

One replay per match: several exist when a match was A/B'd. The newest
``complete`` replay whose summary carries ``window_labels`` (the current
identity method) wins; with none, the newest complete one is used and flagged
``legacy_labels``.

Identity: a robot sample belongs to the frame's ``team_number``. Unlabelled
samples are counted in ``tracked_s`` but not attributed to a team; the export
lists them per slot (``MatchData.unidentified``). A label naming a team
that is not in the TBA lineup is dropped (``off_roster``). Two slots carrying
the same team in one frame keep one sample (the confirmed one, else the first).

Synchronous sqlite3: called from a thread by the API.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Optional

from web.field.season import season_for_event
from web.scouting.clock import MatchClock
from web.scouting.geometry import to_alliance
from web.scouting.model import MatchData, Sample, TeamMatch
from web.scouting.provenance import identity_segments, match_cameras

REPO = Path(__file__).resolve().parents[2]
REPLAY_DIR = REPO / "web" / "replays"
FUEL_ATTR_DIR = REPO / "data" / "fuel_attribution"
_KEY_RE = re.compile(r"^(?P<event>[^_]+)_(?P<level>qm|ef|qf|sf|f)(?:(?P<set>\d+)m)?(?P<num>\d+)$")


def event_season_year(event_key: str) -> int:
    """The season year an event is played on (honours the per-event field-season
    override, POST /api/event/field-season), not just the key's prefix."""
    return int(season_for_event(event_key).year)


def default_db_path() -> Path:
    from web import database
    return Path(database.DB_PATH)


def parse_match_key(match_key: str) -> tuple:
    """'2026cur_qm8' -> ('qm', 1, 8); '2026cur_sf3m1' -> ('sf', 3, 1)."""
    m = _KEY_RE.match(match_key or "")
    if not m:
        return "unknown", 1, 0
    level = m.group("level")
    if m.group("set"):
        return level, int(m.group("set")), int(m.group("num"))
    return level, 1, int(m.group("num"))


def _meta_path(row: dict) -> Optional[Path]:
    for cand in (row.get("meta_path"), REPLAY_DIR / str(row["id"]) / "meta.json"):
        if cand and Path(cand).exists():
            return Path(cand)
    return None


def _read_meta(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _columns(conn, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def candidate_replays(conn, event_key: str) -> dict:
    """{match_key: [replay rows newest first]} for complete replays."""
    conn.row_factory = sqlite3.Row
    extra = ", source_video_path" if "source_video_path" in _columns(conn, "replays") else ""
    rows = conn.execute(
        f"SELECT id, match_key, created_at, meta_path{extra} FROM replays "
        "WHERE event_key = ? AND status = 'complete' AND match_key IS NOT NULL "
        "AND match_key != '' ORDER BY created_at DESC", (event_key,)).fetchall()
    out: dict = defaultdict(list)
    for r in rows:
        out[r["match_key"]].append(dict(r))
    return out


def _is_full_match(meta: dict) -> bool:
    """A replay that processed teleop (not an auto-only ground-truth / A/B run)."""
    summary = meta.get("summary") or {}
    if (summary.get("config") or {}).get("auto_period_only"):
        return False
    return any(p.get("label") == "teleop" for p in summary.get("periods") or [])


def pick_replay(rows: list) -> tuple:
    """(row, meta, legacy) for the best replay of one match, or (None, None, None).

    Rank, newest first within a rank: full match with window labels > full
    match (legacy labels) > auto-only with window labels > auto-only. Stops
    reading meta.json at the first top-rank hit (rows are newest first)."""
    best, best_rank = None, -1
    for row in rows:
        path = _meta_path(row)
        meta = _read_meta(path) if path else None
        if not meta:
            continue
        wl = bool((meta.get("summary") or {}).get("window_labels"))
        rank = 2 * _is_full_match(meta) + wl
        if rank > best_rank:
            best, best_rank = (row, meta, not wl), rank
            if rank == 3:
                break
    return best or (None, None, None)


def match_lineup(conn, match_key: str) -> dict:
    """TBA lineup + hub auto totals from the matches tables (empty if unknown)."""
    conn.row_factory = sqlite3.Row
    extra = ", tba_video_key" if "tba_video_key" in _columns(conn, "matches") else ""
    m = conn.execute("SELECT id, comp_level, match_number, set_number, tba_red_hub_auto, "
                     f"tba_blue_hub_auto{extra} FROM matches WHERE tba_match_key = ?",
                     (match_key,)).fetchone()
    if not m:
        return {}
    alliances = {"red": [None, None, None], "blue": [None, None, None]}
    for r in conn.execute("SELECT alliance, position, team_number FROM match_robots "
                          "WHERE match_id = ?", (m["id"],)):
        try:
            alliances[r["alliance"]][int(r["position"]) - 1] = int(r["team_number"])
        except (KeyError, ValueError, TypeError, IndexError):
            pass
    return {"comp_level": m["comp_level"], "match_number": m["match_number"],
            "set_number": m["set_number"] or 1, "alliances": alliances,
            "hub_auto": {"red": m["tba_red_hub_auto"], "blue": m["tba_blue_hub_auto"]},
            "video_key": m["tba_video_key"] if extra else None}


def _team_int(v) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _conf(rec, key: str) -> Optional[float]:
    """A finite float confidence ``rec[key]`` (replay robot record or auto-path
    sample), else None — old replays lack the key."""
    v = rec.get(key) if isinstance(rec, dict) else None
    try:
        v = float(v) if v is not None else None
    except (TypeError, ValueError):
        return None
    return v if v is not None and math.isfinite(v) else None


def _slot_alliance(slot) -> str:
    """'R2' -> 'red', 'B1' -> 'blue' (the tracker's slot naming)."""
    return "red" if str(slot)[:1].upper() == "R" else "blue"


def build_match(event_key: str, match_key: str, replay: dict, meta: dict, legacy: bool,
                lineup: dict, year: int) -> tuple:
    """(MatchData, None) or (None, skip_reason)."""
    summary = meta.get("summary") or {}
    clock = MatchClock(summary.get("periods") or [])
    if not clock.ok:
        return None, "no match clock (summary.periods)"
    frames = meta.get("frames") or []
    if len(frames) < 2:
        return None, "no frames"
    fps = clock.frames_per_s()
    steps = [b["frame_num"] - a["frame_num"] for a, b in zip(frames, frames[1:])
             if b["frame_num"] > a["frame_num"]]
    dt = (median(steps) / fps) if steps and fps > 0 else 0.2

    level, set_no, num = parse_match_key(match_key)
    alliances = lineup.get("alliances") or {"red": [None] * 3, "blue": [None] * 3}
    roster = {t: a for a in ("red", "blue") for t in alliances.get(a, []) if t is not None}
    md = MatchData(
        event_key=event_key, match_key=match_key,
        comp_level=lineup.get("comp_level") or level,
        match_number=int(lineup.get("match_number") or num),
        set_number=int(lineup.get("set_number") or set_no), year=year,
        replay_id=str(replay["id"]), replay_created_at=replay.get("created_at"),
        legacy_labels=bool(legacy), alliances=alliances,
        hub_auto=lineup.get("hub_auto") or {"red": None, "blue": None},
        frame_period_s=float(dt),
        labelled_s={"auto": 0.0, "teleop": 0.0}, tracked_s={"auto": 0.0, "teleop": 0.0},
        periods=list(summary.get("periods") or []),
        video_path=replay.get("source_video_path"), youtube_key=lineup.get("video_key"),
        unidentified_s={"auto": 0.0, "teleop": 0.0}, cameras=match_cameras(summary))

    def team_match(team: int, alliance: str) -> TeamMatch:
        tm = md.teams.get(team)
        if tm is None:
            _, station = md.station_of(team)
            tm = md.teams[team] = TeamMatch(team=team, alliance=alliance, station=station)
        return tm

    def sample(fn, at, xy, alliance, confirmed=False, slot=None, rec=None) -> Sample:
        period, t, remaining = at
        ax, ay = to_alliance(xy[0], xy[1], alliance, year)
        return Sample(frame_num=int(fn), t_match=t, period=period, remaining=remaining,
                      x=float(xy[0]), y=float(xy[1]), ax=ax, ay=ay, dt=dt,
                      confirmed=bool(confirmed), slot=slot, alliance=alliance,
                      det_conf=_conf(rec, "det_conf"),
                      tracker_prob=_conf(rec, "tracker_prob"))

    slot_auto_xy: dict = defaultdict(list)    # slot -> [(frame_num, xy, record)] in auto
    slot_auto_labels: dict = defaultdict(dict)  # slot -> {frame_num: team} in auto
    off_roster = dups = 0
    for fr in frames:
        at = clock.at(int(fr.get("frame_num", -1)))
        if at is None:
            continue
        period = at[0]
        seen: dict = {}
        labels: list = []
        for rb in fr.get("robots") or []:
            xy = rb.get("field_pos")
            if not xy or len(xy) < 2:
                continue
            md.tracked_s[period] += dt
            slot = rb.get("slot")
            if period == "auto" and slot:
                slot_auto_xy[slot].append((int(fr["frame_num"]), xy, rb))
            team = _team_int(rb.get("team_number"))
            if team is None:
                if slot:
                    alliance = rb.get("alliance") or _slot_alliance(slot)
                    md.unidentified.setdefault(slot, []).append(
                        sample(fr["frame_num"], at, xy, alliance, False, slot, rb))
                    md.unidentified_s[period] += dt
                continue
            if roster and team not in roster:
                off_roster += 1
                continue
            if slot:
                labels.append((slot, team))
            alliance = roster.get(team) or rb.get("alliance") or "blue"
            if period == "auto" and slot:
                slot_auto_labels[slot][int(fr["frame_num"])] = team
            prev = seen.get(team)
            if prev is not None:
                dups += 1
                if prev.get("confirmed") or not rb.get("confirmed"):
                    continue
            seen[team] = rb
        for team, rb in seen.items():
            alliance = roster.get(team) or rb.get("alliance") or "blue"
            team_match(team, alliance).samples.append(
                sample(fr["frame_num"], at, rb["field_pos"], alliance,
                       rb.get("confirmed"), rb.get("slot"), rb))
            md.labelled_s[period] += dt
        if labels:
            md.frame_labels[int(fr["frame_num"])] = tuple(labels)

    _attach_auto_paths(md, summary.get("autonomous_paths") or {}, slot_auto_labels,
                       slot_auto_xy, clock, roster, team_match, sample)
    # An auto slot span is attributed whole to its team (_slot_spans hands the
    # unlabelled frames between label runs to the nearer run), so those frames
    # are already in that team's auto path: not unidentified.
    claimed = {(s.frame_num, s.slot) for tm in md.teams.values()
               if tm.auto_source == "autonomous_paths" for s in tm.auto_path}
    for slot in list(md.unidentified):
        pts = [s for s in md.unidentified[slot] if (s.frame_num, slot) not in claimed]
        for s in md.unidentified[slot]:
            if (s.frame_num, slot) in claimed:
                md.unidentified_s[s.period] -= s.dt
        if pts:
            md.unidentified[slot] = sorted(pts, key=lambda s: (s.t_match, s.frame_num))
        else:
            del md.unidentified[slot]
    md.off_roster_samples, md.duplicate_label_samples = off_roster, dups
    return md, None


AUTO_GAP_S = 1.0       # a slot unseen this long was re-seeded, maybe on another robot
MIN_LABEL_RUN = 3       # shorter label runs inside one track are treated as misreads
OVERLAP_TOL_S = 0.4     # two pieces of one team may overlap this much in time


def _slot_spans(presence: list) -> list:
    """Split one slot's auto track into single-robot time spans.

    A slot is a tracker *seat*, not a robot: after a track is lost the slot can
    be re-seeded on a different robot (2026casnd qm14: R3 = 3128 for 2 s, then
    2839 for the rest of auto). ``presence`` = time-sorted [(t_match, team or
    None)], one entry per frame the slot was on the field. The track is cut
    where the slot vanished for > AUTO_GAP_S and again between label runs of
    different teams (unlabelled frames go to the nearer run; runs shorter than
    MIN_LABEL_RUN are misreads). Returns [(team, t_lo, t_hi, Counter of labels
    in the span)]; spans with no label are dropped (nobody to attribute them to).
    """
    segs: list = []
    for p in presence:
        if segs and p[0] - segs[-1][-1][0] <= AUTO_GAP_S:
            segs[-1].append(p)
        else:
            segs.append([p])
    spans = []
    for seg in segs:
        runs: list = []                      # [team, first_i, last_i, n]
        for i, (_, team) in enumerate(seg):
            if team is None:
                continue
            if runs and runs[-1][0] == team:
                runs[-1][2], runs[-1][3] = i, runs[-1][3] + 1
            else:
                runs.append([team, i, i, 1])
        strong: list = []
        for r in ([r for r in runs if r[3] >= MIN_LABEL_RUN] or runs):
            if strong and strong[-1][0] == r[0]:
                strong[-1][2], strong[-1][3] = r[2], strong[-1][3] + r[3]
            else:
                strong.append(list(r))
        cuts = [0] + [(a[2] + 1 + b[1]) // 2 for a, b in zip(strong, strong[1:])] + [len(seg)]
        for r, lo, hi in zip(strong, cuts, cuts[1:]):
            votes = Counter(team for _, team in seg[lo:hi] if team is not None)
            spans.append((r[0], seg[lo][0], seg[hi - 1][0], votes))
    return spans


def _attach_auto_paths(md, paths, slot_labels, slot_auto_xy, clock, roster, team_match,
                       sample) -> None:
    # The pipeline's per-slot path starts at the clock's auto start, which can
    # trail the real start (clock.py); the slot's earlier frames (the
    # processing lead) are prepended. Each slot track is split into
    # single-robot time spans (_slot_spans, from the slot's per-frame presence
    # and labels, not from the stored path, which skips coasting samples) and
    # every span's path points go to that span's team. So a robot whose track
    # broke and re-seeded on another slot keeps both halves, and a slot re-used
    # for another robot does not leak into it.
    by_team: dict = defaultdict(list)       # team -> [(votes, slot, points, Counter)]
    for slot, path in paths.items():
        first = min((int(p.get("frame_num", 1 << 30)) for p in path), default=1 << 30)
        pts = [(fn, xy, clock.at(fn), rec)
               for fn, xy, rec in slot_auto_xy.get(slot, []) if fn < first]
        pts += [(int(p["frame_num"]), p.get("field_pos"), clock.at(int(p.get("frame_num", -1))), p)
                for p in path if p.get("field_pos") and "frame_num" in p]
        pts = sorted((p for p in pts if p[1] and p[2] and p[2][0] == "auto"),
                     key=lambda p: p[0])
        labels = slot_labels.get(slot, {})
        presence = sorted((at[1], labels.get(fn)) for fn, at in
                          ((fn, clock.at(fn)) for fn, _xy, _rec in slot_auto_xy.get(slot, []))
                          if at and at[0] == "auto")
        for team, lo, hi, votes in _slot_spans(presence):
            piece = [p for p in pts if lo <= p[2][1] <= hi]
            if piece:
                by_team[team].append((votes[team], slot, piece, votes))
    for team, cands in by_team.items():
        kept: list = []
        for c in sorted(cands, key=lambda c: (-c[0], -len(c[2]))):
            t0, t1 = c[2][0][2][1], c[2][-1][2][1]
            if all(t1 <= k[2][0][2][1] + OVERLAP_TOL_S or t0 >= k[2][-1][2][1] - OVERLAP_TOL_S
                   for k in kept):
                kept.append(c)        # a simultaneous duplicate claim keeps the stronger
        kept.sort(key=lambda c: c[2][0][2][1])
        slot0 = kept[0][1]
        alliance = roster.get(team) or ("red" if str(slot0).startswith("R") else "blue")
        tm = team_match(team, alliance)
        tm.auto_path = [sample(fn, at, xy, alliance, slot=slot, rec=rec)
                        for _, slot, piece, _ in kept for fn, xy, at, rec in piece]
        tm.auto_slot = "+".join(dict.fromkeys(c[1] for c in kept))
        votes = sum((c[3] for c in kept), Counter())
        total = sum(votes.values()) or 1
        runner = max((n for t, n in votes.items() if t != team), default=0)
        tm.auto_label_share = round(votes[team] / total, 3)
        tm.auto_runner_up_share = round(runner / total, 3)
        tm.auto_source = "autonomous_paths"
    for tm in md.teams.values():
        if not tm.auto_path:
            auto = [s for s in tm.samples if s.period == "auto"]
            if auto:
                tm.auto_path, tm.auto_source = auto, "frames"


def load_event(event_key: str, db_path=None) -> tuple:
    """(matches: list[MatchData], skipped: list[{match_key, reason}])."""
    year = event_season_year(event_key)
    conn = sqlite3.connect(str(db_path or default_db_path()))
    cal_versions: dict = {}           # main-camera calibration versions, read once per event
    try:
        matches, skipped = [], []
        for match_key, rows in sorted(candidate_replays(conn, event_key).items()):
            replay, meta, legacy = pick_replay(rows)
            if replay is None:
                skipped.append({"match_key": match_key, "reason": "no readable meta.json"})
                continue
            md, why = build_match(event_key, match_key, replay, meta, legacy,
                                  match_lineup(conn, match_key), year)
            if md is None:
                skipped.append({"match_key": match_key, "replay_id": replay["id"], "reason": why})
            else:
                # Provenance for the export: the replay dir (draw log, read
                # lazily there) and the identity segments (one indexed query).
                mp = _meta_path(replay)
                md.replay_dir = str(mp.parent) if mp else None
                md.identity_segments = identity_segments(conn, md.replay_id)
                md.floor_fuel = _load_floor_fuel_sidecar(mp.parent) if mp else None
                from web.scouting import shooter_stream
                ball_px_at = shooter_stream.ball_px_from_calibration(
                    _main_calibration(event_key, meta, cal_versions))
                md.fuel_attribution = _load_fuel_attribution(
                    event_key, match_key, mp.parent if mp else None, md.floor_fuel,
                    ball_px_at=ball_px_at,
                )
                md.robot_height = _load_robot_height(event_key, match_key, year)
                md.announcer = _load_announcer(event_key, match_key)
                matches.append(md)
        attach_floor_fuel(event_key, matches)
        return matches, skipped
    finally:
        conn.close()


def _floor_fuel_path(replay_dir: Path) -> Optional[Path]:
    for name in ("floor_fuel.json.gz", "floor_fuel.json"):
        cand = replay_dir / name
        if cand.is_file():
            return cand
    return None


def _fuel_attr_path(event_key: str, match_key: str) -> Optional[Path]:
    cand = FUEL_ATTR_DIR / str(event_key) / "matches" / f"{match_key}.json"
    return cand if cand.is_file() else None


def _strip_heavy_ball_events(doc: dict, ball_px_at=None, obs_events=None) -> dict:
    """Keep shooting/passing summary, volleys, and point_attribution without bulky per-ball arrays.

    What the metrics need from the per-ball ``events`` is derived first: the
    best 1 s and 0.25 s launch windows per robot (``peak_windows_by_robot``,
    ``burst_windows_by_robot``) and, given ``ball_px_at`` (shooter_stream), the
    launch-stream widths (``stream_width_by_robot``) and side-by-side counts
    (``side_by_side_by_robot``). Both need the raw ball tracks (``obs``); when
    this doc's events carry none, ``obs_events`` (the same match's other
    source) is used for them only."""
    out = {
        k: doc[k]
        for k in ("point_attribution", "volleys", "tba_hub_scores", "alliances", "field_dims_m")
        if k in doc
    }
    bt = doc.get("ball_tracking")
    if isinstance(bt, dict):
        out["ball_tracking"] = {
            k: v for k, v in bt.items() if k not in ("events", "air_samples")
        }
        if bt.get("events") and "peak_windows_by_robot" not in bt:
            from web.scouting import fire_rate     # the per-ball list goes, its best 1 s windows stay
            out["ball_tracking"]["peak_windows_by_robot"] = fire_rate.peak_windows_by_robot(bt["events"])
            out["ball_tracking"]["peak_window_s"] = fire_rate.PEAK_WINDOW_S
        if bt.get("events") and "burst_windows_by_robot" not in bt:
            from web.scouting import fire_rate
            out["ball_tracking"]["burst_windows_by_robot"] = fire_rate.peak_windows_by_robot(
                bt["events"], window_s=fire_rate.BURST_WINDOW_S)
            out["ball_tracking"]["burst_window_s"] = fire_rate.BURST_WINDOW_S
        if ball_px_at is not None and "stream_width_by_robot" not in bt:
            from web.scouting import shooter_stream
            src = bt.get("events") if shooter_stream.has_obs(bt.get("events")) else obs_events
            if shooter_stream.has_obs(src):
                out["ball_tracking"]["stream_width_by_robot"] = \
                    shooter_stream.stream_widths_by_robot(src, ball_px_at)
        if ball_px_at is not None and "side_by_side_by_robot" not in bt:
            from web.scouting import shooter_stream
            src = bt.get("events") if shooter_stream.has_obs(bt.get("events")) else obs_events
            if shooter_stream.has_obs(src):
                out["ball_tracking"]["side_by_side_by_robot"] = \
                    shooter_stream.side_by_side_by_robot(src, ball_px_at)
    return out


def _events_of(doc) -> list:
    bt = doc.get("ball_tracking") if isinstance(doc, dict) else None
    return (bt.get("events") or []) if isinstance(bt, dict) else []


def _load_fuel_attribution(
    event_key: str,
    match_key: str,
    replay_dir: Optional[Path],
    floor_fuel: Optional[dict],
    ball_px_at=None,
) -> Optional[dict]:
    """Load shooting/passing & point attribution for one match.

    Prefers the newest source between ``floor_fuel.json.gz`` (when it carries
    ``point_attribution`` or ``volleys``) and
    ``data/fuel_attribution/{event_key}/matches/{match_key}.json``.

    Some attribution docs' ball events lack the raw tracks (``obs``) that the
    other source for the match has: then the other source's events feed the
    stream widths (only looked up when ``ball_px_at`` is given). The compact
    floor-fuel form keeps ``ball_tracking.events`` whole, so the sidecar side
    costs no extra read.
    """
    from web.scouting import shooter_stream
    ff_has = isinstance(floor_fuel, dict) and bool(
        floor_fuel.get("point_attribution") or floor_fuel.get("volleys")
    )
    ff_p = _floor_fuel_path(replay_dir) if replay_dir is not None else None
    fa_p = _fuel_attr_path(event_key, match_key)

    use_fa = False
    if fa_p is not None:
        if not ff_has:
            use_fa = True
        elif ff_p is not None:
            try:
                use_fa = fa_p.stat().st_mtime >= ff_p.stat().st_mtime
            except OSError:
                use_fa = True

    if use_fa and fa_p is not None:
        try:
            doc = json.loads(fa_p.read_text())
            if isinstance(doc, dict) and (doc.get("point_attribution") or doc.get("volleys")):
                obs_events = None
                if ball_px_at is not None and not shooter_stream.has_obs(_events_of(doc)):
                    obs_events = _events_of(floor_fuel)
                return _strip_heavy_ball_events(doc, ball_px_at, obs_events)
        except (OSError, ValueError):
            pass

    if ff_has and floor_fuel is not None:
        obs_events = None
        if (ball_px_at is not None and fa_p is not None
                and not shooter_stream.has_obs(_events_of(floor_fuel))):
            try:
                obs_events = _events_of(json.loads(fa_p.read_text()))
            except (OSError, ValueError):
                obs_events = None
        return _strip_heavy_ball_events(floor_fuel, ball_px_at, obs_events)
    return None


def _main_calibration(event_key: str, meta: dict, cache: dict):
    """The main-camera CameraCalibration the replay was made with
    (summary.calibration_version), or None. ``cache`` holds the event's
    version list across matches."""
    vid = (meta.get("summary") or {}).get("calibration_version")
    if not vid:
        return None
    if "versions" not in cache:
        try:
            from web.field import store
            cache["versions"] = {v.get("version_id"): v.get("calibration")
                                 for v in store.load_versions(event_key, "main",
                                                              include_rejected=True)}
        except Exception:
            cache["versions"] = {}
    return cache["versions"].get(vid)


def _load_robot_height(event_key: str, match_key: str, year: int) -> Optional[dict]:
    """{team: [height_m, ...]} from the robot-height sidecar, or None."""
    from web.scouting import field_rules, robot_height
    rules = field_rules.auto_rules(year)
    if rules is None:
        return None
    doc = robot_height.load_sidecar(event_key, match_key)
    if doc is None:
        return None
    return robot_height.team_heights(doc, rules, rules.field_m)


def _load_announcer(event_key: str, match_key: str) -> Optional[dict]:
    """The announcer sidecar doc (web/announcer.py), or None."""
    try:
        from web.announcer import load_doc
        return load_doc(event_key, match_key)
    except Exception:
        return None


def _announcer_mtime(event_key: str, match_key: str) -> float:
    try:
        from web.announcer import doc_path
        p = doc_path(event_key, match_key)
        return p.stat().st_mtime if p.is_file() else 0.0
    except Exception:       # a key that is not a plain key has no sidecar
        return 0.0


def _load_floor_fuel_sidecar(replay_dir: Path) -> Optional[dict]:
    p = _floor_fuel_path(replay_dir)
    if p is None:
        return None
    try:
        from web.scouting import floor_fuel_store     # compact + disk-cached form
        return floor_fuel_store.load_compact(p)
    except Exception:
        return None


def source_fingerprint(event_key: str, db_path=None) -> tuple:
    """Cheap cache key: the set of complete replays (+ their meta, floor_fuel, fuel_attribution,
    robot-height & announcer sidecar mtimes) and the floor-fuel back-fill docs."""
    from web.scouting import robot_height
    conn = sqlite3.connect(str(db_path or default_db_path()))
    try:
        out = []
        for match_key, rows in sorted(candidate_replays(conn, event_key).items()):
            fa = _fuel_attr_path(event_key, match_key)
            fa_m = fa.stat().st_mtime if fa else 0.0
            try:
                rh = robot_height.sidecar_path(event_key, match_key)
                rh_m = rh.stat().st_mtime if rh.is_file() else 0.0
            except ValueError:      # a key that is not a plain key has no sidecar
                rh_m = 0.0
            an_m = _announcer_mtime(event_key, match_key)
            for r in rows:
                p = _meta_path(r)
                ff = _floor_fuel_path(p.parent) if p else None
                out.append((r["id"], p.stat().st_mtime if p else 0.0,
                            ff.stat().st_mtime if ff else 0.0, fa_m, rh_m, an_m))
        from web.scouting import floor_fuel_store
        return tuple(out) + floor_fuel_store.backfill_fingerprint(event_key)
    finally:
        conn.close()


# ----------------------------------------------------------------- floor-fuel back-fill
# Matches without a replay sidecar fall back to the batch back-fill
# (data/floor_fuel/<event>/<match>.json.gz, floor_fuel_store.resolve), and
# every match records the doc it uses (MatchData.floor_fuel_path, read by the
# fuel playback endpoint).
def attach_floor_fuel(event_key: str, matches: list) -> None:
    """Resolve + load (compact) each match's floor-fuel doc; missing compact
    caches are built in parallel first."""
    from web.scouting import floor_fuel_store
    for md in matches:
        p = floor_fuel_store.resolve(md.replay_dir, event_key, md.match_key)
        md.floor_fuel_path = str(p) if p else None
    floor_fuel_store.prebuild(md.floor_fuel_path for md in matches
                              if md.floor_fuel is None and md.floor_fuel_path)
    for md in matches:
        if md.floor_fuel is None and md.floor_fuel_path:
            md.floor_fuel = floor_fuel_store.load_compact(md.floor_fuel_path)
