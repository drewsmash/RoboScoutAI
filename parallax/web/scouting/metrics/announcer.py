"""Announcer notes: what the webcast commentators said about each team.

The announcer sidecar (``web/announcer.py``, ``data/announcer/{event}/{match}.json``,
``MatchData.announcer``) holds the match's transcript and the per-team events
the judge's Gemma model pulled out of it: dead, stuck, broken, tipped, playing
defense, being defended, penalties, other. Event times are SOURCE-VIDEO
seconds; this metric places each one on the match clock (``clock.py``: frame =
video seconds x the source file's fps, ``timeline.video_info``, else the clock
scan's own frame rate) and lists it per team with a YouTube link.

Only events whose quote was found in the transcript (``matched``) count, unless
``include_unmatched``. Commentary is a hint, not ground truth: the announcer
follows one or two robots at a time, reacts a few seconds late and can be
wrong, so a team with no note may still have had a problem.
"""
from __future__ import annotations

from web.announcer import EVENT_TYPES
from web.scouting import ranking, timeline
from web.scouting.clock import MatchClock
from web.scouting.ranking import r
from web.scouting.registry import Metric, register

VIDEO_LEAD_S = 5  # the announcer reacts a few seconds after the play
ISSUE_TYPES = ("dead", "stuck", "broken", "tipped")


def _match_order(md) -> tuple:
    return (ranking.LEVEL_ORDER.get(md.comp_level, 9), md.set_number, md.match_number,
            md.match_key)


def _video_fps(md, clock: MatchClock):
    """Frames per video second for this match's frame numbers, or None."""
    info = timeline.video_info(md.video_path) if md.video_path else None
    fps = (info or {}).get("fps")
    return fps if fps and fps > 0 else (clock.frames_per_s() or None)


def _place(clock: MatchClock, frame: int) -> tuple:
    """(period, t_match) of a source-video frame. Outside both periods the period
    is "pre" (before the match), "between" (the auto -> teleop pause) or "post"
    (after teleop) and t_match is None."""
    hit = clock.at(frame)
    if hit is not None:
        return hit[0], r(hit[1], 1)
    spans = []
    for label in ("auto", "teleop"):
        p = clock.periods.get(label)
        if p is None:
            continue
        start = (p.true_start_frame if p.true_start_frame is not None
                 else p.start_frame - clock.lead_s * p.frames_per_s)
        spans.append((start, start + p.length_s * p.frames_per_s))
    if not spans:
        return None, None
    if frame < spans[0][0]:
        return "pre", None
    if frame > spans[-1][1]:
        return "post", None
    return "between", None


def _events(doc: dict, include_unmatched: bool = False) -> list:
    """The doc's per-team events that count: a digit team and, unless
    ``include_unmatched``, a quote found in the transcript (``matched``)."""
    return [e for e in doc.get("events") or []
            if isinstance(e, dict) and (e.get("matched") or include_unmatched)
            and str(e.get("team") or "").isdigit()]


def dead_teams(md) -> dict:
    """{team: [quotes]}: the teams of this match's lineup (``ranking.lineup_teams``)
    the announcer said were dead, from matched "dead" notes only, quotes in the order
    they were said. {} without an announcer doc. Feeds the registry's exclude_dead."""
    doc = md.announcer if isinstance(md.announcer, dict) else None
    if doc is None:
        return {}
    lineup = set(ranking.lineup_teams(md))
    out: dict = {}
    for e in sorted(_events(doc), key=lambda e: float(e.get("t0") or 0.0)):
        team = int(e["team"])
        if e.get("type") == "dead" and team in lineup:
            out.setdefault(team, []).append(str(e.get("quote") or ""))
    return out


def _new_team(team: str) -> dict:
    return {"team_number": int(team), "rank": None, "n_counted": 0, "n_matches": 0,
            "low_data": False, **dict.fromkeys(EVENT_TYPES, 0), "issues": 0,
            "n_mentions": 0, "matches_with_issue": 0, "notes": []}


@register
class Announcer(Metric):
    key = "announcer"
    title = "Announcer"
    version = 1
    years = None
    description = ("What the webcast announcer said about each team (dead, stuck, broken, "
                   "tipped, defense, penalties), from the match audio transcript, with match "
                   "time and a link to the moment in the video.")
    default_params = {"include_unmatched": False}

    def compute(self, matches: list, params: dict) -> dict:
        p = {**self.default_params, **params}
        unmatched = bool(p["include_unmatched"])
        ordered = sorted(matches, key=_match_order)
        heard = [md for md in ordered if isinstance(md.announcer, dict)]
        teams: dict = {}
        for md in heard:
            for t in md.announcer.get("roster") or {}:
                if str(t).isdigit():
                    teams.setdefault(str(int(t)), _new_team(str(t)))

        by_type = dict.fromkeys(EVENT_TYPES, 0)
        n_events = 0
        for md in ordered:
            doc = md.announcer if isinstance(md.announcer, dict) else None
            roster = {str(int(t)) for t in (doc or {}).get("roster") or {} if str(t).isdigit()}
            played = {str(t) for t in ranking.lineup_teams(md)} | roster
            for t in played & set(teams):
                teams[t]["n_matches"] += 1
            if doc is None:
                continue
            for t in roster:
                teams[t]["n_counted"] += 1
            events = _events(doc, unmatched)
            if not events:
                continue
            clock = MatchClock(md.periods)
            fps = _video_fps(md, clock) if clock.ok else None
            issue_teams = set()
            for e in sorted(events, key=lambda e: float(e.get("t0") or 0.0)):
                team = str(int(e["team"]))
                row = teams.setdefault(team, _new_team(team))
                etype = e.get("type") if e.get("type") in EVENT_TYPES else "other"
                t0 = float(e.get("t0") or 0.0)
                period, t_match = _place(clock, int(round(t0 * fps))) if fps else (None, None)
                row[etype] += 1
                row["n_mentions"] += 1
                if etype in ISSUE_TYPES:
                    row["issues"] += 1
                    issue_teams.add(team)
                by_type[etype] += 1
                n_events += 1
                row["notes"].append({
                    "match_key": md.match_key, "comp_level": md.comp_level,
                    "set_number": md.set_number, "match_number": md.match_number,
                    "t_video": r(t0, 1), "t_match": t_match, "period": period,
                    "type": etype, "quote": str(e.get("quote") or ""),
                    "matched": bool(e.get("matched")),
                    "youtube_url": (f"https://www.youtube.com/watch?v={md.youtube_key}"
                                    f"&t={max(0, int(t0) - VIDEO_LEAD_S)}s"
                                    if md.youtube_key else None)})
            for t in issue_teams:
                teams[t]["matches_with_issue"] += 1

        # Most issues first, then most notes: the order ties keep in the table.
        out = {k: teams[k] for k in sorted(
            teams, key=lambda k: (-teams[k]["issues"], -teams[k]["n_mentions"], int(k)))}
        return {"teams": out, "score_key": "issues",
                "event_summary": {"n_matches": len(matches), "n_matches_heard": len(heard),
                                  "n_events": n_events, "by_type": by_type},
                "legend": self._legend(unmatched)}

    @staticmethod
    def _legend(unmatched: bool) -> str:
        return (
            "Notes come from the webcast announcer: the match audio is transcribed and a "
            "language model lists what was said about each team (dead or disabled, stuck, a "
            "part broken or falling off, tipped over, playing defense, being defended, "
            "penalties). Commentary is a hint, not ground truth: the announcer covers one or "
            "two robots at a time, reacts a few seconds late and can be wrong, and no note "
            "does not mean nothing happened. Counts are mentions (one incident can be "
            "mentioned twice) from matches with a transcript only; Matches = matches heard / "
            "matches played. "
            + ("Notes whose quote was only loosely found in the transcript are included "
               "(muted). " if unmatched else
               "Notes whose quote was only loosely found in the transcript are left out. ")
            + "Match time is the game clock (T+ seconds since auto start, the pause removed). "
            "The video link jumps to the moment the announcer said it in our copy of the "
            "match video; if the YouTube upload is cut differently the jump is approximate.")
