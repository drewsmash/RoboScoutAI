"""Announcer notes metric (web/scouting/metrics/announcer.py) on synthetic matches,
and the loader putting the announcer sidecar on MatchData."""
from __future__ import annotations

import json
import sqlite3

import pytest

from web import announcer as ann
from web.scouting import loader, registry, timeline
from web.scouting.metrics import announcer as metric_mod
from web.scouting.metrics.announcer import Announcer
from web.scouting.model import MatchData

FPS = 30.0
# auto: countdown 20 -> 0 over frames 300..900 (start 1 s lead -> true start 270);
# teleop: 140 -> 0 over frames 1020..5220 (true start 990).
PERIODS = [
    {"label": "auto", "start_frame": 300, "end_frame": 900, "start_seconds": 20, "end_seconds": 0},
    {"label": "teleop", "start_frame": 1020, "end_frame": 5220, "start_seconds": 140,
     "end_seconds": 0},
]
RED, BLUE = [254, 1678, 6369], [166, 5907, 2102]


def _ev(t0, team, etype, quote="said something", matched=True):
    return {"t0": t0, "t1": t0 + 2.0, "team": str(team), "alliance": "red", "type": etype,
            "quote": quote, "matched": matched}


def _doc(match_key, events, teams=RED + BLUE):
    roster = {str(t): {"alliance": "red" if t in RED else "blue", "nickname": None,
                       "aliases": []} for t in teams}
    return {"version": ann.SCHEMA_VERSION, "event_key": "2026tst", "match_key": match_key,
            "time_base": "video_s", "roster": roster, "words": [], "events": events}


def _md(num, events=None, *, level="qm", set_number=1, periods=PERIODS, youtube_key="yt8",
        doc=True):
    key = f"2026tst_{level}{num}" if level == "qm" else f"2026tst_{level}{set_number}m{num}"
    return MatchData(event_key="2026tst", match_key=key, comp_level=level, match_number=num,
                     set_number=set_number, year=2026, replay_id=f"r{num}",
                     replay_created_at=None, legacy_labels=False,
                     alliances={"red": list(RED), "blue": list(BLUE)},
                     hub_auto={"red": 0, "blue": 0}, frame_period_s=0.2,
                     periods=list(periods), video_path=None, youtube_key=youtube_key,
                     announcer=_doc(key, events or []) if doc else None)


def _run(matches, **params):
    return Announcer().compute(matches, {**Announcer.default_params, **params})


@pytest.fixture(autouse=True)
def _no_ffprobe(monkeypatch):
    """No real video files here: fps comes from the clock unless a test says otherwise."""
    monkeypatch.setattr(timeline, "video_info", lambda path: None)


def test_counts_per_type_issues_and_matches_with_issue():
    m1 = _md(1, [_ev(40.0, 254, "stuck"), _ev(60.0, 254, "stuck"), _ev(70.0, 254, "dead"),
                 _ev(80.0, 166, "broken"), _ev(90.0, 254, "defense_played"),
                 _ev(95.0, 1678, "defended"), _ev(99.0, 5907, "penalty"),
                 _ev(100.0, 2102, "other"), _ev(101.0, 6369, "tipped")])
    m2 = _md(2, [_ev(50.0, 254, "broken"), _ev(55.0, 166, "defense_played")])
    out = _run([m1, m2])
    t = out["teams"]
    a = t["254"]
    assert (a["stuck"], a["dead"], a["broken"], a["defense_played"]) == (2, 1, 1, 1)
    assert a["issues"] == 4 and a["n_mentions"] == 5 and a["matches_with_issue"] == 2
    assert (a["rank"], a["low_data"], a["team_number"]) == (None, False, 254)
    assert (t["166"]["broken"], t["166"]["defense_played"], t["166"]["issues"]) == (1, 1, 1)
    assert t["166"]["matches_with_issue"] == 1
    assert (t["1678"]["defended"], t["1678"]["issues"]) == (1, 0)
    assert (t["5907"]["penalty"], t["2102"]["other"], t["6369"]["tipped"]) == (1, 1, 1)
    assert set(a) >= set(ann.EVENT_TYPES)
    es = out["event_summary"]
    assert es == {"n_matches": 2, "n_matches_heard": 2, "n_events": 11,
                  "by_type": {"dead": 1, "stuck": 2, "broken": 2, "tipped": 1,
                              "defense_played": 2, "defended": 1, "penalty": 1, "other": 1}}
    # most issues first (the table's tie order)
    assert list(t)[0] == "254"
    assert "hint, not ground truth" in out["legend"]


def test_unmatched_left_out_by_default_and_included_with_the_param():
    m = _md(1, [_ev(40.0, 254, "stuck"), _ev(60.0, 254, "dead", matched=False)])
    a = _run([m])["teams"]["254"]
    assert (a["stuck"], a["dead"], a["issues"]) == (1, 0, 1)
    assert [n["type"] for n in a["notes"]] == ["stuck"]
    a = _run([m], include_unmatched=True)["teams"]["254"]
    assert (a["dead"], a["issues"], a["n_mentions"]) == (1, 2, 2)
    assert [(n["type"], n["matched"]) for n in a["notes"]] == [("stuck", True), ("dead", False)]
    # registry merges a query-string style override
    p = registry.merged_params(registry.get_metric("announcer"), {"include_unmatched": "1"})
    assert p == {"include_unmatched": True}


def test_match_time_and_period_from_the_clock():
    # video s -> frame at 30 fps; auto true start = frame 270 (9.0 s)
    m = _md(1, [_ev(5.0, 254, "dead"),          # frame 150: before auto
                _ev(19.0, 254, "stuck"),        # frame 570: auto, 10 s in
                _ev(31.5, 254, "broken"),       # frame 945: the auto -> teleop pause
                _ev(60.0, 254, "tipped"),       # frame 1800: teleop, 27 s in -> T+47
                _ev(200.0, 254, "other")])      # frame 6000: after teleop
    notes = _run([m])["teams"]["254"]["notes"]
    assert [(n["period"], n["t_match"]) for n in notes] == [
        ("pre", None), ("auto", 10.0), ("between", None), ("teleop", 47.0), ("post", None)]
    assert [n["t_video"] for n in notes] == [5.0, 19.0, 31.5, 60.0, 200.0]


def test_video_fps_is_preferred_over_the_clock_rate(monkeypatch):
    # the clock scan says 30 frames/s; the file runs at 60, frame numbers follow the file
    monkeypatch.setattr(timeline, "video_info", lambda path: {"fps": 60.0})
    m = _md(1, [_ev(9.5, 254, "dead")])        # 9.5 s * 60 = frame 570 -> auto, 10 s in
    m.video_path = "/videos/qm1.mp4"
    (n,) = _run([m])["teams"]["254"]["notes"]
    assert (n["period"], n["t_match"]) == ("auto", 10.0)


def test_no_clock_gives_no_match_time():
    m = _md(1, [_ev(40.0, 254, "stuck")], periods=[])
    (n,) = _run([m])["teams"]["254"]["notes"]
    assert (n["period"], n["t_match"], n["t_video"]) == (None, None, 40.0)


def test_teams_without_notes_listed_and_matches_without_a_doc_not_counted():
    m1 = _md(1, [_ev(40.0, 254, "stuck")])
    m2 = _md(2, [], doc=True)                  # transcribed, nothing said
    m3 = _md(3, doc=False)                     # never transcribed
    out = _run([m1, m2, m3])
    t = out["teams"]
    assert set(t) == {str(x) for x in RED + BLUE}
    z = t["2102"]
    assert (z["n_counted"], z["n_matches"], z["issues"], z["n_mentions"], z["notes"]) == \
        (2, 3, 0, 0, [])
    assert (t["254"]["n_counted"], t["254"]["n_matches"]) == (2, 3)
    assert out["event_summary"]["n_matches"] == 3 and out["event_summary"]["n_matches_heard"] == 2


def test_no_docs_at_all_gives_no_teams():
    out = _run([_md(1, doc=False)])
    assert out["teams"] == {} and out["event_summary"]["n_matches_heard"] == 0


def test_notes_sorted_by_match_order_then_time_with_youtube_links():
    f1 = _md(1, [_ev(30.0, 254, "dead")], level="f", set_number=1, youtube_key="ytF")
    q9 = _md(9, [_ev(80.0, 254, "stuck"), _ev(20.5, 254, "broken")], youtube_key=None)
    q10 = _md(10, [_ev(10.0, 254, "tipped")], youtube_key="yt10")
    notes = _run([f1, q10, q9])["teams"]["254"]["notes"]
    assert [(n["match_key"], n["type"]) for n in notes] == [
        ("2026tst_qm9", "broken"), ("2026tst_qm9", "stuck"), ("2026tst_qm10", "tipped"),
        ("2026tst_f1m1", "dead")]
    assert [n["youtube_url"] for n in notes] == [
        None, None, "https://www.youtube.com/watch?v=yt10&t=5s",
        "https://www.youtube.com/watch?v=ytF&t=25s"]
    n = notes[-1]
    assert (n["comp_level"], n["set_number"], n["match_number"], n["quote"]) == \
        ("f", 1, 1, "said something")


def test_registered_for_every_season():
    m = registry.get_metric("announcer")
    assert isinstance(m, Announcer) and m.years is None
    assert m in registry.available_metrics(2026) and m in registry.available_metrics(2025)
    assert metric_mod.ISSUE_TYPES == ("dead", "stuck", "broken", "tipped")


# ----------------------------------------------------------------- loader
def _db(tmp_path, meta_path):
    db = tmp_path / "scout.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE replays (id TEXT, event_key TEXT, match_key TEXT, created_at TEXT,
                              status TEXT, meta_path TEXT, source_video_path TEXT);
        CREATE TABLE matches (id INTEGER PRIMARY KEY, tba_match_key TEXT, comp_level TEXT,
                              match_number INTEGER, set_number INTEGER, tba_red_hub_auto INTEGER,
                              tba_blue_hub_auto INTEGER, tba_video_key TEXT);
        CREATE TABLE match_robots (match_id INTEGER, alliance TEXT, position INTEGER,
                                   team_number INTEGER);
    """)
    conn.execute("INSERT INTO replays VALUES ('job1', '2026tst', '2026tst_qm1', "
                 "'2026-12-10T10:00:00', 'complete', ?, NULL)", (str(meta_path),))
    conn.execute("INSERT INTO matches VALUES (1, '2026tst_qm1', 'qm', 1, 1, 0, 0, 'ytq1')")
    for alliance, teams in (("red", RED), ("blue", BLUE)):
        for i, t in enumerate(teams):
            conn.execute("INSERT INTO match_robots VALUES (1, ?, ?, ?)", (alliance, i + 1, t))
    conn.commit()
    conn.close()
    return db


def test_loader_puts_the_sidecar_on_match_data_and_in_the_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNOUNCER_DATA_DIR", str(tmp_path / "announcer"))
    rdir = tmp_path / "replay"
    rdir.mkdir()
    frames = [{"frame_num": fn, "robots": [{"slot": "R1", "team_number": 254,
                                            "field_pos": [3.0, 4.0]}]}
              for fn in range(300, 900, 30)]
    meta = rdir / "meta.json"
    meta.write_text(json.dumps({"summary": {"periods": PERIODS}, "frames": frames}))
    db = _db(tmp_path, meta)

    matches, skipped = loader.load_event("2026tst", db)
    assert not skipped and len(matches) == 1 and matches[0].announcer is None
    fp0 = loader.source_fingerprint("2026tst", db)

    ann.save_doc(_doc("2026tst_qm1", [_ev(40.0, 254, "stuck")]))
    assert loader.source_fingerprint("2026tst", db) != fp0    # a back-fill shows up
    (md,), _ = loader.load_event("2026tst", db)
    assert md.announcer["match_key"] == "2026tst_qm1"
    assert md.announcer["events"][0]["type"] == "stuck"

    # an unreadable doc is no doc
    ann.doc_path("2026tst", "2026tst_qm1").write_text("{not json")
    (md,), _ = loader.load_event("2026tst", db)
    assert md.announcer is None


def test_youtube_link_leads_the_note_and_clamps_at_zero():
    md = _md(3, [_ev(3.0, 254, "dead"), _ev(5.9, 254, "stuck")], youtube_key="ytZ")
    notes = _run([md])["teams"]["254"]["notes"]
    assert [n["youtube_url"] for n in notes] == [
        "https://www.youtube.com/watch?v=ytZ&t=0s", "https://www.youtube.com/watch?v=ytZ&t=0s"]
