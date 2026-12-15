"""scripts/label_fill_replay.py: dry run, the atomic write with one-time
backups (meta + segment rows), the segment patch in a real (temporary) SQLite
DB, the refusals, --force from the backups and --render. Everything under
tmp_path; the renderer is stubbed."""
import asyncio
import json

import pytest

import scripts.label_fill_replay as lfr
import web.database as database

RID = "abcd1234-0000-4000-8000-000000000000"
B1 = ["3128", "3128", None, None, "3128", None, None]           # 2-3 bracketed, 5-6 tail


def _meta(summary_extra=None):
    frames = [{"i": i, "t": round(0.1 * i, 4), "frame_num": 300 + 6 * i,
               "robots": [{"slot": "B1", "alliance": "blue", "team_number": B1[i],
                           "confirmed": B1[i] is not None, "field_pos": [3.0, 2.0]}]}
              for i in range(7)]
    return {"summary": {"match_label": "qm8", **(summary_extra or {})}, "frames": frames,
            "events": [{"frame_num": 2, "slot": "B1", "team_number": None, "robot_label": "B1"}]}


SEGS = [{"slot": 0, "slot_label": "B1", "start_frame": 300, "end_frame": 306,
         "team_number": "3128", "confirmed": True, "score": 0.9, "source": "window_digits"},
        {"slot": 0, "slot_label": "B1", "start_frame": 312, "end_frame": 318,
         "team_number": None, "confirmed": False, "score": None, "source": "window_none"},
        {"slot": 0, "slot_label": "B1", "start_frame": 324, "end_frame": 324,
         "team_number": "3128", "confirmed": False, "score": 0.8, "source": "window_lineup"},
        {"slot": 0, "slot_label": "B1", "start_frame": 330, "end_frame": 336,
         "team_number": None, "confirmed": False, "score": None, "source": "window_none"}]


@pytest.fixture()
def replay(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setattr(database, "DB_PATH", db)            # restored after the test
    asyncio.run(database.init_db())
    asyncio.run(database.replace_match_identity_segments(RID, SEGS))
    d = tmp_path / "replays" / RID
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(_meta()))
    rendered = []
    monkeypatch.setattr(lfr, "render", lambda rid: rendered.append(rid) or (0, {"ok": 1}))
    args = ["--replays-dir", str(tmp_path / "replays"), "--db", str(db)]
    return d, args, rendered


def _load(d, name="meta.json"):
    return json.loads((d / name).read_text())


def _segs():
    return [(r["start_frame"], r["end_frame"], r["team_number"], r["source"])
            for r in asyncio.run(database.get_match_identity_segments(RID))]


def test_dry_run_writes_nothing(replay, capsys):
    d, args, _ = replay
    before = (d / "meta.json").read_text()
    assert lfr.main(["--replay", "abcd", "--dry-run", *args]) == 0
    out = capsys.readouterr().out
    assert '"filled_robot_frames": 2' in out and "segments: 4 rows -> 4 (1 filled)" in out
    assert "dry run: nothing written" in out
    assert (d / "meta.json").read_text() == before
    assert not (d / lfr.BACKUP_NAME).exists() and not (d / lfr.SEG_BACKUP_NAME).exists()
    assert _segs()[1] == (312, 318, None, "window_none")


def test_write_backs_up_once_patches_segments_renders_and_then_refuses(replay):
    d, args, rendered = replay
    original = (d / "meta.json").read_text()
    assert lfr.main(["--replay", "abcd", "--render", *args]) == 0
    assert (d / lfr.BACKUP_NAME).read_text() == original
    assert json.loads((d / lfr.SEG_BACKUP_NAME).read_text())[1]["source"] == "window_none"
    assert not list(d.glob("*.tmp"))
    filled = _load(d)
    rows = [f["robots"][0] for f in filled["frames"]]
    assert [r["team_number"] for r in rows] == ["3128"] * 5 + [None, None]
    assert rows[2]["confirmed"] is False and rows[0]["confirmed"] is True
    assert filled["events"][0]["team_number"] == "3128"
    st = filled["summary"]["label_fill"]
    assert st["mode"] == "bracketed" and st["offline"] is True
    assert st["filled_robot_frames"] == 2 and st["events_restamped"] == 1
    assert _segs() == [(300, 306, "3128", "window_digits"),
                       (312, 318, "3128", "label_fill_bracketed"),
                       (324, 324, "3128", "window_lineup"),
                       (330, 336, None, "window_none")]
    assert rendered == [RID]
    assert lfr.main(["--replay", "abcd", *args]) == 2              # idempotent: refused
    # --force redoes from the backups, here in the other mode
    assert lfr.main(["--replay", "abcd", "--force", "--mode", "persist", *args]) == 0
    assert (d / lfr.BACKUP_NAME).read_text() == original
    redone = _load(d)
    assert redone["summary"]["label_fill"]["mode"] == "persist"
    assert [f["robots"][0]["team_number"] for f in redone["frames"]] == ["3128"] * 7
    assert _segs() == [(300, 306, "3128", "window_digits"),
                       (312, 318, "3128", "label_fill_persist"),
                       (324, 324, "3128", "window_lineup"),
                       (330, 336, "3128", "label_fill_persist")]


@pytest.mark.parametrize("done", [{"mode": "bracketed", "filled_robot_frames": 2},
                                  {"mode": "persist"}])
def test_a_live_fill_is_refused_even_with_force(replay, done):
    d, args, _ = replay
    meta = _meta({"label_fill": done})
    (d / "meta.json").write_text(json.dumps(meta))
    assert lfr.main(["--replay", "abcd", *args]) == 2
    assert lfr.main(["--replay", "abcd", "--force", *args]) == 2
    assert _load(d) == meta and not (d / lfr.BACKUP_NAME).exists()
    assert _segs()[1] == (312, 318, None, "window_none")


@pytest.mark.parametrize("done", [{"mode": "off"}, {"mode": "bracketed", "error": "boom"}])
def test_an_off_or_failed_live_pass_can_be_filled(replay, done):
    d, args, _ = replay
    (d / "meta.json").write_text(json.dumps(_meta({"label_fill": done})))
    assert lfr.main(["--replay", "abcd", *args]) == 0
    assert _load(d)["summary"]["label_fill"]["offline"] is True


def test_unknown_and_ambiguous_ids_are_refused(replay, capsys):
    d, args, _ = replay
    assert lfr.main(["--replay", "ffff", *args]) == 2
    (d.parent / "abcd9999").mkdir()
    (d.parent / "abcd9999" / "meta.json").write_text(json.dumps(_meta()))
    assert lfr.main(["--replay", "abcd", *args]) == 2
    assert "ambiguous" in capsys.readouterr().out
    assert lfr.main(["--replay", RID, "--dry-run", *args]) == 0     # a full id is exact


def test_a_replay_without_segment_rows_still_fills(replay, capsys):
    d, args, _ = replay
    asyncio.run(database.replace_match_identity_segments(RID, []))
    assert lfr.main(["--replay", "abcd", *args]) == 0
    assert "segments: none stored for this replay" in capsys.readouterr().out
    assert _load(d)["summary"]["label_fill"]["filled_robot_frames"] == 2
    assert _segs() == []
