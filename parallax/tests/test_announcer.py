"""Tests for web/announcer.py: roster/prompt helpers, LLM output parsing,
quote linking, sidecar storage, and the judge round trip (fake transport)."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from web import announcer
from web.announcer import AnnouncerError


NAMES = {
    "8613": "Barker Greybacks",
    "6800": "Valor",
    "254": "The Cheesy Poofs",
    "166": "Chop Shop",
    "1477": "Texas Torque",
    "3128": "Mercenary Robotics",
}
RED = ["8613", "6800", "254"]
BLUE = ["166", "1477", "3128"]


def _roster():
    return announcer.build_roster(RED, BLUE, NAMES)


def _say(text: str, start: float, step: float = 0.4) -> list:
    out = []
    t = start
    for w in text.split():
        out.append([round(t, 2), round(t + step - 0.05, 2), w])
        t += step
    return out


SCRIPT = [
    ("Welcome to the final match of the day.", 0.0),
    ("The Poofs are off to a quick start in auto.", 5.0),
    ("Oh no, 166 looks dead on the field.", 80.0),
    ("Chop Shop is not moving at all.", 84.0),
    ("Valor is playing defense on the Torque.", 120.0),
    ("And the Greybacks are stuck on the bump!", 150.0),
    ("Valor is playing defense on the Torque.", 170.0),
    ("What a finish for the blue alliance.", 205.0),
]


def _words():
    words = []
    for text, start in SCRIPT:
        words.extend(_say(text, start))
    return words


def _word_at(words, text, after=0.0):
    for w in words:
        if w[2] == text and w[0] >= after:
            return w
    raise AssertionError(f"{text!r} not in words")


# --------------------------------------------------------------------------
# Roster, aliases, prompts
# --------------------------------------------------------------------------

def test_nickname_aliases_examples():
    assert announcer.nickname_aliases("The Cheesy Poofs") == ["The Cheesy Poofs", "Cheesy Poofs", "Poofs"]
    assert announcer.nickname_aliases("Mercenary Robotics") == ["Mercenary Robotics", "Mercenary"]
    assert announcer.nickname_aliases("CC Shambots") == ["CC Shambots", "Shambots"]
    assert announcer.nickname_aliases("Valor") == ["Valor"]
    assert announcer.nickname_aliases("Team Rush") == ["Team Rush", "Rush"]
    assert announcer.nickname_aliases("Spartan Robotics Team") == ["Spartan Robotics Team", "Spartan"]
    # short last word is not distinctive
    assert announcer.nickname_aliases("Chop Shop") == ["Chop Shop", "Shop"]
    assert announcer.nickname_aliases("Iron Ox") == ["Iron Ox"]
    # an all-generic name never yields a generic alias
    assert announcer.nickname_aliases("Robotics Team") == ["Robotics Team"]
    assert announcer.nickname_aliases("") == []
    assert announcer.nickname_aliases(None) == []


def test_nickname_aliases_dedupe_case_insensitive():
    out = announcer.nickname_aliases("the  ROBONAUTS")
    assert out == ["the ROBONAUTS"] or out == ["the ROBONAUTS", "ROBONAUTS"]
    assert len({a.lower() for a in out}) == len(out)


def test_build_roster():
    roster = announcer.build_roster([8613, "frc6800"], ["166", "9999", "77"],
                                    {**NAMES, "77": "Team 77"})
    assert list(roster) == ["8613", "6800", "166", "9999", "77"]
    assert roster["8613"] == {"alliance": "red", "nickname": "Barker Greybacks",
                              "aliases": ["Barker Greybacks", "Greybacks"]}
    assert roster["6800"]["alliance"] == "red"
    assert roster["166"]["alliance"] == "blue"
    assert roster["9999"] == {"alliance": "blue", "nickname": None, "aliases": []}
    # TBA's "Team N" placeholder is not a nickname
    assert roster["77"]["nickname"] is None


def test_whisper_prompt():
    p = announcer.whisper_prompt(_roster())
    assert p.startswith("FIRST Robotics Competition match commentary. Teams: 8613 Barker Greybacks, 6800 Valor, ")
    assert "254 The Cheesy Poofs" in p
    assert "3128 Mercenary Robotics" in p
    assert "Terms: alliance, hub, fuel, bump, trench" in p
    assert p.endswith("ranking point, defense.")
    assert len(p) < announcer.WHISPER_PROMPT_MAX_CHARS
    # unknown season: generic terms only
    g = announcer.whisper_prompt(_roster(), year=2031)
    assert "fuel" not in g and "Terms: alliance, autonomous" in g


def test_whisper_prompt_long_names_falls_back_to_numbers():
    names = {t: "Extraordinarily Long Team Nickname Number " + t * 12 for t in RED + BLUE}
    p = announcer.whisper_prompt(announcer.build_roster(RED, BLUE, names))
    assert len(p) <= announcer.WHISPER_PROMPT_MAX_CHARS
    assert "Teams: 8613, 6800, 254, 166, 1477, 3128." in p


def test_sentences_from_words():
    words = _say("Hello there everyone.", 0.0) + _say("Is it working?", 2.0) + _say("yes", 4.0)
    s = announcer.sentences_from_words(words)
    assert [x["text"] for x in s] == ["Hello there everyone.", "Is it working?", "yes"]
    assert s[0]["t0"] == 0.0 and s[0]["t1"] == words[2][1]
    assert s[1]["t0"] == 2.0


def test_sentences_split_at_25_seconds():
    words = [[float(i), float(i) + 0.5, f"w{i}"] for i in range(0, 60, 2)]
    s = announcer.sentences_from_words(words)
    assert len(s) >= 3
    for x in s:
        assert x["t1"] - x["t0"] <= 25.0
    assert " ".join(x["text"] for x in s) == " ".join(w[2] for w in words)
    assert announcer.sentences_from_words([]) == []


def test_build_extract_prompt():
    roster = _roster()
    sents = announcer.sentences_from_words(_words())
    p = announcer.build_extract_prompt(roster, sents, year=2026)
    assert p.startswith("Below is the announcer's commentary from one FIRST Robotics Competition match "
                        "(2026 game REBUILT: robots shoot fuel into their alliance's hub; bumps and "
                        "trenches on the field). Timestamps are seconds into the video.")
    assert '- 8613 "Barker Greybacks" (red)' in p
    assert '- 166 "Chop Shop" (blue)' in p
    assert "[  0.0s] Welcome to the final match of the day." in p
    assert "[ 80.0s] Oh no, 166 looks dead on the field." in p
    assert "[205.0s] What a finish for the blue alliance." in p
    assert "Skip generic scoring play-by-play." in p
    assert "If one statement is about two teams, output one item per team." in p
    assert p.rstrip().endswith(
        '{"t": seconds, "team": "number", "type": '
        '"dead|stuck|broken|tipped|defense_played|defended|penalty|other", '
        '"quote": "exact words from the commentary"}')
    # v2 rules: near misses, game state, driving vs stuck
    assert "stuck (on a bump or on fuel)" in p and "stuck (on a bump, on fuel, pinned)" not in p
    assert "stuck = beached, high-centered or hung up on a bump, fuel or field element;" in p
    assert "stuck = beached, high-centered or pinned" not in p
    assert "defended = this team is being defended, pushed or pinned by an opponent." in p
    assert 'Only list what actually happened: "almost", "nearly" or "able to avoid" means it did not.' in p
    assert "A hub or goal going offline or inactive is part of the game, not a robot being dead." in p
    assert "Bulldozing fuel or driving under a trench is driving, not stuck." in p
    assert p.index("Only list what actually happened") > p.index("Types: dead")
    assert p.index("Only list what actually happened") < p.index("If one statement is about two teams")
    # default year = current season; unknown year = no game sentence
    assert announcer.build_extract_prompt(roster, sents) == p
    g = announcer.build_extract_prompt(roster, sents, year=2031)
    assert g.startswith("Below is the announcer's commentary from one FIRST Robotics Competition match. ")
    # a team without a nickname
    r2 = announcer.build_roster(["9999"], [], {})
    assert "- 9999 (red)" in announcer.build_extract_prompt(r2, sents)


# --------------------------------------------------------------------------
# parse_events
# --------------------------------------------------------------------------

def test_parse_events_fenced_and_bare():
    item = {"t": 80, "team": "166", "type": "dead", "quote": "166 looks dead"}
    fenced = "```json\n" + json.dumps([item]) + "\n```"
    assert announcer.parse_events(fenced) == [item]
    assert announcer.parse_events(json.dumps([item])) == [item]
    assert announcer.parse_events("Here you go:\n" + json.dumps([item]) + "\nDone.") == [item]
    assert announcer.parse_events("[]") == []


def test_parse_events_trailing_comma():
    text = '```json\n[\n {"t": 1, "team": "254", "type": "dead", "quote": "x",},\n]\n```'
    assert announcer.parse_events(text) == [{"t": 1, "team": "254", "type": "dead", "quote": "x"}]


@pytest.mark.parametrize("bad", ["", "no events here", "{\"t\": 1}", "[not json at all]", None])
def test_parse_events_garbage(bad):
    with pytest.raises(AnnouncerError):
        announcer.parse_events(bad)


_TRUNC = ('```json\n[\n  {\n    "t": 80,\n    "team": "166",\n    "type": "dead",\n'
          '    "quote": "166 looks dead"\n  },\n  {\n    "t": 150,\n    "team": "8613",\n'
          '    "type": "stuck",\n    "quote": "stuck on the bump"\n  },\n  {\n    "t": 164.5,\n'
          '    "team": "7157",\n    "type": "other",')


def test_parse_events_salvages_truncated_array():
    items, trunc = announcer.parse_events_ex(_TRUNC)
    assert trunc is True
    assert [i["team"] for i in items] == ["166", "8613"]
    assert announcer.parse_events(_TRUNC) == items


def test_parse_events_salvage_ignores_brace_in_quote():
    text = '[{"t": 1, "team": "254", "type": "dead", "quote": "a } b {"}, {"t": 2, "quote": "cut } off'
    items, trunc = announcer.parse_events_ex(text)
    assert trunc is True
    assert items == [{"t": 1, "team": "254", "type": "dead", "quote": "a } b {"}]
    # escaped quote then brace inside the string
    text = '[{"t": 1, "quote": "say \\"hi\\" }"}, {"t": 2,'
    assert announcer.parse_events_ex(text) == ([{"t": 1, "quote": 'say "hi" }'}], True)


def test_parse_events_complete_not_truncated():
    assert announcer.parse_events_ex('[{"t": 1}]') == ([{"t": 1}], False)
    assert announcer.parse_events_ex("[]") == ([], False)


@pytest.mark.parametrize("bad", ['[{"t": 1', '[not json at all', "[", "```json\n[\n  {\n"])
def test_parse_events_garbage_unsalvageable(bad):
    with pytest.raises(AnnouncerError):
        announcer.parse_events_ex(bad)


# --------------------------------------------------------------------------
# link_events
# --------------------------------------------------------------------------

def test_link_events_roster_team_matched_with_word_times():
    words = _words()
    raw = [{"t": 80, "team": "166", "type": "dead", "quote": "166 looks dead on the field"}]
    events, dropped = announcer.link_events(raw, _roster(), words)
    assert dropped == []
    assert len(events) == 1
    e = events[0]
    assert e["team"] == "166" and e["alliance"] == "blue" and e["type"] == "dead"
    assert e["matched"] is True
    assert e["t0"] == _word_at(words, "166")[0]
    assert e["t1"] == _word_at(words, "field.")[1]
    assert e["quote"] == "166 looks dead on the field"
    assert set(e) == {"t0", "t1", "team", "alliance", "type", "quote", "matched"}


def test_link_events_alias_fallback():
    words = _words()
    raw = [
        # team not a roster number; the quote names exactly one roster team
        {"t": 150, "team": "9999", "type": "stuck", "quote": "the Greybacks are stuck on the bump"},
        # team given as a nickname
        {"t": 5, "team": "Cheesy Poofs", "type": "other", "quote": "The Poofs are off to a quick start"},
        # "frc" prefix and int numbers are fine
        {"t": 84, "team": 166, "type": "dead", "quote": "Chop Shop is not moving at all"},
    ]
    events, dropped = announcer.link_events(raw, _roster(), words)
    assert dropped == []
    assert [(e["team"], e["type"]) for e in events] == [("254", "other"), ("166", "dead"), ("8613", "stuck")]
    assert all(e["matched"] for e in events)


def test_link_events_unknown_team_dropped():
    words = _words()
    raw = [
        {"t": 0, "team": "9999", "type": "other", "quote": "Welcome to the final match of the day"},
        # quote names two roster teams: ambiguous
        {"t": 120, "team": "", "type": "defense_played", "quote": "Valor is playing defense on the Torque"},
    ]
    events, dropped = announcer.link_events(raw, _roster(), words)
    assert events == []
    assert [d["reason"] for d in dropped] == ["team not in roster", "team not in roster"]
    assert dropped[0]["raw"] == raw[0]


def test_link_events_fabricated_quote_dropped():
    words = _words()
    raw = [{"t": 100, "team": "254", "type": "tipped",
            "quote": "Cheesy Poofs flipped over during endgame and lost their intake completely"}]
    events, dropped = announcer.link_events(raw, _roster(), words)
    assert events == []
    assert dropped == [{"reason": "quote not in transcript", "raw": raw[0]}]


def test_link_events_unknown_type_becomes_other():
    words = _words()
    raw = [{"t": 84, "team": "166", "type": "Sleepy", "quote": "Chop Shop is not moving at all"},
           {"t": 150, "team": "8613", "type": None, "quote": "the Greybacks are stuck on the bump"},
           {"t": 80, "team": "166", "type": " DEAD ", "quote": "166 looks dead on the field"}]
    events, _ = announcer.link_events(raw, _roster(), words)
    assert [e["type"] for e in events] == ["dead", "other", "other"]


def test_link_events_dedupe_and_sort():
    words = _words()
    a = {"t": 150, "team": "8613", "type": "stuck", "quote": "the Greybacks are stuck on the bump"}
    b = {"t": 80, "team": "166", "type": "dead", "quote": "166 looks dead on the field"}
    events, dropped = announcer.link_events([a, b, dict(a), dict(b, t=81)], _roster(), words)
    assert dropped == []
    assert [e["team"] for e in events] == ["166", "8613"]


def test_link_events_prefers_window_near_model_t():
    words = _words()
    q = "Valor is playing defense on the Torque"
    late, _ = announcer.link_events([{"t": 171, "team": "6800", "type": "defense_played", "quote": q}],
                                    _roster(), words)
    early, _ = announcer.link_events([{"t": 119, "team": "6800", "type": "defense_played", "quote": q}],
                                     _roster(), words)
    assert late[0]["t0"] == 170.0
    assert early[0]["t0"] == 120.0
    # no model time: still found (first best window)
    none_t, _ = announcer.link_events([{"team": "6800", "type": "defense_played", "quote": q}],
                                      _roster(), words)
    assert none_t[0]["matched"] is True and none_t[0]["t0"] in (120.0, 170.0)


def test_link_events_fuzzy_quote_tolerates_asr_spelling():
    words = _words()
    raw = [{"t": 150, "team": "8613", "type": "stuck", "quote": "the Grey backs are stuck on a bump"}]
    events, _ = announcer.link_events(raw, _roster(), words)
    assert events and events[0]["matched"] is True
    assert events[0]["t0"] == _word_at(words, "the", after=150)[0]


def test_link_events_weak_match_keeps_model_time(monkeypatch):
    words = _words()
    item = {"t": 999, "team": "166", "type": "dead", "quote": "Oh no, 166 looks dead on the field"}
    # Force the in-between band: a perfect quote scored as 0.55.
    monkeypatch.setattr(announcer._QuoteIndex, "best", lambda self, q, t: (0.55, 0, 3))
    events, dropped = announcer.link_events([item, dict(item, t=-5)], _roster(), words)
    assert dropped == []
    assert [e["matched"] for e in events] == [False, False]
    # model t clamped to [0, last word t1]
    assert sorted((e["t0"], e["t1"]) for e in events) == [(0.0, 0.0), (words[-1][1], words[-1][1])]


def test_link_events_real_in_between_band():
    """A short quote that only loosely matches (0.5-0.6) keeps the model's time."""
    words = _words()
    quote = "254 lost a wheel"
    ratio, _, _ = announcer._QuoteIndex(words).best(announcer._norm_tokens(quote), 50.0)
    assert announcer.QUOTE_MATCH_KEEP <= ratio < announcer.QUOTE_MATCH_OK
    events, dropped = announcer.link_events(
        [{"t": 50.0, "team": "254", "type": "broken", "quote": quote}], _roster(), words)
    assert dropped == []
    assert events[0]["matched"] is False and events[0]["t0"] == 50.0 == events[0]["t1"]


def test_link_events_non_dict_and_empty_quote():
    events, dropped = announcer.link_events(["oops", {"team": "166", "type": "dead", "quote": " "}],
                                            _roster(), _words())
    assert events == []
    assert [d["reason"] for d in dropped] == ["not an object", "empty quote"]


def test_link_events_no_words_drops_everything():
    events, dropped = announcer.link_events(
        [{"t": 1, "team": "166", "type": "dead", "quote": "dead"}], _roster(), [])
    assert events == [] and dropped[0]["reason"] == "quote not in transcript"


# --------------------------------------------------------------------------
# Sidecar storage
# --------------------------------------------------------------------------

def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNOUNCER_DATA_DIR", str(tmp_path / "ann"))
    doc = {"version": announcer.SCHEMA_VERSION, "event_key": "2026cur", "match_key": "2026cur_f1m1",
           "events": [{"t0": 1.0, "quote": "café"}]}
    path = announcer.save_doc(doc)
    assert path == tmp_path / "ann" / "2026cur" / "2026cur_f1m1.json"
    assert announcer.doc_path("2026cur", "2026cur_f1m1") == path
    assert announcer.load_doc("2026cur", "2026cur_f1m1") == doc
    assert list(path.parent.iterdir()) == [path]  # no tmp file left behind
    # overwrite
    doc2 = dict(doc, events=[])
    announcer.save_doc(doc2)
    assert announcer.load_doc("2026cur", "2026cur_f1m1") == doc2


def test_load_doc_missing_corrupt_or_old_version(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNOUNCER_DATA_DIR", str(tmp_path))
    assert announcer.load_doc("2026cur", "2026cur_qm1") is None
    announcer.save_doc({"version": 999, "event_key": "2026cur", "match_key": "2026cur_qm1"})
    assert announcer.load_doc("2026cur", "2026cur_qm1") is None
    (tmp_path / "2026cur" / "2026cur_qm2.json").write_text("{not json")
    assert announcer.load_doc("2026cur", "2026cur_qm2") is None
    (tmp_path / "2026cur" / "2026cur_qm3.json").write_text("[1, 2]")
    assert announcer.load_doc("2026cur", "2026cur_qm3") is None


def test_doc_path_rejects_unsafe_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNOUNCER_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        announcer.doc_path("2026cur", "../escape")
    assert announcer.load_doc("..", "x") is None


def test_data_dir_default_and_module_override(tmp_path, monkeypatch):
    monkeypatch.delenv("ANNOUNCER_DATA_DIR", raising=False)
    assert announcer.doc_path("e", "m") == announcer.REPO / "data" / "announcer" / "e" / "m.json"
    monkeypatch.setattr(announcer, "DATA_DIR", tmp_path)
    assert announcer.doc_path("e", "m") == tmp_path / "e" / "m.json"


# --------------------------------------------------------------------------
# judge_base_url / has_audio_stream
# --------------------------------------------------------------------------

def test_judge_base_url(monkeypatch):
    monkeypatch.delenv("JEV_URL", raising=False)
    assert announcer.judge_base_url() == "http://127.0.0.1:8105"
    monkeypatch.setenv("JEV_URL", "http://127.0.0.1:9200/v1/systemone")
    assert announcer.judge_base_url() == "http://127.0.0.1:9200"
    monkeypatch.setenv("JEV_URL", "https://api.typesafe.ai/v1/systemone")
    assert announcer.judge_base_url() == "http://127.0.0.1:8105"
    assert announcer.judge_base_url("http://localhost:8110/v1/systemone") == "http://localhost:8110"
    assert announcer.judge_base_url("http://localhost/v1/systemone") == "http://localhost:8105"


def test_has_audio_stream(tmp_path):
    assert announcer.has_audio_stream(tmp_path / "missing.mp4") is False
    (tmp_path / "junk.mp4").write_bytes(b"not a video")
    assert announcer.has_audio_stream(tmp_path / "junk.mp4") is False
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe not installed")
    with_audio = tmp_path / "a.mp4"
    silent = tmp_path / "v.mp4"
    base = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:d=0.5"]
    subprocess.run(base + ["-f", "lavfi", "-i", "sine=d=0.5", "-shortest", str(with_audio)], check=True)
    subprocess.run(base + [str(silent)], check=True)
    assert announcer.has_audio_stream(with_audio) is True
    assert announcer.has_audio_stream(str(silent)) is False


# --------------------------------------------------------------------------
# run_for_match
# --------------------------------------------------------------------------

class FakePost:
    def __init__(self, words, gen_text, *, fail_on=None):
        self.words = words
        self.gen_text = gen_text
        self.fail_on = fail_on
        self.calls = []

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        if self.fail_on and url.endswith(self.fail_on):
            raise ConnectionRefusedError("connection refused")
        if url.endswith("/v1/transcribe"):
            return {"model": "openai/whisper-large-v3-turbo", "duration_s": 214.6,
                    "words": self.words, "timing": {"model_s": 31.234}}
        if url.endswith("/v1/generate"):
            return {"model": "gemma-4-e4b-it+frc_judge_e4b_v3", "text": self.gen_text,
                    "usage": {"input_tokens": 900, "output_tokens": 120}, "timing": {"model_s": 18.6}}
        raise AssertionError(url)


def test_run_for_match_both_calls(tmp_path):
    media = tmp_path / "2026cur_f1m1.mp4"
    media.write_bytes(b"")
    items = [
        {"t": 80, "team": "166", "type": "dead", "quote": "166 looks dead on the field"},
        {"t": 150, "team": "8613", "type": "stuck", "quote": "the Greybacks are stuck on the bump"},
        {"t": 60, "team": "9999", "type": "other", "quote": "nobody said this"},
    ]
    post = FakePost(_words(), "```json\n" + json.dumps(items) + "\n```")
    roster = _roster()
    doc = announcer.run_for_match(media, roster, event_key="2026cur", match_key="2026cur_f1m1",
                                  base_url="http://127.0.0.1:9999/", timeout=42.0, post=post)

    assert [c[0] for c in post.calls] == ["http://127.0.0.1:9999/v1/transcribe",
                                          "http://127.0.0.1:9999/v1/generate"]
    tbody = post.calls[0][1]
    assert tbody["media_path"] == str(media.resolve())
    assert tbody["language"] == "en"
    assert tbody["prompt"] == announcer.whisper_prompt(roster, year=2026)
    gbody = post.calls[1][1]
    assert "[ 80.0s] Oh no, 166 looks dead on the field." in gbody["prompt"]
    assert gbody["max_new_tokens"] == 4096
    assert doc["llm_truncated"] is False
    assert doc["extract_version"] == announcer.EXTRACT_VERSION == 2
    assert all(c[2] == 42.0 for c in post.calls)

    assert doc["version"] == announcer.SCHEMA_VERSION
    assert doc["event_key"] == "2026cur" and doc["match_key"] == "2026cur_f1m1"
    assert doc["time_base"] == "video_s"
    assert doc["media_path"] == str(media.resolve())
    assert doc["duration_s"] == 214.6
    assert doc["asr_model"] == "openai/whisper-large-v3-turbo"
    assert doc["llm_model"] == "gemma-4-e4b-it+frc_judge_e4b_v3"
    assert doc["roster"] == roster
    assert doc["words"] == _words()
    assert doc["sentences"][0]["text"] == "Welcome to the final match of the day."
    assert [(e["team"], e["type"], e["matched"]) for e in doc["events"]] == [
        ("166", "dead", True), ("8613", "stuck", True)]
    assert [d["reason"] for d in doc["dropped"]] == ["team not in roster"]
    assert doc["timing"] == {"asr_s": 31.23, "llm_s": 18.6}
    assert "T" in doc["created_at"] and doc["created_at"].endswith("+00:00")
    json.dumps(doc)  # serialisable


def test_run_for_match_llm_truncated_from_salvage(tmp_path):
    media = tmp_path / "m.mp4"
    media.write_bytes(b"")
    doc = announcer.run_for_match(media, _roster(), event_key="2026cur", match_key="m",
                                  post=FakePost(_words(), _TRUNC))
    assert doc["llm_truncated"] is True
    assert [e["team"] for e in doc["events"]] == ["166", "8613"]


def test_run_for_match_llm_truncated_from_output_tokens(tmp_path):
    media = tmp_path / "m.mp4"
    media.write_bytes(b"")

    class Capped(FakePost):
        def __call__(self, url, body, timeout):
            res = super().__call__(url, body, timeout)
            if url.endswith("/v1/generate"):
                res["usage"]["output_tokens"] = body["max_new_tokens"]
            return res

    post = Capped(_words(), "[]")
    doc = announcer.run_for_match(media, _roster(), event_key="2026cur", match_key="m", post=post)
    assert post.calls[1][1]["max_new_tokens"] == 4096
    assert doc["llm_truncated"] is True


def test_run_for_match_no_words_skips_generate(tmp_path):
    post = FakePost([], "[]")
    doc = announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                  match_key="2026cur_qm1", base_url="http://h:1", post=post)
    assert [c[0] for c in post.calls] == ["http://h:1/v1/transcribe"]
    assert doc["words"] == [] and doc["sentences"] == [] and doc["events"] == []
    assert doc["dropped"] == [] and doc["llm_model"] is None
    assert doc["timing"]["llm_s"] == 0.0


@pytest.mark.parametrize("fail_on", ["/v1/transcribe", "/v1/generate"])
def test_run_for_match_transport_error(tmp_path, fail_on):
    post = FakePost(_words(), "[]", fail_on=fail_on)
    with pytest.raises(AnnouncerError, match="connection refused"):
        announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                match_key="2026cur_qm1", base_url="http://h:1", post=post)


def test_run_for_match_error_body_and_unparseable_output(tmp_path):
    def err_post(url, body, timeout):
        return {"error": "RuntimeError: ffmpeg could not decode audio"}

    with pytest.raises(AnnouncerError, match="ffmpeg"):
        announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                match_key="2026cur_qm1", base_url="http://h:1", post=err_post)
    with pytest.raises(AnnouncerError):
        announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                match_key="2026cur_qm1", base_url="http://h:1",
                                post=FakePost(_words(), "I could not find any events."))


def test_run_for_match_default_post_http_error(tmp_path):
    """The default urllib transport turns an HTTP 500 into AnnouncerError with the server's message."""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            data = json.dumps({"error": "CUDA out of memory"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with pytest.raises(AnnouncerError, match="HTTP 500.*CUDA out of memory"):
            announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                    match_key="2026cur_qm1", base_url=url, timeout=5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_run_for_match_connection_refused_default_post(tmp_path):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(AnnouncerError):
        announcer.run_for_match(tmp_path / "x.mp4", _roster(), event_key="2026cur",
                                match_key="2026cur_qm1", base_url=f"http://127.0.0.1:{port}", timeout=2)


# --------------------------------------------------------------------------
# collapse_repeats
# --------------------------------------------------------------------------

def _texts(words):
    return [w[2] for w in words]


def test_collapse_repeats_loop_collapsed():
    words = _say("The COVID -19, the COVID -19, the COVID -19, the COVID - to 680 on the red side", 10.0)
    kept, n = announcer.collapse_repeats(words)
    assert " ".join(_texts(kept)) == "The COVID -19, the COVID - to 680 on the red side"
    assert n == 6


def test_collapse_repeats_single_word_loop():
    kept, n = announcer.collapse_repeats(_say("go go go go go now", 0.0))
    assert _texts(kept) == ["go", "now"] and n == 4


@pytest.mark.parametrize("text", [
    "3, 2, 1, go",
    "up and in, up and in",
    "Valor up and in. Poofs, last shots up and in",
])
def test_collapse_repeats_leaves_normal_speech(text):
    words = _say(text, 0.0)
    kept, n = announcer.collapse_repeats(words)
    assert kept == words and n == 0


def test_collapse_repeats_multiword_loop_and_times_unchanged():
    words = _say("up and in up and in up and in up and in then 254 scores", 5.0)
    kept, n = announcer.collapse_repeats(words)
    assert _texts(kept) == ["up", "and", "in", "then", "254", "scores"] and n == 9
    assert kept[:3] == words[:3]
    assert kept[3:] == words[12:]


def test_collapse_repeats_empty_tokens_never_match():
    words = _say("- - - - hello", 0.0)
    kept, n = announcer.collapse_repeats(words)
    assert kept == words and n == 0


def test_run_for_match_collapses_whisper_loop(tmp_path):
    media = tmp_path / "m.mp4"
    media.write_bytes(b"")
    words = _say("Oh no 166 looks dead", 80.0) + _say("the COVID -19, " * 4, 90.0)
    post = FakePost(words, "[]")
    doc = announcer.run_for_match(media, _roster(), event_key="2026cur",
                                  match_key="2026cur_f1m1", base_url="http://x/", post=post)
    assert doc["asr_repeats_dropped"] == 9
    assert _texts(doc["words"]) == "Oh no 166 looks dead the COVID -19,".split()
    assert "COVID -19, the COVID" not in post.calls[1][1]["prompt"]


# --------------------------------------------------------------------------
# reextract_doc
# --------------------------------------------------------------------------

def _v1_doc(tmp_path):
    media = tmp_path / "m.mp4"
    media.write_bytes(b"")
    old = FakePost(_words(), json.dumps([{"t": 80, "team": "166", "type": "stuck",
                                          "quote": "166 looks dead on the field"}]))
    doc = announcer.run_for_match(media, _roster(), event_key="2026cur", match_key="2026cur_f1m1",
                                  base_url="http://h:1", post=old)
    doc.pop("extract_version")  # a v1 doc has no key
    doc["created_at"] = "2026-01-01T00:00:00+00:00"
    return doc


def test_reextract_doc_keeps_asr_replaces_events(tmp_path):
    import copy
    doc = _v1_doc(tmp_path)
    before = copy.deepcopy(doc)
    post = FakePost(None, json.dumps([{"t": 80, "team": "166", "type": "dead",
                                       "quote": "166 looks dead on the field"}]))
    new = announcer.reextract_doc(doc, base_url="http://h:1/", timeout=7.0, post=post)

    assert doc == before and new is not doc  # input not mutated
    assert [c[0] for c in post.calls] == ["http://h:1/v1/generate"]
    assert post.calls[0][2] == 7.0
    assert "Only list what actually happened" in post.calls[0][1]["prompt"]
    for k in ("words", "sentences", "roster", "media_path", "duration_s", "asr_model",
              "asr_repeats_dropped", "created_at", "event_key", "match_key", "version", "time_base"):
        assert new[k] == before[k], k
    assert new["created_at"] == "2026-01-01T00:00:00+00:00"
    assert new["timing"]["asr_s"] == before["timing"]["asr_s"]
    assert new["timing"]["llm_s"] == 18.6
    assert [(e["team"], e["type"]) for e in new["events"]] == [("166", "dead")]
    assert new["extract_version"] == announcer.EXTRACT_VERSION
    assert new["llm_truncated"] is False and new["llm_model"] == "gemma-4-e4b-it+frc_judge_e4b_v3"
    assert "T" in new["reextracted_at"] and new["reextracted_at"].endswith("+00:00")
    assert "." not in new["reextracted_at"]
    json.dumps(new)


def test_reextract_doc_transport_error_and_no_words(tmp_path):
    doc = _v1_doc(tmp_path)
    with pytest.raises(AnnouncerError, match="connection refused"):
        announcer.reextract_doc(doc, base_url="http://h:1", post=FakePost(None, "[]", fail_on="/v1/generate"))
    empty = dict(doc, words=[], sentences=[])
    post = FakePost(None, "[]")
    new = announcer.reextract_doc(empty, base_url="http://h:1", post=post)
    assert post.calls == [] and new["events"] == [] and new["extract_version"] == 2


# --------------------------------------------------------------------------
# near-miss backstop
# --------------------------------------------------------------------------

NEAR_MISSES = [
    "Almost getting stuck on the trench, luckily for them able to keep out of there.",
    "7421 nearly taking a spill, but going back down on all fours.",
    "The Dragons, high capacity on that robot, almost tipping over as they make their way back to that Red Alliance side of the field",
    "Team Titan in that Red Alliance zone, going over the depot, almost getting stuck.",
    "Their partners, it looks like, also in that Red Alliance zone, almost getting stuck on the tower, able to make their way out.",
    "Pantheon nearly going, head over heels over the bump, but land back on all fours, ready to go to shoot up high into an active hub",
    "Big collision in the middle of the field, RoboWarriors almost tip over but they're back on the ground.",
    "Nearly have a tip over there from 599.",
    "9408 looks like they got nearly beached, but they were able to get clear of the fuel there.",
    "Unearthed able to avoid getting stuck on the bump.",
]
REAL_PROBLEMS = [
    "They are stuck on the tip top.",
    "Now they're getting stuck in the trench.",
    "stuck for almost the entire shift",
    "nearly free but still stuck on the bump",
    "almost tipping over, now stuck on the bump",
    "CC Shambots up on its back bumper almost at this time.",
    "Rewind getting stuck under the trench, but they get through.",
    "They almost make it over the bump but get beached on fuel.",
    "Red Alliance with nearly a 100 point lead",
]


@pytest.mark.parametrize("quote", NEAR_MISSES)
def test_is_near_miss_true(quote):
    assert announcer.is_near_miss(quote) is True


@pytest.mark.parametrize("quote", REAL_PROBLEMS)
def test_is_near_miss_false(quote):
    assert announcer.is_near_miss(quote) is False


def test_demote_near_misses_only_stuck_tipped_and_idempotent():
    events = [
        {"team": "1", "type": "stuck", "quote": "almost getting stuck on the bump"},
        {"team": "2", "type": "tipped", "quote": "nearly taking a spill, but back on all fours"},
        {"team": "3", "type": "dead", "quote": "almost getting stuck on the bump"},
        {"team": "4", "type": "other", "quote": "almost getting stuck on the bump"},
        {"team": "5", "type": "stuck", "quote": "they are stuck on the bump"},
        "not a dict",
    ]
    assert announcer.demote_near_misses(events) == 2
    assert [e["type"] for e in events[:5]] == ["other", "other", "dead", "other", "stuck"]
    assert events[0]["demoted_from"] == "stuck" and events[1]["demoted_from"] == "tipped"
    assert "demoted_from" not in events[2] and "demoted_from" not in events[3]
    assert announcer.demote_near_misses(events) == 0
    assert events[0]["demoted_from"] == "stuck"


def test_extract_events_demotes_near_miss():
    words = _say("The Greybacks are almost getting stuck on the bump.", 10.0)
    sentences = announcer.sentences_from_words(words)
    items = [{"t": 10, "team": "8613", "type": "stuck",
              "quote": "the Greybacks are almost getting stuck on the bump"}]
    post = FakePost(None, json.dumps(items))
    out = announcer.extract_events(_roster(), sentences, words, year=2026, base="http://h:1",
                                   post=post, timeout=5.0)
    assert len(out["events"]) == 1
    e = out["events"][0]
    assert e["type"] == "other" and e["demoted_from"] == "stuck" and e["team"] == "8613"
