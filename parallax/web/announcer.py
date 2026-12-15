"""Announcer commentary -> per-team scouting events.

The webcast announcer mentions things the video tracking misses: a robot that
is dead or rebooting, stuck on a bump, losing a mechanism, playing defense.
For one match video this module

1. asks the local FRC Judge server (``web/frc_judge/server.py``) to transcribe
   the audio with Whisper (``POST /v1/transcribe``, word timestamps, the roster
   in the Whisper prompt so team names come out right);
2. groups the words into sentences and asks the judge's Gemma model
   (``POST /v1/generate``) to list every statement about a specific team;
3. links each item back to a roster team and to the words it quotes, so every
   event carries source-video times; items naming no roster team or quoting
   words that were never said are dropped;
4. demotes stuck/tipped notes that are really near misses ("almost getting
   stuck") to "other" with a deterministic regex (``demote_near_misses``).

The result is a per-match JSON sidecar, ``data/announcer/{event}/{match}.json``
(see ``run_for_match`` for the shape). Times are source-video seconds
(``time_base: "video_s"``); scouting converts them to match time.

Importable in the app venv: stdlib only at module level.
"""
from __future__ import annotations

import copy
import difflib
import json
import os
import re
import string
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
# Version of the extraction prompt that produced a doc's events. 1 = the original
# prompt (a doc without the key is version 1); 2 = adds the "only what happened" rules.
EXTRACT_VERSION = 2
EVENT_TYPES = ("dead", "stuck", "broken", "tipped", "defense_played", "defended", "penalty", "other")
# Default sidecar root; the ANNOUNCER_DATA_DIR env var overrides it (read at call time).
DATA_DIR = REPO / "data" / "announcer"
DEFAULT_JUDGE_BASE_URL = "http://127.0.0.1:8105"
DEFAULT_MAX_NEW_TOKENS = 4096  # the server's cap; chatty announcers list 30+ items and 1500 cut 23/345 matches off

# One line per season: what the game is (for the extraction prompt) and the
# words Whisper should spell right. Unknown years get the generic text.
DEFAULT_SEASON = 2026
SEASONS = {
    2026: {
        "game": "2026 game REBUILT: robots shoot fuel into their alliance's hub; "
                "bumps and trenches on the field",
        "terms": ("alliance", "hub", "fuel", "bump", "trench", "autonomous", "teleop",
                  "endgame", "ranking point", "defense"),
    },
}
GENERIC_TERMS = ("alliance", "autonomous", "teleop", "endgame", "ranking point", "defense")

# Whisper keeps at most ~224 prompt tokens; stay well under that.
WHISPER_PROMPT_MAX_CHARS = 700

SENTENCE_MAX_S = 25.0
QUOTE_MATCH_OK = 0.6       # ratio >= this: matched, times from the transcript words
QUOTE_MATCH_KEEP = 0.5     # ratio below this: dropped as not in the transcript
QUOTE_NEAR_S = 20.0        # prefer windows starting within this of the model's "t"
QUOTE_LEN_SLACK = 0.3      # try window lengths +-30% of the quote's word count

_GENERIC_NAME_WORDS = {"robotics", "team", "frc", "engineering"}
_KEY_RE = re.compile(r"[A-Za-z0-9_]+")
_PLACEHOLDER_NAME_RE = re.compile(r"team\s*\d+", re.I)
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation + "‘’“”–—"})

PostFn = Callable[[str, dict, float], dict]


class AnnouncerError(Exception):
    """Transcription/extraction failed (transport, HTTP, or unparseable LLM output)."""


# --------------------------------------------------------------------------
# Sidecar storage
# --------------------------------------------------------------------------

def data_dir() -> Path:
    env = os.environ.get("ANNOUNCER_DATA_DIR", "").strip()
    return Path(env) if env else Path(DATA_DIR)


def doc_path(event_key: str, match_key: str) -> Path:
    """``DATA_DIR/{event_key}/{match_key}.json`` (keys must be plain tokens)."""
    for k in (event_key, match_key):
        if not isinstance(k, str) or not _KEY_RE.fullmatch(k):
            raise ValueError(f"unsafe event/match key: {k!r}")
    return data_dir() / event_key / f"{match_key}.json"


def save_doc(doc: dict) -> Path:
    """Write ``doc`` atomically to its ``doc_path``; returns the path."""
    path = doc_path(doc["event_key"], doc["match_key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(doc, ensure_ascii=False))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_doc(event_key: str, match_key: str) -> Optional[dict]:
    """The stored doc, or None if missing, unreadable, or another schema version."""
    try:
        path = doc_path(event_key, match_key)
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("version") != SCHEMA_VERSION:
        return None
    return doc


# --------------------------------------------------------------------------
# Roster and prompts
# --------------------------------------------------------------------------

def _season(year: Optional[int]) -> Optional[dict]:
    return SEASONS.get(DEFAULT_SEASON if year is None else int(year))


def year_from_event_key(event_key: str) -> Optional[int]:
    m = re.match(r"(\d{4})", event_key or "")
    return int(m.group(1)) if m else None


def nickname_aliases(nickname: Optional[str]) -> list:
    """Forms an announcer might use for a TBA nickname.

    The full nickname; without a leading "The "; without generic leading or
    trailing words (Robotics, Team, FRC, Engineering); plus the last word when
    it is distinctive (>= 4 letters, not generic). Case-insensitively unique.
    """
    nick = " ".join(str(nickname or "").split())
    if not nick:
        return []
    out = [nick]
    base = re.sub(r"^the\s+", "", nick, flags=re.I)
    out.append(base)
    words = base.split()
    while len(words) > 1 and words[-1].lower() in _GENERIC_NAME_WORDS:
        words.pop()
    while len(words) > 1 and words[0].lower() in _GENERIC_NAME_WORDS:
        words.pop(0)
    core = " ".join(words)
    if core.lower() not in _GENERIC_NAME_WORDS:
        out.append(core)
    if len(words) > 1:
        last = words[-1]
        letters = re.sub(r"[^A-Za-z]", "", last)
        if len(letters) >= 4 and last.lower() not in _GENERIC_NAME_WORDS:
            out.append(last)
    seen = set()
    uniq = []
    for a in out:
        if a and a.lower() not in seen:
            seen.add(a.lower())
            uniq.append(a)
    return uniq


def _team_key(t) -> str:
    s = str(t).strip()
    return s[3:] if s.lower().startswith("frc") else s


def build_roster(red: list, blue: list, names: dict) -> dict:
    """``{"254": {"alliance": "red", "nickname": ..., "aliases": [...]}}``.

    ``names`` maps team number (str) -> TBA nickname. A missing nickname, or
    TBA's "Team 254" placeholder, gives ``nickname: None`` and no aliases.
    """
    names = names or {}
    roster: dict = {}
    for alliance, teams in (("red", red), ("blue", blue)):
        for t in teams or []:
            key = _team_key(t)
            if not key:
                continue
            nick = names.get(key)
            if nick is None and key.isdigit():
                nick = names.get(int(key))
            nick = " ".join(str(nick).split()) if nick else None
            if nick and _PLACEHOLDER_NAME_RE.fullmatch(nick):
                nick = None
            roster[key] = {
                "alliance": alliance,
                "nickname": nick,
                "aliases": nickname_aliases(nick) if nick else [],
            }
    return roster


def whisper_prompt(roster: dict, year: Optional[int] = None) -> str:
    """Short Whisper prompt with the team numbers, nicknames, and game terms."""
    season = _season(year)
    terms = season["terms"] if season else GENERIC_TERMS

    def build(with_names: bool) -> str:
        teams = []
        for num, info in roster.items():
            nick = info.get("nickname") if with_names else None
            teams.append(f"{num} {nick}" if nick else str(num))
        parts = ["FIRST Robotics Competition match commentary."]
        if teams:
            parts.append(f"Teams: {', '.join(teams)}.")
        parts.append(f"Terms: {', '.join(terms)}.")
        return " ".join(parts)

    text = build(True)
    if len(text) > WHISPER_PROMPT_MAX_CHARS:
        text = build(False)
    return text[:WHISPER_PROMPT_MAX_CHARS]


def sentences_from_words(words: list) -> list:
    """Join words into ``[{"t0", "t1", "text"}]``; a sentence ends at a word
    ending in . ! or ?, or before it would run past 25 s."""
    out: list = []
    cur: list = []

    def flush():
        if cur:
            out.append({
                "t0": round(float(cur[0][0]), 2),
                "t1": round(float(cur[-1][1]), 2),
                "text": " ".join(str(w[2]) for w in cur),
            })
            cur.clear()

    for w in words or []:
        t0, t1, text = float(w[0]), float(w[1]), str(w[2])
        if cur and t1 - float(cur[0][0]) > SENTENCE_MAX_S:
            flush()
        cur.append((t0, t1, text))
        if text.rstrip("\"')]}”’").endswith((".", "!", "?")):
            flush()
    flush()
    return out


def build_extract_prompt(roster: dict, sentences: list, year: Optional[int] = None) -> str:
    """The validated extraction prompt (roster, timestamped commentary, JSON spec).

    This is version EXTRACT_VERSION. A hand-graded test found v1 mislabelled near
    misses and game state (hub offline, bulldozing fuel); the extra rules raised precision 70% -> 80%.
    """
    season = _season(year)
    game = f" ({season['game']})" if season else ""
    team_lines = []
    for num, info in roster.items():
        nick = info.get("nickname")
        name = f' "{nick}"' if nick else ""
        team_lines.append(f"- {num}{name} ({info.get('alliance')})")
    lines = [f"[{float(s['t0']):5.1f}s] {s['text']}" for s in sentences]
    types = "|".join(EVENT_TYPES)
    return "\n".join([
        f"Below is the announcer's commentary from one FIRST Robotics Competition match{game}. "
        "Timestamps are seconds into the video.",
        "",
        "Teams in this match (announcers often use nicknames or short forms, e.g. \"the Poofs\" = 254):",
        *team_lines,
        "",
        "Commentary:",
        *lines,
        "",
        "List every statement about a SPECIFIC team's robot that a scout would want to know: "
        "robot dead/disabled/lost power/rebooting, stuck (on a bump or on fuel), mechanism "
        "broken or falling off, tipped over, playing defense, being defended, penalties, or "
        "anything else notable. Skip generic scoring play-by-play.",
        "Types: dead = not moving, lost power, disabled, rebooting or \"powered back on\"; "
        "stuck = beached, high-centered or hung up on a bump, fuel or field element; "
        "broken = a part broken, falling off or hanging; "
        "defense_played = this team defends; "
        "defended = this team is being defended, pushed or pinned by an opponent.",
        'Only list what actually happened: "almost", "nearly" or "able to avoid" means it did not. '
        "A hub or goal going offline or inactive is part of the game, not a robot being dead. "
        "Bulldozing fuel or driving under a trench is driving, not stuck.",
        "If one statement is about two teams, output one item per team.",
        "Output a JSON array only, each item:",
        '{"t": seconds, "team": "number", "type": "' + types + '", '
        '"quote": "exact words from the commentary"}',
    ])


# --------------------------------------------------------------------------
# LLM output -> linked events
# --------------------------------------------------------------------------

def _salvage_span(s: str, i: int) -> Optional[str]:
    """``s[i:]`` (``s[i] == '['``) cut after its last complete top-level item, closed with ``]``."""
    depth = 0
    in_str = esc = False
    end = -1
    for k in range(i, len(s)):
        c = s[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if c == "}" and depth == 1:
                end = k
            if depth <= 0:
                break
    return s[i:end + 1] + "]" if end >= 0 else None


def parse_events_ex(text: str) -> tuple:
    """``(items, truncated)``: the JSON array in the model's reply (fences and trailing
    commas tolerated). If the reply was cut off mid-array, the complete items before
    the cut are returned with ``truncated`` True."""
    s = re.sub(r"```[A-Za-z]*", "", str(text or ""))
    i, j = s.find("["), s.rfind("]")
    if i < 0:
        raise AnnouncerError("no JSON array in model output")

    def load(span: str):
        try:
            return json.loads(span)
        except ValueError:
            return json.loads(re.sub(r",\s*([\]}])", r"\1", span))

    err = None
    if j > i:
        try:
            data = load(s[i:j + 1])
        except ValueError as e:
            err = e
        else:
            if not isinstance(data, list):
                raise AnnouncerError("model output is not a JSON array")
            return data, False
    span = _salvage_span(s, i)
    if span is not None:
        try:
            data = load(span)
        except ValueError:
            pass
        else:
            if isinstance(data, list):
                return data, True
    if err is not None:
        raise AnnouncerError(f"model output is not a JSON array: {err}") from None
    raise AnnouncerError("no JSON array in model output")


def parse_events(text: str) -> list:
    """The JSON array in the model's reply (see ``parse_events_ex``)."""
    return parse_events_ex(text)[0]


def _norm_tokens(text: str) -> list:
    return str(text).lower().translate(_PUNCT_TABLE).split()


def _as_float(v) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v))
    return float(m.group(0)) if m else None


def _mentions(text: str, needle: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])", text, re.I) is not None


def _teams_mentioned(text: str, roster: dict) -> list:
    hits = []
    for num, info in roster.items():
        if any(_mentions(text, n) for n in [str(num), *(info.get("aliases") or [])]):
            hits.append(num)
    return hits


def _resolve_team(item: dict, roster: dict) -> Optional[str]:
    raw = str(item.get("team") if item.get("team") is not None else "").strip()
    key = _team_key(raw)
    if key in roster:
        return key
    m = re.search(r"\d+", raw)
    if m and m.group(0) in roster:
        return m.group(0)
    for text in (raw, str(item.get("quote") or "")):
        if text:
            hits = _teams_mentioned(text, roster)
            if len(hits) == 1:
                return hits[0]
    return None


class _QuoteIndex:
    """Normalised transcript tokens, each pointing back at its word."""

    def __init__(self, words: list):
        self.words = words
        self.toks: list = []   # (token, word index)
        for wi, w in enumerate(words):
            for tok in _norm_tokens(w[2]):
                self.toks.append((tok, wi))

    def best(self, quote_toks: list, t_model: Optional[float]):
        """(ratio, first word, last word) of the best window, near ``t_model`` first."""
        n = len(quote_toks)
        if not n or not self.toks:
            return 0.0, None, None
        lo = max(1, int(round(n * (1 - QUOTE_LEN_SLACK))))
        hi = min(len(self.toks), max(lo, int(round(n * (1 + QUOTE_LEN_SLACK)))))
        sm = difflib.SequenceMatcher(None, autojunk=False)
        sm.set_seq2(" ".join(quote_toks))
        best_all = (0.0, None, None)
        best_near = (0.0, None, None)
        for length in range(lo, hi + 1):
            for i in range(0, len(self.toks) - length + 1):
                wa, wb = self.toks[i][1], self.toks[i + length - 1][1]
                near = t_model is not None and abs(float(self.words[wa][0]) - t_model) <= QUOTE_NEAR_S
                # A near window only has to beat the best near window so far.
                floor = best_near[0] if near else best_all[0]
                sm.set_seq1(" ".join(t for t, _ in self.toks[i:i + length]))
                if sm.real_quick_ratio() <= floor or sm.quick_ratio() <= floor:
                    continue
                r = sm.ratio()
                if r > best_all[0]:
                    best_all = (r, wa, wb)
                if near and r > best_near[0]:
                    best_near = (r, wa, wb)
        if best_near[1] is not None and best_near[0] >= QUOTE_MATCH_OK:
            return best_near
        return best_all


def link_events(raw_events: list, roster: dict, words: list) -> tuple:
    """Tie model items to roster teams and transcript words -> ``(events, dropped)``.

    An item keeps its team when it is in the roster, else takes the one roster
    team whose number or alias appears in it, else is dropped. Its quote is
    located in the transcript (best fuzzy word window, preferring +-20 s of the
    model's ``t``): ratio >= 0.6 takes that window's times (``matched: true``),
    0.5-0.6 keeps the model's ``t`` (``matched: false``), below 0.5 is dropped.
    """
    index = _QuoteIndex(words or [])
    last_t1 = float(words[-1][1]) if words else 0.0
    events: list = []
    dropped: list = []
    seen = set()
    for item in raw_events or []:
        if not isinstance(item, dict):
            dropped.append({"reason": "not an object", "raw": item})
            continue
        team = _resolve_team(item, roster)
        if team is None:
            dropped.append({"reason": "team not in roster", "raw": item})
            continue
        quote = str(item.get("quote") or "").strip()
        qtoks = _norm_tokens(quote)
        if not qtoks:
            dropped.append({"reason": "empty quote", "raw": item})
            continue
        etype = str(item.get("type") or "").strip().lower()
        if etype not in EVENT_TYPES:
            etype = "other"
        t_model = _as_float(item.get("t"))
        ratio, wa, wb = index.best(qtoks, t_model)
        if ratio < QUOTE_MATCH_KEEP or wa is None:
            dropped.append({"reason": "quote not in transcript", "raw": item})
            continue
        if ratio >= QUOTE_MATCH_OK:
            t0, t1, matched = float(words[wa][0]), float(words[wb][1]), True
        else:
            t = t_model if t_model is not None else float(words[wa][0])
            t0 = t1 = min(max(t, 0.0), last_t1)
            matched = False
        t0, t1 = round(t0, 2), round(t1, 2)
        dup_key = (team, etype, t0)
        if dup_key in seen:
            continue
        seen.add(dup_key)
        events.append({
            "t0": t0, "t1": t1, "team": team,
            "alliance": roster[team].get("alliance"),
            "type": etype, "quote": quote, "matched": matched,
        })
    events.sort(key=lambda e: e["t0"])
    return events, dropped


# --------------------------------------------------------------------------
# Judge server calls
# --------------------------------------------------------------------------

def has_audio_stream(media_path) -> bool:
    """True when ffprobe finds an audio stream in ``media_path``."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(media_path)],
            capture_output=True, text=True, timeout=30,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def judge_base_url(jev_url: Optional[str] = None) -> str:
    """``scheme://host:port`` of the local judge (from a local ``JEV_URL``)."""
    from web.judge_lifecycle import local_jev_url

    raw = local_jev_url(jev_url)
    if not raw:
        return DEFAULT_JUDGE_BASE_URL
    p = urllib.parse.urlparse(raw)
    return f"{p.scheme}://{p.hostname or '127.0.0.1'}:{p.port or 8105}"


def _http_post(url: str, body: dict, timeout: float) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read()).get("error") or ""
        except Exception:
            pass
        raise AnnouncerError(f"HTTP {e.code} from {url}: {detail or e.reason}") from None


def _call(post: PostFn, url: str, body: dict, timeout: float) -> dict:
    try:
        res = post(url, body, timeout)
    except AnnouncerError:
        raise
    except Exception as e:
        raise AnnouncerError(f"{url}: {type(e).__name__}: {e}") from e
    if not isinstance(res, dict):
        raise AnnouncerError(f"{url}: expected a JSON object, got {type(res).__name__}")
    if res.get("error"):
        raise AnnouncerError(f"{url}: {res['error']}")
    return res


def _clean_words(raw) -> list:
    out = []
    for w in raw or []:
        try:
            t0, t1, text = float(w[0]), float(w[1]), str(w[2]).strip()
        except (TypeError, ValueError, IndexError):
            continue
        if text:
            out.append([round(t0, 2), round(max(t1, t0), 2), text])
    return out


def _repeat_key(word) -> Optional[str]:
    """Normalised form for repeat detection; None when nothing is left."""
    return "".join(_norm_tokens(word[2])) or None


def collapse_repeats(words: list, min_repeats: int = 3, max_ngram: int = 8) -> tuple:
    """Drop Whisper repetition loops. Wherever the same n-gram (n = 1..max_ngram,
    compared lowercase with punctuation stripped) occurs at least ``min_repeats``
    times back to back, keep its first occurrence and drop the repeats; the
    longest n wins, scanning left to right. Tokens that normalise to nothing
    never match. Returns ``(kept_words, n_dropped)``."""
    keys = [_repeat_key(w) for w in words]
    out: list = []
    dropped = 0
    i = 0
    total = len(words)
    while i < total:
        step = 1
        for n in range(min(max_ngram, total - i), 0, -1):
            gram = keys[i:i + n]
            if None in gram:
                continue
            reps = 1
            while keys[i + reps * n:i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= min_repeats:
                out.extend(words[i:i + n])
                dropped += (reps - 1) * n
                step = reps * n
                break
        else:
            out.append(words[i])
        i += step
    return out, dropped


# Near misses: the model follows "almost/nearly means it did not happen" only
# partly (a hand-graded run left ~11/361 near misses as stuck/tipped), so a
# deterministic, no-GPU backstop demotes them to "other".
NEAR_MISS_TYPES = ("stuck", "tipped")
_ISSUE_WORDS = (r"stuck|beach\w*|high[\s-]?cent\w*|hung|hang\w*|wedg\w*|tip\w*|spill\w*"
                r"|topple\w*|flip\w*|fall\w*|heels")
_NEAR_MISS_RE = re.compile(
    r"\b(?:almost|nearly|close to|avoid(?:s|ed|ing)?)\b"
    r"(?:[\s,]+(?!(?:but|still|yet|though|however|then|and|now)\b)[\w'’-]+){0,3}?"
    r"[\s,]+(?:" + _ISSUE_WORDS + r")\b", re.I)
_ISSUE_RE = re.compile(r"\b(?:" + _ISSUE_WORDS + r")\b", re.I)


def is_near_miss(quote: str) -> bool:
    """True when ``quote`` hedges its stuck/tipped word ("almost getting stuck")
    and no other issue word is left once the hedged phrases are removed."""
    quote = quote or ""
    if not _NEAR_MISS_RE.search(quote):
        return False
    return not _ISSUE_RE.search(_NEAR_MISS_RE.sub(" ", quote))


def demote_near_misses(events: list) -> int:
    """Turn near-miss stuck/tipped events into "other", in place; returns how many.

    Records the old type in ``demoted_from``. Idempotent; other types and
    non-dict items are left alone.
    """
    n = 0
    for e in events:
        if isinstance(e, dict) and e.get("type") in NEAR_MISS_TYPES and is_near_miss(e.get("quote") or ""):
            e["demoted_from"] = e["type"]
            e["type"] = "other"
            n += 1
    return n


def _model_seconds(res: dict, wall: float) -> float:
    t = (res.get("timing") or {}).get("model_s")
    return round(float(t), 2) if isinstance(t, (int, float)) else round(wall, 2)


def extract_events(roster: dict, sentences: list, words: list, *, year: Optional[int],
                   base: str, post: PostFn, timeout: float) -> dict:
    """The Gemma step: ``/v1/generate`` on the transcript, linked to words.

    Returns ``{"events", "dropped", "llm_model", "llm_truncated", "llm_s"}``;
    with no words nothing is posted and the result is empty. Near-miss
    stuck/tipped notes come back as "other" (``demote_near_misses``). Raises
    ``AnnouncerError`` on transport/parse failure.
    """
    out = {"events": [], "dropped": [], "llm_model": None, "llm_truncated": False, "llm_s": 0.0}
    if not words:
        return out
    t = time.perf_counter()
    gen = _call(post, f"{base}/v1/generate",
                {"prompt": build_extract_prompt(roster, sentences, year=year),
                 "max_new_tokens": DEFAULT_MAX_NEW_TOKENS},
                timeout)
    out["llm_s"] = _model_seconds(gen, time.perf_counter() - t)
    out["llm_model"] = gen.get("model")
    items, truncated = parse_events_ex(gen.get("text") or "")
    out_tokens = (gen.get("usage") or {}).get("output_tokens")
    if isinstance(out_tokens, (int, float)) and out_tokens >= DEFAULT_MAX_NEW_TOKENS:
        truncated = True
    out["llm_truncated"] = bool(truncated)
    out["events"], out["dropped"] = link_events(items, roster, words)
    demote_near_misses(out["events"])
    return out


def run_for_match(media_path, roster: dict, *, event_key: str, match_key: str,
                  base_url: Optional[str] = None, timeout: float = 600.0,
                  post: Optional[PostFn] = None) -> dict:
    """Transcribe one match video and extract its announcer events (not saved).

    ``post(url, json_body, timeout) -> dict`` is injectable for tests. Raises
    ``AnnouncerError`` on transport/HTTP errors or unparseable model output.
    The doc::

        {"version": 1, "extract_version": EXTRACT_VERSION, "event_key", "match_key", "created_at", "media_path",
         "duration_s", "time_base": "video_s", "asr_model", "llm_model",
         "roster", "words": [[t0, t1, "word"]], "sentences": [{"t0", "t1", "text"}],
         "events": [{"t0", "t1", "team", "alliance", "type", "quote", "matched",
                     "demoted_from"?}],
         "dropped": [{"reason", "raw"}], "llm_truncated": bool, "timing": {"asr_s", "llm_s"}}

    ``extract_version`` is the EXTRACT_VERSION of the prompt that made ``events``.
    ``demoted_from`` (optional) is the model's original type on a stuck/tipped
    note that ``demote_near_misses`` turned into "other".
    """
    base = (base_url or judge_base_url()).rstrip("/")
    post = post or _http_post
    year = year_from_event_key(event_key)
    media = os.path.abspath(str(media_path))

    t = time.perf_counter()
    tr = _call(post, f"{base}/v1/transcribe",
               {"media_path": media, "prompt": whisper_prompt(roster, year=year), "language": "en"},
               timeout)
    asr_s = _model_seconds(tr, time.perf_counter() - t)
    words, n_repeats = collapse_repeats(_clean_words(tr.get("words")))
    sentences = sentences_from_words(words)

    ext = extract_events(roster, sentences, words, year=year, base=base, post=post, timeout=timeout)
    llm_model, llm_s, truncated = ext["llm_model"], ext["llm_s"], ext["llm_truncated"]
    events, dropped = ext["events"], ext["dropped"]

    return {
        "version": SCHEMA_VERSION,
        "extract_version": EXTRACT_VERSION,
        "event_key": event_key,
        "match_key": match_key,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "media_path": media,
        "duration_s": float(tr.get("duration_s") or 0.0),
        "time_base": "video_s",
        "asr_model": tr.get("model"),
        "llm_model": llm_model,
        "roster": roster,
        "words": words,
        "asr_repeats_dropped": n_repeats,
        "sentences": sentences,
        "events": events,
        "dropped": dropped,
        "llm_truncated": bool(truncated),
        "timing": {"asr_s": asr_s, "llm_s": llm_s},
    }


def reextract_doc(doc: dict, *, base_url: Optional[str] = None, timeout: float = 600.0,
                  post: Optional[PostFn] = None) -> dict:
    """Redo only the Gemma step on a stored doc's transcript; returns a NEW doc.

    The ASR fields (words, sentences, roster, media_path, duration_s, asr_model,
    asr_repeats_dropped, created_at, timing.asr_s) are kept; events, dropped,
    llm_model, llm_truncated, timing.llm_s and extract_version are fresh and
    ``reextracted_at`` (UTC, seconds) is set. Never calls /v1/transcribe.
    Raises ``AnnouncerError`` like ``run_for_match``.
    """
    base = (base_url or judge_base_url()).rstrip("/")
    post = post or _http_post
    event_key = doc["event_key"]
    roster = doc["roster"]
    words = doc.get("words") or []
    sentences = doc.get("sentences") or []
    ext = extract_events(roster, sentences, words, year=year_from_event_key(event_key),
                         base=base, post=post, timeout=timeout)
    new = copy.deepcopy(doc)
    new.update({
        "extract_version": EXTRACT_VERSION,
        "events": ext["events"],
        "dropped": ext["dropped"],
        "llm_model": ext["llm_model"],
        "llm_truncated": ext["llm_truncated"],
        "reextracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    new["timing"] = {**(new.get("timing") or {}), "llm_s": ext["llm_s"]}
    return new
