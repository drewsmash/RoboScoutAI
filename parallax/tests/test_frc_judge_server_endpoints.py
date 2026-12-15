"""HTTP tests for the FRC Judge server's routes (fake backend, no GPU):
/v1/transcribe and /v1/generate (announcer), /v1/systemone and /healthz."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from web.frc_judge import server as judge_server
from web.frc_judge.server import normalise_asr_words


class FakeBackend:
    name = "fake-judge"

    def __init__(self):
        self.calls = []

    def answer(self, state, images, questions):
        self.calls.append(("answer", state, sorted(questions)))
        return {"answers": {qid: {"probabilities": {"yes": 3.0, "no": 1.0}} for qid in questions},
                "input_tokens": 12}

    def transcribe(self, media_path, prompt, language):
        self.calls.append(("transcribe", media_path, prompt, language))
        return {"model": "openai/whisper-large-v3-turbo", "duration_s": 2.5,
                "words": [[0.0, 0.4, "Hello"], [0.5, 0.9, "world."]]}

    def generate(self, prompt, max_new_tokens):
        self.calls.append(("generate", prompt, max_new_tokens))
        return {"text": "```json\n[]\n```", "input_tokens": 40, "output_tokens": 7}


class BoomBackend(FakeBackend):
    def transcribe(self, media_path, prompt, language):
        raise RuntimeError("ffmpeg could not decode audio")

    def generate(self, prompt, max_new_tokens):
        raise RuntimeError("CUDA out of memory")


def _serve(backend):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), judge_server.make_handler(backend, threading.Lock()))
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def judge():
    backend = FakeBackend()
    srv, url = _serve(backend)
    try:
        yield backend, url
    finally:
        srv.shutdown()
        srv.server_close()


def _request(url, body=None, *, raw=None, method="POST", headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


# --------------------------------------------------------------------------
# /v1/transcribe
# --------------------------------------------------------------------------

def test_transcribe_success(judge, tmp_path):
    backend, url = judge
    media = tmp_path / "m.mp4"
    media.write_bytes(b"x")
    code, body = _request(url + "/v1/transcribe", {"media_path": str(media), "prompt": "Teams: 254"})
    assert code == 200
    assert body["model"] == "openai/whisper-large-v3-turbo"
    assert body["duration_s"] == 2.5
    assert body["words"] == [[0.0, 0.4, "Hello"], [0.5, 0.9, "world."]]
    assert isinstance(body["timing"]["model_s"], float)
    # language defaults to "en"
    assert backend.calls == [("transcribe", str(media), "Teams: 254", "en")]


def test_transcribe_null_prompt_and_language(judge, tmp_path):
    backend, url = judge
    media = tmp_path / "m.mp4"
    media.write_bytes(b"x")
    code, _ = _request(url + "/v1/transcribe/", {"media_path": str(media), "prompt": None, "language": None})
    assert code == 200
    assert backend.calls == [("transcribe", str(media), None, None)]


@pytest.mark.parametrize("body", [
    {"media_path": "/definitely/not/here.mp4"},
    {},
    {"media_path": ""},
    {"media_path": 5},
    [1, 2],
])
def test_transcribe_bad_input_400(judge, body):
    backend, url = judge
    code, resp = _request(url + "/v1/transcribe", body)
    assert code == 400
    assert resp["error"]
    assert backend.calls == []


def test_transcribe_bad_prompt_type_400(judge, tmp_path):
    _, url = judge
    media = tmp_path / "m.mp4"
    media.write_bytes(b"x")
    code, _ = _request(url + "/v1/transcribe", {"media_path": str(media), "prompt": ["x"]})
    assert code == 400


def test_bad_json_body_400(judge):
    _, url = judge
    code, resp = _request(url + "/v1/generate", raw=b"{not json")
    assert code == 400 and "JSON" in resp["error"]


# --------------------------------------------------------------------------
# /v1/generate
# --------------------------------------------------------------------------

def test_generate_success(judge):
    backend, url = judge
    code, body = _request(url + "/v1/generate", {"prompt": "List events", "max_new_tokens": 200})
    assert code == 200
    assert body["model"] == "fake-judge"
    assert body["text"] == "```json\n[]\n```"
    assert body["usage"] == {"input_tokens": 40, "output_tokens": 7}
    assert isinstance(body["timing"]["model_s"], float)
    assert backend.calls == [("generate", "List events", 200)]


@pytest.mark.parametrize("given,expected", [
    (None, 1500), (0, 1), (-7, 1), (1, 1), (4096, 4096), (100000, 4096), ("300", 300), (12.9, 12),
])
def test_generate_max_new_tokens_clamped(judge, given, expected):
    backend, url = judge
    body = {"prompt": "hi"}
    if given is not None:
        body["max_new_tokens"] = given
    code, _ = _request(url + "/v1/generate", body)
    assert code == 200
    assert backend.calls[-1] == ("generate", "hi", expected)


@pytest.mark.parametrize("body", [
    {"prompt": ""}, {"prompt": "   "}, {}, {"prompt": 3},
    {"prompt": "hi", "max_new_tokens": "lots"}, {"prompt": "hi", "max_new_tokens": True},
])
def test_generate_bad_input_400(judge, body):
    backend, url = judge
    code, resp = _request(url + "/v1/generate", body)
    assert code == 400 and resp["error"]
    assert backend.calls == []


def test_backend_exceptions_are_500(tmp_path):
    srv, url = _serve(BoomBackend())
    try:
        media = tmp_path / "m.mp4"
        media.write_bytes(b"x")
        code, body = _request(url + "/v1/transcribe", {"media_path": str(media)})
        assert code == 500 and body == {"error": "RuntimeError: ffmpeg could not decode audio"}
        code, body = _request(url + "/v1/generate", {"prompt": "hi"})
        assert code == 500 and body == {"error": "RuntimeError: CUDA out of memory"}
    finally:
        srv.shutdown()
        srv.server_close()


# --------------------------------------------------------------------------
# Existing routes still work
# --------------------------------------------------------------------------

def test_unknown_path_404(judge):
    _, url = judge
    code, body = _request(url + "/v1/nope", {"prompt": "hi"})
    assert code == 404 and body == {"error": "not found"}
    code, _ = _request(url + "/v1/nope", method="GET")
    assert code == 404


def test_healthz(judge):
    _, url = judge
    code, body = _request(url + "/healthz", method="GET")
    assert code == 200 and body == {"ok": True, "model": "fake-judge"}


def test_systemone_still_routed(judge):
    backend, url = judge
    req = {
        "state": {"context": "Is this a robot?"},
        "questions": {"q1": {"type": "choice", "criteria": {"yes": "a robot", "no": "not a robot"}}},
    }
    code, body = _request(url + "/v1/systemone", req)
    assert code == 200
    assert body["model"] == "fake-judge"
    assert body["answers"]["q1"]["choice"] == "yes"
    assert body["answers"]["q1"]["probabilities"] == {"yes": 0.75, "no": 0.25}
    assert body["usage"] == {"input_tokens": 12, "output_tokens": 0}
    assert backend.calls == [("answer", {"context": "Is this a robot?"}, ["q1"])]
    # systemone keeps its old error style: any failure is a 500
    code, body = _request(url + "/v1/systemone", {"state": None})
    assert code == 500 and "KeyError" in body["error"]


# --------------------------------------------------------------------------
# normalise_asr_words
# --------------------------------------------------------------------------

def test_normalise_asr_words_basic():
    chunks = [
        {"text": " The", "timestamp": (0.0, 0.31)},
        {"text": " Poofs", "timestamp": (0.31, 0.804)},
        {"text": "   ", "timestamp": (0.9, 1.0)},
        {"text": "", "timestamp": (1.0, 1.1)},
        {"text": " are", "timestamp": (1.2, 1.4)},
    ]
    assert normalise_asr_words(chunks) == [[0.0, 0.31, "The"], [0.31, 0.8, "Poofs"], [1.2, 1.4, "are"]]


def test_normalise_asr_words_missing_times():
    chunks = [
        {"text": "first", "timestamp": (None, 0.5)},   # t0 None, no previous word -> 0
        {"text": "second", "timestamp": (None, 1.2)},  # t0 None -> previous t1
        {"text": "third", "timestamp": (1.5, None)},   # t1 None -> next t0
        {"text": "fourth", "timestamp": (2.0, 2.4)},
        {"text": "last", "timestamp": (3.0, None)},    # t1 None, no next word -> own t0
    ]
    assert normalise_asr_words(chunks) == [
        [0.0, 0.5, "first"], [0.5, 1.2, "second"], [1.5, 2.0, "third"],
        [2.0, 2.4, "fourth"], [3.0, 3.0, "last"],
    ]


def test_normalise_asr_words_keeps_chronological_order():
    chunks = [
        {"text": "a", "timestamp": (10.0, 10.5)},
        {"text": "b", "timestamp": (9.8, 10.9)},   # slightly earlier start: clamped forward
        {"text": "c", "timestamp": (11.0, 10.0)},  # t1 before t0: clamped
    ]
    out = normalise_asr_words(chunks)
    assert [w[2] for w in out] == ["a", "b", "c"]
    assert out == [[10.0, 10.5, "a"], [10.0, 10.9, "b"], [11.0, 11.0, "c"]]
    t0s = [w[0] for w in out]
    assert t0s == sorted(t0s)


def test_normalise_asr_words_empty_and_odd_input():
    assert normalise_asr_words(None) == []
    assert normalise_asr_words([]) == []
    assert normalise_asr_words(["junk", {"text": "ok"}]) == [[0.0, 0.0, "ok"]]


def test_skip_encoder_attentions_drops_the_flag_for_the_encoder_only():
    from types import SimpleNamespace

    calls = []

    def encoder_forward(*args, **kwargs):
        calls.append(kwargs)
        return "enc"

    encoder = SimpleNamespace(forward=encoder_forward)
    model = SimpleNamespace(get_encoder=lambda: encoder)
    judge_server.skip_encoder_attentions(model)
    judge_server.skip_encoder_attentions(model)          # idempotent: wraps once
    assert encoder.forward("feats", output_attentions=True, return_dict=True) == "enc"
    assert calls == [{"output_attentions": False, "return_dict": True}]


# --------------------------------------------------------------------------
# What a web page could send to the loopback port
# --------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["/v1/transcribe", "/v1/generate"])
def test_foreign_host_header_403(judge, tmp_path, path):
    """DNS rebinding: the browser sends the attacker's host name."""
    backend, url = judge
    media = tmp_path / "m.mp4"
    media.write_bytes(b"x")
    code, body = _request(url + path, {"media_path": str(media), "prompt": "hi"},
                          headers={"Host": "evil.example:8105"})
    assert code == 403 and "Host" in body["error"]
    assert backend.calls == []


@pytest.mark.parametrize("ctype", ["text/plain", "application/x-www-form-urlencoded", ""])
def test_non_json_content_type_415(judge, tmp_path, ctype):
    """A cross-site form post can't set application/json without a preflight."""
    backend, url = judge
    media = tmp_path / "m.mp4"
    media.write_bytes(b"x")
    code, _ = _request(url + "/v1/transcribe", {"media_path": str(media)},
                       headers={"Content-Type": ctype})
    assert code == 415


def test_json_content_type_with_charset_ok(judge):
    _, url = judge
    code, _ = _request(url + "/v1/generate", {"prompt": "hi"},
                       headers={"Content-Type": "application/json; charset=utf-8"})
    assert code == 200


@pytest.mark.parametrize("host,ok", [
    ("127.0.0.1:8105", True), ("localhost:8105", True), ("localhost", True),
    ("[::1]:8105", True), ("LOCALHOST:8105", True),
    ("evil.example:8105", False), ("127.0.0.1.evil.example", False), ("", False), (None, False),
])
def test_host_allowed(host, ok, monkeypatch):
    monkeypatch.delenv("FRC_JUDGE_ALLOWED_HOSTS", raising=False)
    assert judge_server.host_allowed(host) is ok


def test_host_allowed_extra_from_env(monkeypatch):
    monkeypatch.setenv("FRC_JUDGE_ALLOWED_HOSTS", "judge.internal, pod-a")
    assert judge_server.host_allowed("judge.internal:8105")
    assert judge_server.host_allowed("pod-a")
    assert not judge_server.host_allowed("evil.example")
