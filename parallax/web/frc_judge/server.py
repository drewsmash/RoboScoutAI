#!/usr/bin/env python3
"""Production local & pod HTTP server for the fine-tuned Gemma 4 E4B FRC Judge.

Speaks TypeSafe Jev's exact ``POST /v1/systemone`` wire schema (plus ``GET /healthz``)
so ``web/jev_reader.py`` routes bumper reads, 2-image lineup matching, tag checks,
and replay audits here transparently when ``JEV_URL=http://127.0.0.1:8105/v1/systemone``.

Two more endpoints serve the announcer pipeline (``web/announcer.py``):

- ``POST /v1/transcribe`` ``{"media_path", "prompt", "language"}`` decodes the
  file's audio with ffmpeg and transcribes it with Whisper (word timestamps).
  Whisper (``FRC_JUDGE_ASR_MODEL``, default ``openai/whisper-large-v3-turbo``)
  loads on the first call and stays resident (~1.6 GB fp16, 0.7-1.7 GB more while
  transcribing, ~5-8 s per match; the cache is emptied after each call).
- ``POST /v1/generate`` ``{"prompt", "max_new_tokens"}`` runs greedy free-form
  text generation with the judge's own Gemma weights.

Every endpoint takes the same lock, so the GPU runs one request at a time.

Runs inside the isolated ``.venv-gemma4`` environment (which holds ``transformers>=5.5``
for Gemma 4 without colliding with the app venv's SAM3/YOLO pins):

    .venv-gemma4/bin/python -m web.frc_judge.server --port 8105
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tarfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web.frc_judge.prompt import (  # noqa: E402
    build_choice_messages,
    pick_max_soft_tokens,
    resolve_letter_token_ids,
)

DEFAULT_MODEL = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_CANDIDATES = (
    "data/teacher/models/frc_judge_e4b_v3.tar",
    "checkpoints/frc_judge_e4b_v3_polish/last",
)
DEFAULT_ASR_MODEL = "openai/whisper-large-v3-turbo"
ASR_SAMPLE_RATE = 16000
DEFAULT_MAX_NEW_TOKENS = 1500
MAX_NEW_TOKENS_LIMIT = 4096


class BadRequest(ValueError):
    """Client error on the new endpoints: answered with HTTP 400."""


def normalise_asr_words(chunks) -> list:
    """Whisper word chunks -> ``[[t0, t1, "word"], ...]`` in transcript order.

    ``chunks`` is the pipeline's ``[{"text": " word", "timestamp": (t0, t1)}]``.
    Words are stripped and empty ones dropped. A missing ``t0`` takes the
    previous word's ``t1`` (else its ``t0``, else 0); a missing ``t1`` takes
    the next word's ``t0``, else the word's own ``t0``. Times are clamped so
    ``t0`` never goes backwards and ``t1 >= t0``, then rounded to 0.01 s.
    """
    raw: list[list] = []
    for c in chunks or []:
        if not isinstance(c, dict):
            continue
        text = str(c.get("text") or "").strip()
        if not text:
            continue
        ts = c.get("timestamp") or (None, None)
        t0 = ts[0] if len(ts) > 0 else None
        t1 = ts[1] if len(ts) > 1 else None
        raw.append([None if t0 is None else float(t0), None if t1 is None else float(t1), text])

    for i, w in enumerate(raw):
        if w[0] is None:
            if i == 0:
                w[0] = 0.0
            else:
                prev = raw[i - 1]
                w[0] = prev[1] if prev[1] is not None else prev[0]
    for i, w in enumerate(raw):
        if w[1] is None:
            w[1] = raw[i + 1][0] if i + 1 < len(raw) else w[0]

    out: list[list] = []
    last_t0 = 0.0
    for t0, t1, text in raw:
        t0 = max(float(t0), last_t0)
        t1 = max(float(t1), t0)
        last_t0 = t0
        out.append([round(t0, 2), round(t1, 2), text])
    return out


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def host_allowed(host_header: Optional[str]) -> bool:
    """True for a loopback ``Host`` header (port optional), or one listed in
    ``FRC_JUDGE_ALLOWED_HOSTS`` (comma-separated host names)."""
    host = (host_header or "").strip().lower()
    if host.startswith("["):                      # [::1]:8105
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:                    # 127.0.0.1:8105
        host = host.split(":", 1)[0]
    extra = {h.strip().lower() for h in os.environ.get("FRC_JUDGE_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return bool(host) and host in (LOOPBACK_HOSTS | extra)


def skip_encoder_attentions(whisper_model) -> None:
    """Stop Whisper's encoder from returning its attention maps.

    Word timestamps make transformers run Whisper with eager attention and
    ``output_attentions``, and the encoder then keeps all 32 layers' 1500x1500
    maps (~2.9 GB fp16 per 30 s chunk) although the timing reads only the
    decoder's cross-attention. Dropping the flag for the encoder alone gives
    identical words and times (2026cur_f1m1, 2026cabl_qm19) at a 0.7-1.7 GB
    peak instead of 3.4-4.4 GB (that peak OOM'd next to the judge), and runs
    about 4x faster (cabl qm19: 7.9 s vs 31 s)."""
    encoder = whisper_model.get_encoder()
    if getattr(encoder, "_frc_no_attn_maps", False):
        return
    forward = encoder.forward

    def forward_without_maps(*args, **kwargs):
        kwargs["output_attentions"] = False
        return forward(*args, **kwargs)

    encoder.forward = forward_without_maps
    encoder._frc_no_attn_maps = True


def decode_audio_16k(media_path: str):
    """Mono 16 kHz float32 audio of ``media_path`` via ffmpeg (empty if silent)."""
    import subprocess

    import numpy as np

    proc = subprocess.run(
        # protocol_whitelist file: a playlist/concat file cannot make ffmpeg
        # open network or other protocols.
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-i", str(media_path),
         "-vn", "-ac", "1", "-ar", str(ASR_SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()[-500:]
        raise RuntimeError(f"ffmpeg could not decode audio from {media_path}: {err}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def resolve_adapter_dir(adapter_spec: Optional[str]) -> Optional[Path]:
    """Resolve an adapter directory or packed ``.tar`` bundle to a PEFT directory.

    When ``adapter_spec`` is a ``.tar`` archive (e.g. shipped to RunPod/Vast pods
    as ``data/teacher/models/frc_judge_e4b_v3.tar``), extracts ``adapter_config.json``
    and ``adapter_model.safetensors`` atomically into a sibling directory once.
    """
    candidates: list[Path] = []
    if adapter_spec:
        p = Path(adapter_spec)
        candidates.append(p if p.is_absolute() else (REPO / p))
    else:
        for rel in DEFAULT_ADAPTER_CANDIDATES:
            candidates.append(REPO / rel)

    chosen: Optional[Path] = None
    for c in candidates:
        if c.exists():
            chosen = c
            break
    if chosen is None:
        if adapter_spec:
            raise FileNotFoundError(f"FRC Judge adapter not found: {adapter_spec}")
        return None

    if chosen.is_dir():
        return chosen

    if chosen.is_file() and chosen.suffix == ".tar":
        dest = chosen.with_suffix("")
        stamp = dest / ".tar_mtime"
        want = f"{chosen.stat().st_size}:{int(chosen.stat().st_mtime)}"
        if (dest / "adapter_config.json").is_file() and (dest / "adapter_model.safetensors").is_file():
            if stamp.is_file() and stamp.read_text().strip() == want:
                return dest
        tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
        tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(chosen, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                base = Path(m.name).name
                if base not in ("adapter_config.json", "adapter_model.safetensors"):
                    continue
                src = tf.extractfile(m)
                if src is not None:
                    (tmp / base).write_bytes(src.read())
        if not (tmp / "adapter_config.json").is_file() or not (tmp / "adapter_model.safetensors").is_file():
            raise ValueError(f"adapter archive {chosen} missing adapter_config.json / adapter_model.safetensors")
        (tmp / ".tar_mtime").write_text(want + "\n")
        if dest.exists():
            import shutil
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
        return dest

    raise ValueError(f"unsupported adapter path (expected dir or .tar): {chosen}")


def normalise_answers(answers: dict, questions: dict) -> dict:
    """Fill choice/confidence, renormalise, and check every option is present."""
    out = {}
    for qid, q in questions.items():
        a = answers.get(qid)
        if a is None:
            raise ValueError(f"backend returned no answer for question {qid!r}")
        probs = {str(k): float(v) for k, v in a["probabilities"].items()}
        missing = set(q.get("criteria", {})) - set(probs)
        if missing:
            raise ValueError(f"{qid}: backend probabilities miss options {sorted(missing)}")
        tot = sum(probs.values())
        if tot <= 0:
            raise ValueError(f"{qid}: probabilities sum to {tot}")
        probs = {k: v / tot for k, v in probs.items()}
        top = max(probs, key=probs.get)
        out[qid] = {
            "type": q.get("type", "choice"),
            "choice": top,
            "probabilities": probs,
            "confidence": probs[top],
            **{k: v for k, v in a.items() if k != "probabilities"},
        }
        if q.get("type") == "noul" and "true" in probs:
            out[qid]["noul"] = probs["true"]
    return out


class Gemma4JudgeBackend:
    """Single-forward-pass (``logits_to_keep=1``) Gemma 4 E4B choice model."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        adapter: Optional[str] = None,
        device: str = "cuda",
        max_soft_tokens: int = 280,
        load_in_4bit: bool = False,
        temperature: float = 1.0,
    ) -> None:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        try:
            from dotenv import load_dotenv
            load_dotenv(REPO / ".env")
        except Exception:
            pass

        self.torch = torch
        self.device = torch.device(device)
        self.default_soft_tokens = int(max_soft_tokens)
        self.temperature = float(temperature)
        adapter_dir = resolve_adapter_dir(adapter)

        base_name = Path(model).name if Path(model).exists() else model.rstrip("/").split("/")[-1]
        self.name = f"{base_name}+{adapter_dir.name}".lower() if adapter_dir else base_name.lower()

        token = os.environ.get("HF_TOKEN") or None
        is_local = Path(model).exists()
        try:
            self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
            local_only = True
        except Exception:
            self.processor = AutoProcessor.from_pretrained(model, token=token)
            local_only = is_local

        load_kwargs = {"dtype": torch.bfloat16, "local_files_only": local_only}
        if not local_only and token:
            load_kwargs["token"] = token
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = {"": self.device.index or 0}
        else:
            load_kwargs["device_map"] = {"": str(self.device)}

        self.model = AutoModelForMultimodalLM.from_pretrained(model, **load_kwargs)
        if adapter_dir is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            if not load_in_4bit:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.letter_ids = resolve_letter_token_ids(self.processor.tokenizer)
        self.asr_name = os.environ.get("FRC_JUDGE_ASR_MODEL") or DEFAULT_ASR_MODEL
        self._asr = None  # Whisper pipeline, loaded on the first /v1/transcribe

        if device.startswith("cuda") and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 2**30
            print(
                f"[frc_judge] loaded {self.name} (adapter={adapter_dir}, "
                f"soft_tokens={self.default_soft_tokens}, 4bit={load_in_4bit}) "
                f"GPU alloc: {alloc:.2f} GiB",
                flush=True,
            )

    def _score_question(self, state, images, question) -> tuple[dict, int]:
        torch = self.torch
        messages, option_ids, option_letters = build_choice_messages(state, images, question)
        soft_tokens = pick_max_soft_tokens(images, self.default_soft_tokens)

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        img_list = list(images.values()) if images else None
        inputs = self.processor(
            text=prompt_text,
            images=img_list,
            return_tensors="pt",
            images_kwargs={"max_soft_tokens": soft_tokens},
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        n_tokens = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
        last_logits = out.logits[0, -1, :].float()

        opt_tid = torch.tensor(
            [self.letter_ids[ltr] for ltr in option_letters],
            device=last_logits.device,
            dtype=torch.long,
        )
        opt_logits = last_logits.index_select(0, opt_tid)
        probs = torch.softmax(opt_logits / max(self.temperature, 1e-4), dim=-1).tolist()

        log_z = torch.logsumexp(last_logits, dim=-1)
        letter_mass = float(torch.exp(torch.logsumexp(opt_logits, dim=-1) - log_z).item())
        return {"probabilities": dict(zip(option_ids, probs)), "letter_mass": round(letter_mass, 4)}, n_tokens

    def answer(self, state, images, questions) -> dict:
        answers = {}
        total_tokens = 0
        for qid, q in questions.items():
            ans, n_tok = self._score_question(state, images, q)
            answers[qid] = ans
            total_tokens += n_tok
        return {"answers": answers, "input_tokens": total_tokens}

    def generate(self, prompt: str, max_new_tokens: int) -> dict:
        """Greedy free-form text generation from one user text turn."""
        torch = self.torch
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)
        n_in = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            g = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        new_ids = g[0, n_in:]
        out = self.processor.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {"text": out, "input_tokens": n_in, "output_tokens": int(new_ids.shape[0])}

    def _load_asr(self):
        if self._asr is not None:
            return self._asr
        torch = self.torch
        from transformers import pipeline

        on_cuda = self.device.type == "cuda"
        kwargs = {
            "dtype": torch.float16 if on_cuda else torch.float32,
            "device": self.device,
        }
        try:
            # Prefer the cached snapshot (no Hub round-trip), like the processor load.
            from huggingface_hub import snapshot_download
            src = snapshot_download(self.asr_name, local_files_only=True)
        except Exception:
            src = self.asr_name
        try:
            self._asr = pipeline("automatic-speech-recognition", model=src, **kwargs)
        except Exception:
            if src == self.asr_name:
                raise
            self._asr = pipeline("automatic-speech-recognition", model=self.asr_name, **kwargs)
        skip_encoder_attentions(self._asr.model)
        if on_cuda:
            alloc = torch.cuda.memory_allocated() / 2**30
            print(f"[frc_judge] loaded ASR {self.asr_name}; GPU alloc: {alloc:.2f} GiB", flush=True)
        return self._asr

    def transcribe(self, media_path: str, prompt: Optional[str], language: Optional[str]) -> dict:
        """Whisper word-level transcript of a media file's audio track."""
        torch = self.torch
        audio = decode_audio_16k(media_path)
        duration = round(len(audio) / ASR_SAMPLE_RATE, 2)
        if len(audio) == 0:
            return {"model": self.asr_name, "duration_s": duration, "words": []}
        asr = self._load_asr()
        gen_kwargs: dict = {"task": "transcribe"}
        if language:
            gen_kwargs["language"] = language
        if prompt:
            gen_kwargs["prompt_ids"] = asr.tokenizer.get_prompt_ids(
                prompt, return_tensors="pt").to(self.device)
        try:
            # batch_size 1: word timestamps force eager attention, and the
            # cross-attention maps of a batch add up next to the judge.
            res = asr(
                {"raw": audio, "sampling_rate": ASR_SAMPLE_RATE},
                chunk_length_s=30,
                stride_length_s=5,
                batch_size=1,
                return_timestamps="word",
                generate_kwargs=gen_kwargs,
                ignore_warning=True,  # chunk_length_s "experimental" log line on every call
            )
        finally:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return {
            "model": self.asr_name,
            "duration_s": duration,
            "words": normalise_asr_words(res.get("chunks")),
        }


def make_handler(backend, lock: threading.Lock):
    from PIL import Image

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") in ("/healthz", "/health"):
                self._send(200, {"ok": True, "model": backend.name})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.rstrip("/")
            if path == "/v1/systemone":
                self._systemone()
            elif path == "/v1/transcribe":
                self._json_endpoint(self._transcribe)
            elif path == "/v1/generate":
                self._json_endpoint(self._generate)
            else:
                self._send(404, {"error": "not found"})

        def _json_endpoint(self, fn):
            """Parse a JSON object body, run ``fn(req) -> (code, body)``; 400/500 on failure.

            /v1/transcribe opens a file path given in the request, so these
            endpoints refuse what a web page could send to this loopback port:
            a non-loopback Host header (DNS rebinding) gets 403 and a body that
            is not ``application/json`` (a cross-site form post; JSON needs a
            CORS preflight, which this server never answers) gets 415."""
            if not host_allowed(self.headers.get("Host")):
                self._send(403, {"error": "Host not allowed"})
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send(415, {"error": "Content-Type must be application/json"})
                return
            try:
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                except ValueError as e:
                    raise BadRequest(f"invalid JSON body: {e}") from None
                if not isinstance(req, dict):
                    raise BadRequest("body must be a JSON object")
                self._send(200, fn(req))
            except BadRequest as e:
                self._send(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def _transcribe(self, req: dict) -> dict:
            media_path = req.get("media_path")
            if not isinstance(media_path, str) or not media_path.strip():
                raise BadRequest("media_path (string) is required")
            if not Path(media_path).is_file():
                raise BadRequest(f"media_path not found: {media_path}")
            prompt = req.get("prompt")
            if prompt is not None and not isinstance(prompt, str):
                raise BadRequest("prompt must be a string or null")
            language = req.get("language", "en")
            if language is not None and not isinstance(language, str):
                raise BadRequest("language must be a string or null")
            with lock:
                t0 = time.perf_counter()
                res = backend.transcribe(media_path, prompt or None, language or None)
                dt = time.perf_counter() - t0
            return {
                "model": res["model"],
                "duration_s": float(res["duration_s"]),
                "words": res["words"],
                "timing": {"model_s": round(dt, 4)},
            }

        def _generate(self, req: dict) -> dict:
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise BadRequest("prompt (non-empty string) is required")
            raw_n = req.get("max_new_tokens")
            if raw_n is None:
                n = DEFAULT_MAX_NEW_TOKENS
            else:
                if isinstance(raw_n, bool):
                    raise BadRequest("max_new_tokens must be an integer")
                try:
                    n = int(raw_n)
                except (TypeError, ValueError):
                    raise BadRequest("max_new_tokens must be an integer") from None
            n = max(1, min(MAX_NEW_TOKENS_LIMIT, n))
            with lock:
                t0 = time.perf_counter()
                res = backend.generate(prompt, n)
                dt = time.perf_counter() - t0
            return {
                "model": backend.name,
                "text": res["text"],
                "usage": {"input_tokens": int(res.get("input_tokens") or 0),
                          "output_tokens": int(res.get("output_tokens") or 0)},
                "timing": {"model_s": round(dt, 4)},
            }

        def _systemone(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                images = {}
                for ref, asset in (req.get("assets") or {}).items():
                    if asset.get("type") != "image":
                        raise ValueError(f"asset {ref!r}: only images are supported")
                    raw = base64.b64decode(asset["data_base64"])
                    images[ref] = Image.open(io.BytesIO(raw)).convert("RGB")
                questions = req["questions"]
                t0 = time.perf_counter()
                with lock:
                    res = backend.answer(req.get("state"), images, questions)
                dt = time.perf_counter() - t0
                body = {
                    "model": backend.name,
                    "answers": normalise_answers(res["answers"], questions),
                    "usage": {"input_tokens": res.get("input_tokens"), "output_tokens": 0},
                    "timing": {"model_s": round(dt, 4)},
                }
                self._send(200, body)
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.environ.get("FRC_JUDGE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--adapter", default=os.environ.get("FRC_JUDGE_ADAPTER") or None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FRC_JUDGE_PORT", "8105")))
    ap.add_argument("--max-soft-tokens", type=int, default=280)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--load-in-4bit", "--4bit", dest="load_in_4bit", action="store_true",
                    default=os.environ.get("FRC_JUDGE_4BIT", "0") in ("1", "true", "yes"))
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    backend = Gemma4JudgeBackend(
        model=args.model,
        adapter=args.adapter,
        device=args.device,
        max_soft_tokens=args.max_soft_tokens,
        load_in_4bit=args.load_in_4bit,
        temperature=args.temperature,
    )
    dt = time.perf_counter() - t0
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(backend, threading.Lock()))
    print(
        f"[frc_judge] ready ({backend.name}) in {dt:.1f}s; "
        f"serving http://{args.host}:{args.port}/v1/systemone",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
