"""Gemma 4 (E2B / E4B, zero-shot or LoRA fine-tuned) backend for the Jev-wire shim.

Model:    --model HF repo or local dir (default ``google/gemma-4-E4B-it``).
          Optional extra args (via SHIM_ARGS):
            --adapter <path>          PEFT LoRA adapter dir to load on top of --model
            --max-soft-tokens <int>   Gemma 4 vision token budget (70|140|280|560|1120, default 280)
            --load-in-4bit            Load base weights in 4-bit NF4 (optional)
            --temperature <float>     Logit temperature for choice softmax (default 1.0)
            --label-suffix <str>      Append to backend.name

Readout:  Single forward pass with ``logits_to_keep=1`` and ``enable_thinking=False``
          (no generation loop). Reads the exact next-token logits for option letters
          A..Z and computes temperature-scaled softmax probabilities over the offered
          options. Also reports ``letter_mass`` (total probability mass placed on valid
          option letters vs. rest of vocabulary) as a calibration diagnostic.

Run:      scripts/decision_local/run_bench.sh .venv-gemma4/bin/python \\
              scripts/decision_local/backends/gemma4_judge.py gemma4-e4b-zs 8105 \\
              --options alliance --score
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.frc_judge.prompt import (  # noqa: E402
    build_choice_messages,
    pick_max_soft_tokens,
    resolve_letter_token_ids,
)

DEFAULT_REPO = "google/gemma-4-E4B-it"


def _extra_val(extra: list, flag: str, default=None):
    for i, tok in enumerate(extra or []):
        if tok == flag and i + 1 < len(extra):
            return extra[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def _extra_flag(extra: list, flag: str) -> bool:
    return flag in (extra or [])


class Backend:
    def __init__(self, args):
        import torch
        from dotenv import load_dotenv
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        load_dotenv(REPO / ".env")
        self.torch = torch
        self.device = torch.device(args.device)
        repo = args.model or DEFAULT_REPO
        extra = getattr(args, "extra", None) or []
        adapter_path = _extra_val(extra, "--adapter")
        self.default_soft_tokens = int(_extra_val(extra, "--max-soft-tokens", 280))
        self.temperature = float(_extra_val(extra, "--temperature", 1.0))
        self.tta_perms = max(1, int(_extra_val(extra, "--tta-perms", 1)))
        load_4bit = _extra_flag(extra, "--load-in-4bit")
        suffix = _extra_val(extra, "--label-suffix", "")

        base_name = Path(repo).name if Path(repo).exists() else repo.rstrip("/").split("/")[-1]
        if adapter_path:
            base_name = f"{base_name}+{Path(adapter_path).name}"
        if suffix:
            base_name = f"{base_name}-{suffix}"
        self.name = base_name.lower()

        token = os.environ.get("HF_TOKEN") or None
        is_local = Path(repo).exists()
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            self.processor = AutoProcessor.from_pretrained(repo, local_files_only=True)
            local_only = True
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.processor = AutoProcessor.from_pretrained(repo, token=token)
            local_only = is_local
        load_kwargs = {"dtype": torch.bfloat16, "local_files_only": local_only}
        if not local_only:
            load_kwargs["token"] = token
        if load_4bit:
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

        self.model = AutoModelForMultimodalLM.from_pretrained(repo, **load_kwargs)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            if not load_4bit:
                self.model = self.model.merge_and_unload()
        self.model.eval()

        tok = self.processor.tokenizer
        self.letter_ids = resolve_letter_token_ids(tok)
        if args.device.startswith("cuda"):
            alloc = torch.cuda.memory_allocated() / 2**30
            print(
                f"[gemma4_judge] loaded {self.name} (adapter={adapter_path}, "
                f"soft_tokens={self.default_soft_tokens}, 4bit={load_4bit}) "
                f"GPU alloc: {alloc:.2f} GiB",
                flush=True,
            )

    def _score_question_once(self, state, images, question) -> tuple[dict[str, float], float, int]:
        torch = self.torch
        messages, option_ids, option_letters = build_choice_messages(state, images, question)
        soft_tokens = pick_max_soft_tokens(images, self.default_soft_tokens)

        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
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

        # Diagnostic: how much of the full-vocab softmax fell on the valid option letters
        log_z = torch.logsumexp(last_logits, dim=-1)
        letter_mass = float(torch.exp(torch.logsumexp(opt_logits, dim=-1) - log_z).item())
        return dict(zip(option_ids, probs)), letter_mass, n_tokens

    def _score_question(self, state, images, question) -> tuple[dict, int]:
        criteria = question.get("criteria") or {}
        keys = list(criteria.keys())
        if self.tta_perms <= 1 or len(keys) <= 1:
            p, lm, nt = self._score_question_once(state, images, question)
            return {"probabilities": p, "letter_mass": round(lm, 4)}, nt

        # Cycle/reverse option permutations and average probabilities to eliminate slot bias
        n = len(keys)
        orders = [keys]
        if self.tta_perms >= 2:
            orders.append(list(reversed(keys)))
        for k in range(2, self.tta_perms):
            shift = (k * max(1, n // self.tta_perms)) % n
            orders.append(keys[shift:] + keys[:shift])

        acc = {k: 0.0 for k in keys}
        lms = []
        tot_tok = 0
        for order in orders:
            q_perm = dict(question, criteria={k: criteria[k] for k in order})
            p, lm, nt = self._score_question_once(state, images, q_perm)
            for k in keys:
                acc[k] += p[k]
            lms.append(lm)
            tot_tok += nt
        inv = 1.0 / len(orders)
        avg = {k: acc[k] * inv for k in keys}
        return {"probabilities": avg, "letter_mass": round(sum(lms) * inv, 4)}, tot_tok

    def answer(self, state, images, questions):
        answers = {}
        total_tokens = 0
        for qid, q in questions.items():
            ans, n_tok = self._score_question(state, images, q)
            answers[qid] = ans
            total_tokens += n_tok
        return {"answers": answers, "input_tokens": total_tokens}
