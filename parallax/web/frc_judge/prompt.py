"""Shared prompt formatting and SystemOne <-> Gemma 4 choice readout utilities.

Used identically by:
  - web/frc_judge/server.py                          (production local & pod server)
  - scripts/decision_local/backends/gemma4_judge.py  (bumper_crop_bench shim)
  - scripts/frc_judge/build_dataset.py               (multi-task SFT dataset)
  - scripts/frc_judge/train.py                       (LoRA / QLoRA fine-tuning)
"""
from __future__ import annotations

import json
import string
from typing import Any, Sequence

OPTION_LETTERS = string.ascii_uppercase  # A..Z (26 options max)


def _state_context(state: Any, image_refs: Sequence[str]) -> tuple[dict[str, str], str]:
    """Extract (ref -> label_name, context_text) from a SystemOne state."""
    ref_names: dict[str, str] = {}
    if isinstance(state, str):
        return ref_names, state.strip()
    if not isinstance(state, dict):
        return ref_names, str(state)
    context = ""
    extra = {}
    img_set = set(image_refs)
    for k, v in state.items():
        if k == "context" and isinstance(v, str):
            context = v.strip()
        elif isinstance(v, str) and v in img_set:
            ref_names[v] = k
        else:
            extra[k] = v
    if extra:
        extra_s = json.dumps(extra, ensure_ascii=False, sort_keys=True)
        context = f"{context}\nState: {extra_s}".strip() if context else f"State: {extra_s}"
    return ref_names, context


def build_choice_messages(
    state: Any,
    images: dict[str, Any],
    question: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Build Gemma 4 chat messages for one SystemOne choice question.

    Returns ``(messages, option_ids, option_letters)`` where ``option_letters[i]``
    ('A', 'B', ...) corresponds to ``option_ids[i]`` in ``question["criteria"]`` order.
    """
    criteria: dict[str, str] = question.get("criteria") or {}
    option_ids = list(criteria.keys())
    if not option_ids:
        raise ValueError("choice question has empty criteria")
    if len(option_ids) > len(OPTION_LETTERS):
        raise ValueError(f"too many options ({len(option_ids)} > {len(OPTION_LETTERS)})")
    option_letters = list(OPTION_LETTERS[: len(option_ids)])

    image_refs = list(images.keys())
    ref_names, context = _state_context(state, image_refs)

    content: list[dict[str, Any]] = []
    for ref in image_refs:
        label = ref_names.get(ref, ref)
        if len(image_refs) > 1 or label != "crop":
            content.append({"type": "text", "text": f"`{label}`:"})
        content.append({"type": "image", "image": images[ref]})

    instructions = (question.get("instructions") or "").strip()
    opt_lines = [f"{ltr}) {criteria[oid]}" for ltr, oid in zip(option_letters, option_ids)]
    text_parts = []
    if context:
        text_parts.append(context)
    if instructions:
        text_parts.append(f"Question: {instructions}")
    text_parts.append("Options:\n" + "\n".join(opt_lines))
    text_parts.append(
        f"Answer with ONLY a single letter from {option_letters[0]} to {option_letters[-1]}."
    )
    content.append({"type": "text", "text": "\n\n".join(text_parts)})

    messages = [{"role": "user", "content": content}]
    return messages, option_ids, option_letters


def resolve_letter_token_ids(tokenizer, letters: Sequence[str] = OPTION_LETTERS) -> dict[str, int]:
    """Map each single uppercase letter to its exact single token id."""
    out: dict[str, int] = {}
    for ltr in letters:
        ids = tokenizer.encode(ltr, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"letter {ltr!r} tokenized to {ids} (expected 1 token)")
        out[ltr] = int(ids[0])
    return out


def pick_max_soft_tokens(images: dict[str, Any], default: int = 280) -> int:
    """Choose Gemma 4's image token budget based on image count & mosaic size.

    Single bumper/tag crops use ``default`` (e.g. 280); wide multi-tile lineup
    cards (>= 1000 px on a side) get 560 so small robot tiles stay crisp.
    """
    if not images:
        return default
    max_side = max(max(im.size) for im in images.values())
    if len(images) >= 2 and max_side >= 1000:
        return max(default, 560)
    return default
