# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Safetensors-only upstream Transformers reference for d1-3B (trust_remote_code=False).

Uses upstream ``transformers.Lfm2VlForConditionalGeneration``, ``AutoTokenizer``, and
``AutoProcessor`` (``Lfm2VlProcessor``) strictly with ``trust_remote_code=False``,
``local_files_only=True``, and ``use_safetensors=True`` — never executing any Python file from a
downloaded checkpoint cache.
"""

import io
import itertools
import json
import math
import os
import stat
import string
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from families.d1.contract import check_release

_BOS = "<|startoftext|>"
_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
_CAP_PIXELS = 1024 * 1024


def _fallback_codes():
    """Protocol-ordered fallback option codes: A..Z, 00..99, a..z, #0..#199, AA..ZZ."""
    yield from string.ascii_uppercase
    for n in range(100):
        yield f"{n:02d}"
    yield from string.ascii_lowercase
    for n in range(200):
        yield f"#{n}"
    for pair in itertools.product(string.ascii_uppercase, repeat=2):
        yield "".join(pair)


def _read_regular_at(dir_fd: int, parts: list[str], label: str) -> bytes:
    cur_fd = dir_fd
    owned = False
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd)
            if owned:
                os.close(cur_fd)
            cur_fd = next_fd
            owned = True
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=cur_fd)
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"record path must refer to a regular file: {label!r}")
            with os.fdopen(file_fd, "rb") as handle:
                file_fd = -1
                return handle.read()
        finally:
            if file_fd >= 0:
                os.close(file_fd)
    finally:
        if owned:
            os.close(cur_fd)


def _split_relative(raw_name: str) -> list[str]:
    if not raw_name or "\x00" in raw_name:
        raise ValueError(f"record image path must be a non-empty relative path: {raw_name!r}")
    rel = Path(raw_name)
    if rel.is_absolute():
        raise ValueError(f"record image path must be relative to the record directory: {raw_name!r}")
    parts = [part for part in rel.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"record image path must stay inside the record directory: {raw_name!r}")
    return parts


def read_record(path: Path):
    from PIL import Image

    parent = path.parent if str(path.parent) else Path(".")
    dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        # Open the record and every referenced image from the exact same directory descriptor.
        record_bytes = _read_regular_at(dir_fd, [path.name], str(path))
        record = json.loads(record_bytes.decode("utf-8"))
        images = [
            Image.open(io.BytesIO(_read_regular_at(dir_fd, _split_relative(name), name))).convert("RGB")
            for name in record.get("images", [])
        ]
    finally:
        os.close(dir_fd)
    return record.get("state"), record["questions"], images


def _cap_image(image):
    from PIL import Image

    w, h = image.size
    if w * h <= _CAP_PIXELS:
        return image
    scale = math.sqrt(_CAP_PIXELS / (w * h))
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)


def _single_letter(label: str) -> str | None:
    stripped = label.strip()
    if len(stripped) == 1 and unicodedata.category(stripped).startswith("L"):
        return stripped
    return None


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def _single_ids(tokenizer, texts: list[str]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for text in texts:
        ids = _encode(tokenizer, text)
        if len(ids) == 1 and ids[0] not in seen:
            seen.add(ids[0])
            out.append(ids[0])
    return out


def _aliases(tokenizer, labels: list[str]) -> list[tuple[str, int]]:
    letters = [_single_letter(label) for label in labels]
    if labels and all(letter is not None for letter in letters):
        preferred = [letter for letter in letters if letter is not None]
    else:
        preferred = [chr(ord("A") + i) if len(labels) <= 26 else f"{i:02d}" for i in range(len(labels))]
    assigned: list[tuple[str, int]] = []
    occupied: set[int] = set()
    for primary in preferred:
        ids = _encode(tokenizer, primary)
        if len(ids) == 1 and ids[0] not in occupied:
            occupied.add(ids[0])
            assigned.append((primary, ids[0]))
            continue
        for candidate in _fallback_codes():
            cids = _encode(tokenizer, candidate)
            if len(cids) == 1 and cids[0] not in occupied:
                occupied.add(cids[0])
                assigned.append((candidate, cids[0]))
                break
        else:
            raise ValueError(f"no single-token option code left for {len(labels)} options")
    return assigned


def _image_markup(processor, count: int) -> str:
    if count == 0:
        return ""
    messages = [{"role": "user", "content": [*([{"type": "image"}] * count), {"type": "text", "text": "\x00"}]}]
    rendered = processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
    head = f"{_IM_START}user\n"
    return rendered[rendered.index(head) + len(head): rendered.index("\x00")]


def _prefix(state, processor, image_count: int) -> str:
    text = f"{_BOS}{_IM_START}user\n{_image_markup(processor, image_count)}"
    if state is None:
        return text
    body = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
    return f"{text}{body}\n\n\nQUESTION:\n"


def _suffix(tokenizer, question: dict) -> str:
    kind = question.get("type", "choice")
    body = question["instructions"]
    if kind == "choice":
        criteria = question["criteria"]
        labels = list(criteria)
        codes = _aliases(tokenizer, labels)
        lines = []
        for (code, _), label in zip(codes, labels):
            desc = criteria[label]
            text = desc if desc else label.replace("_", " ")
            lines.append(f"{code} {text}")
        body += "\n\nOptions:\n" + "\n".join(lines) + "\n\nReply with the option code only."
    elif kind == "noul":
        criteria = question.get("criteria")
        if criteria:
            yes_text = criteria.get("true", criteria.get("yes"))
            no_text = criteria.get("false", criteria.get("no"))
            body += f"\nYes: {yes_text}\nNo: {no_text}"
        body += "\n\nReply with yes or no only."
    elif kind == "score":
        criteria = question["criteria"]
        lines = [f"{i} {label}" for i, label in enumerate(criteria)]
        body += "\n\n" + "\n".join(lines) + f"\n\nReply with a single digit 0-{len(criteria) - 1} only."
    else:
        raise ValueError(f"unsupported question type {kind!r}")
    return f"{body}{_IM_END}\n{_IM_START}assistant\n"


def _readout_ids(tokenizer, question: dict) -> list[list[int]]:
    kind = question.get("type", "choice")
    if kind == "noul":
        return [_single_ids(tokenizer, ["yes", "Yes", "YES"]), _single_ids(tokenizer, ["no", "No", "NO"])]
    if kind == "score":
        return [_single_ids(tokenizer, [str(i)]) for i in range(len(question["criteria"]))]
    groups = []
    for code, token_id in _aliases(tokenizer, list(question["criteria"])):
        group = [token_id]
        for extra in _single_ids(tokenizer, [f" {code}"]):
            if extra != token_id:
                group.append(extra)
        groups.append(group)
    return groups


def _answer(question: dict, probabilities: list[float]) -> dict:
    kind = question.get("type", "choice")
    if kind == "noul":
        return {"type": "noul", "noul": probabilities[0]}
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    if kind == "score":
        criteria = question["criteria"]
        keys = [str(i) for i in range(len(criteria))]
        return {
            "type": "score",
            "score": sum(i * p for i, p in enumerate(probabilities)),
            "confidence": probabilities[best],
            "probabilities": dict(zip(keys, probabilities)),
            "legend": dict(zip(keys, criteria)),
        }
    labels = list(question["criteria"])
    return {
        "type": "choice",
        "choice": labels[best],
        "confidence": probabilities[best],
        "probabilities": dict(zip(labels, probabilities)),
    }


def _vision_inputs(processor, text: str, images: list):
    inputs = processor(text=[text], images=[images], return_tensors="pt", add_special_tokens=False)
    if "pixel_attention_mask" in inputs:
        n = int(inputs["pixel_attention_mask"].sum(1).max())
        inputs["pixel_values"] = inputs["pixel_values"][:, :n]
        inputs["pixel_attention_mask"] = inputs["pixel_attention_mask"][:, :n]
    return inputs


def capture(checkpoint: Path, record_path: Path) -> dict:
    """What upstream Hugging Face AutoTokenizer + Lfm2VlProcessor produce for one record."""
    from transformers import AutoProcessor, AutoTokenizer

    check_release(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    state, questions, raw_images = read_record(record_path)
    images = [_cap_image(img) for img in raw_images]
    parsed = list(questions.values())
    prefix = _prefix(state, processor, len(images))
    crops = []
    if len(parsed) == 1:
        text = prefix + _suffix(tokenizer, parsed[0])
        if images:
            inputs = _vision_inputs(processor, text, images)
            chain = inputs["input_ids"][0].tolist()
            for pixels, (height, width) in zip(inputs["pixel_values"], inputs["spatial_shapes"].tolist()):
                crops.append(((height, width), pixels[: height * width].float().numpy()))
        else:
            chain = _encode(tokenizer, text)
        chains = [chain]
        usage = len(chain)
    else:
        if images:
            inputs = _vision_inputs(processor, prefix, images)
            trunk = inputs["input_ids"][0].tolist()
            for pixels, (height, width) in zip(inputs["pixel_values"], inputs["spatial_shapes"].tolist()):
                crops.append(((height, width), pixels[: height * width].float().numpy()))
        else:
            trunk = _encode(tokenizer, prefix)
        chains = []
        usage = len(trunk)
        for question in parsed:
            branch = _encode(tokenizer, _suffix(tokenizer, question))
            chains.append(trunk + branch)
            usage += len(branch)
    return {
        "chains": chains,
        "input_tokens": usage,
        "readout": [_readout_ids(tokenizer, question) for question in parsed],
        "crops": crops,
    }


@dataclass
class ReferenceRunner:
    model: object
    tokenizer: object
    processor: object


def load_model(checkpoint: Path, dtype) -> ReferenceRunner:
    """Load upstream Lfm2VlForConditionalGeneration strictly from safetensors (trust_remote_code=False)."""
    from transformers import AutoProcessor, AutoTokenizer, Lfm2VlForConditionalGeneration

    check_release(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
    )
    return ReferenceRunner(model=model.to("cuda").eval(), tokenizer=tokenizer, processor=processor)


def decide(runner: ReferenceRunner, record_path: Path) -> dict:
    """Run one BF16 forward pass per question via upstream Lfm2VlForConditionalGeneration."""
    import torch
    import torch.nn.functional as F

    state, questions, raw_images = read_record(record_path)
    images = [_cap_image(img) for img in raw_images]
    prefix = _prefix(state, runner.processor, len(images))
    alone, log_probabilities, answers = {}, {}, {}
    trunk_tokens = 0
    if len(questions) > 1:
        if images:
            trunk_inputs = _vision_inputs(runner.processor, prefix, images)
            trunk_tokens = int(trunk_inputs["input_ids"].shape[1])
        else:
            trunk_tokens = len(_encode(runner.tokenizer, prefix))
    total_tokens = trunk_tokens

    with torch.inference_mode():
        for name, question in questions.items():
            suffix = _suffix(runner.tokenizer, question)
            text = prefix + suffix
            if images:
                inputs = _vision_inputs(runner.processor, text, images)
                inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}
                if len(questions) == 1:
                    total_tokens = int(inputs["input_ids"].shape[1])
                else:
                    total_tokens += len(_encode(runner.tokenizer, suffix))
            else:
                ids = _encode(runner.tokenizer, text)
                if len(questions) == 1:
                    total_tokens = len(ids)
                else:
                    total_tokens += len(_encode(runner.tokenizer, suffix))
                inputs = {"input_ids": torch.tensor([ids], dtype=torch.long, device="cuda")}
            logits = runner.model(**inputs, logits_to_keep=1).logits[0, -1].float()
            logz = F.log_softmax(logits, dim=-1)
            groups = _readout_ids(runner.tokenizer, question)
            pooled = [max(float(logz[i]) for i in group) for group in groups]
            top = max(pooled)
            weights = [math.exp(v - top) for v in pooled]
            denom = sum(weights)
            probs = [w / denom for w in weights]
            alone[name] = probs
            log_probabilities[name] = pooled
            answers[name] = _answer(question, probs)

    return {
        "alone": alone,
        "alone_log_probabilities": log_probabilities,
        "record": {"answers": answers, "usage": {"input_tokens": total_tokens, "output_tokens": 0}},
    }
