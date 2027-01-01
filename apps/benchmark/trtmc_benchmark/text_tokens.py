# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tokenize a testcase's text with its checkpoint tokenizer, before the worker starts.

Some runtimes take token IDs only; their E2E tests tokenize the test text with
the pinned checkpoint's tokenizer. A testcase states the same text under
``inputs.tokenize`` instead of a long ID list:

- ``true`` or ``{}``: tokenize the testcase prompt (``prompt``, ``prompt_repeat``,
  ``prompt_file`` or the first E2E text) and send its token IDs.
- ``text`` and optional ``text_pair``: a string, or a list of strings and
  ``{"text": ..., "repeat": N}`` parts joined in order (long inputs).
- ``truncate``: keep only the first this many tokens, as E2E tests that cut a
  long passage to the model's sequence length do.
- ``length``: pad to exactly this many tokens with the pad token (attention
  mask and segment ID 0), as E2E tests that fix the sequence length do.
- ``drop_space_before_mask``: drop a lone word-boundary piece right before a
  mask token, so the mask replaces a word-initial piece.
- ``outputs``: request fields to fill, from ``token_ids``, ``attention_mask``,
  ``segment_ids`` and ``prediction_positions`` (mask token positions);
  default ``["token_ids"]``.

Tokenization runs when the case resolves, outside the timed calls. A missing
tokenizer (no local checkpoint files) is a case error, so the case is skipped
and reported.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from .task_adapters import _semantic_prompt
from .types import BenchmarkError, ModelDescriptor

TOKENIZER_SOURCE = "checkpoint tokenizer"
_OUTPUTS = ("token_ids", "attention_mask", "segment_ids", "prediction_positions")
_SPEC_FIELDS = {"text", "text_pair", "truncate", "length", "drop_space_before_mask", "outputs"}
_MAX_TEXT_BYTES = 16 * 1024 * 1024


def tokenize_spec(testcase: Mapping[str, Any]) -> Mapping[str, Any] | None:
    inputs = testcase.get("inputs")
    if not isinstance(inputs, Mapping) or "tokenize" not in inputs:
        return None
    spec = inputs["tokenize"]
    if spec is True:
        return {}
    if not isinstance(spec, Mapping):
        raise BenchmarkError("inputs.tokenize must be true or an object")
    unknown = sorted(set(spec) - _SPEC_FIELDS)
    if unknown:
        raise BenchmarkError(f"inputs.tokenize has unknown fields: {', '.join(unknown)}")
    return spec


def tokenized_testcase(
    model: ModelDescriptor, testcase: Mapping[str, Any], root: Path
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """The testcase with ``inputs.tokenize`` replaced by the fields it makes."""
    spec = tokenize_spec(testcase)
    if spec is None:
        return testcase, ()
    outputs = _outputs(spec.get("outputs", ["token_ids"]))
    inputs = {key: value for key, value in testcase["inputs"].items() if key != "tokenize"}
    for name in outputs:
        if name in inputs or name in testcase:
            raise BenchmarkError(f"inputs.tokenize makes {name}; remove the explicit {name}")
    if "token_ids" in outputs and testcase.get("input", "token_ids") != "token_ids":
        raise BenchmarkError('inputs.tokenize sends token_ids; it conflicts with "input"')
    if "text" in spec:
        text = _text(spec["text"], "text")
    else:
        text = _semantic_prompt(testcase, root)
    pair = _text(spec["text_pair"], "text_pair") if "text_pair" in spec else None
    values = _encode(_tokenizer(model), text, pair, spec)
    case = {**testcase, "inputs": {**inputs, **{name: values[name] for name in outputs}}}
    if "token_ids" in outputs:
        # The testcase keeps its text for the E2E test; the runtime gets the IDs.
        case["input"] = "token_ids"
    return case, outputs


def _outputs(value: Any) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(name not in _OUTPUTS for name in value)
        or len(set(value)) != len(value)
    ):
        raise BenchmarkError(f"inputs.tokenize.outputs must list distinct fields of {', '.join(_OUTPUTS)}")
    return tuple(value)


def _text(value: Any, name: str) -> str:
    parts = value if isinstance(value, list) else [value]
    pieces: list[str] = []
    size = 0
    for part in parts:
        if isinstance(part, str):
            text, repeat = part, 1
        elif isinstance(part, Mapping) and set(part) <= {"text", "repeat"}:
            text, repeat = part.get("text"), part.get("repeat", 1)
        else:
            raise BenchmarkError(f"inputs.tokenize.{name} parts must be strings or {{text, repeat}}")
        if not isinstance(text, str) or type(repeat) is not int or repeat < 0:
            raise BenchmarkError(f"inputs.tokenize.{name} part needs a string and a count >= 0")
        size += len(text.encode("utf-8")) * repeat
        if size > _MAX_TEXT_BYTES:
            raise BenchmarkError(f"inputs.tokenize.{name} exceeds 16 MiB")
        pieces.append(text * repeat)
    joined = "".join(pieces)
    if not joined:
        raise BenchmarkError(f"inputs.tokenize.{name} is empty")
    return joined


@lru_cache(maxsize=8)
def _load_tokenizer(hf_id: str, revision: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise BenchmarkError("inputs.tokenize requires transformers") from error
    options = {"revision": revision or None, "local_files_only": True}
    try:
        return AutoTokenizer.from_pretrained(hf_id, **options)
    except Exception as error:  # noqa: BLE001 - any loader failure means no local tokenizer
        try:
            return _model_type_tokenizer(hf_id, options)
        except Exception:  # noqa: BLE001 - report the AutoTokenizer failure
            pass
        raise BenchmarkError(
            f"checkpoint tokenizer of {hf_id}@{revision or 'main'} is not available locally: "
            f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
        ) from error


def _model_type_tokenizer(hf_id: str, options: Mapping[str, Any]) -> Any:
    """The tokenizer class Transformers registers for the checkpoint's model_type.

    A checkpoint config may spell its tokenizer_class differently from the
    Transformers class (CPMAntTokenizer, CpmAntTokenizer); AutoTokenizer then
    finds no class.
    """
    from huggingface_hub import hf_hub_download
    from transformers.models.auto.tokenization_auto import (
        TOKENIZER_MAPPING_NAMES,
        tokenizer_class_from_name,
    )

    config = json.loads(Path(hf_hub_download(hf_id, "config.json", **options)).read_text(encoding="utf-8"))
    names = TOKENIZER_MAPPING_NAMES.get(config.get("model_type", ""))
    for name in names if isinstance(names, tuple) else (names,):
        tokenizer_class = tokenizer_class_from_name(name) if name else None
        if tokenizer_class is not None:
            return tokenizer_class.from_pretrained(hf_id, **options)
    raise BenchmarkError("no tokenizer class for the checkpoint model_type")


def _tokenizer(model: ModelDescriptor) -> Any:
    if not model.hf_id:
        raise BenchmarkError("inputs.tokenize requires a manifest hf_id")
    return _load_tokenizer(model.hf_id, model.hf_revision)


def _encode(tokenizer: Any, text: str, pair: str | None, spec: Mapping[str, Any]) -> dict[str, list[int]]:
    encoded = tokenizer(
        text, pair, add_special_tokens=True, return_attention_mask=True, return_token_type_ids=True
    )
    ids = [int(value) for value in encoded["input_ids"]]
    mask = [int(value) for value in encoded.get("attention_mask") or [1] * len(ids)]
    segments = [int(value) for value in encoded.get("token_type_ids") or [0] * len(ids)]
    if "truncate" in spec:
        keep = spec["truncate"]
        if type(keep) is not int or keep < 1:
            raise BenchmarkError("inputs.tokenize.truncate must be a positive integer")
        ids, mask, segments = ids[:keep], mask[:keep], segments[:keep]
    mask_id = getattr(tokenizer, "mask_token_id", None)
    drop = spec.get("drop_space_before_mask", False)
    if not isinstance(drop, bool):
        raise BenchmarkError("inputs.tokenize.drop_space_before_mask must be a boolean")
    if drop and mask_id is not None:
        boundary = _word_boundary_id(tokenizer)
        if boundary is not None:
            for index in range(len(ids) - 1, 0, -1):
                if ids[index] == mask_id and ids[index - 1] == boundary:
                    for values in (ids, mask, segments):
                        del values[index - 1]
    positions = [index for index, token in enumerate(ids) if token == mask_id] if mask_id is not None else []
    if "length" in spec:
        length = spec["length"]
        if type(length) is not int or length < 1:
            raise BenchmarkError("inputs.tokenize.length must be a positive integer")
        padding = length - len(ids)
        if padding < 0:
            raise BenchmarkError(f"tokenized text has {len(ids)} tokens, more than length {length}")
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if padding and pad_id is None:
            raise BenchmarkError("inputs.tokenize.length needs a tokenizer pad token")
        ids += [int(pad_id)] * padding
        mask += [0] * padding
        segments += [0] * padding
    if "prediction_positions" in spec.get("outputs", ()) and not positions:
        raise BenchmarkError("inputs.tokenize found no mask token for prediction_positions")
    return {
        "token_ids": ids,
        "attention_mask": mask,
        "segment_ids": segments,
        "prediction_positions": positions,
    }


def _word_boundary_id(tokenizer: Any) -> int | None:
    """The ID of a lone word-boundary piece (SentencePiece metaspace), if any."""
    value = tokenizer.convert_tokens_to_ids("▁")
    unknown = getattr(tokenizer, "unk_token_id", None)
    return None if value is None or value == unknown else int(value)
