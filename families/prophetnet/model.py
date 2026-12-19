# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU ProphetNet FP32 bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .config import Config
from .weights import load_weights

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _tokenizer(directory: Path, config: Config) -> dict:
    vocab = (directory / "prophetnet.tokenizer").read_text(encoding="utf-8").split("\n")
    if vocab[-1] == "":
        vocab.pop()
    if len(vocab) != config.vocab or len(set(vocab)) != len(vocab) or "" in vocab:
        raise ValueError("Invalid ProphetNet WordPiece vocabulary")
    if vocab[config.pad] != "[PAD]" or not {"[SEP]", "[UNK]", "[MASK]", "[X_SEP]"}.issubset(vocab):
        raise ValueError("ProphetNet vocabulary disagrees with configured special IDs")
    return {"tokens": vocab}


def _read_config(path: Path) -> dict:
    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"Duplicate ProphetNet {path.name} field {key}")
            fields[key] = value
        return fields

    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(result, dict):
        raise ValueError(f"ProphetNet {path.name} must contain a JSON object")
    return result


def _generation_limit(directory: Path, config: Config) -> int:
    path = directory / "generation_config.json"
    if not path.is_file():
        raise ValueError("ProphetNet requires generation_config.json")
    policy = _read_config(path)
    supported = {
        "decoder_start_token_id": config.decoder_start,
        "eos_token_id": config.eos,
        "pad_token_id": config.pad,
        "early_stopping": True,
        "length_penalty": 2.0,
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
    }
    metadata = {"_from_model_config", "transformers_version", "bos_token_id", "max_length"}
    if policy.keys() - (supported.keys() | metadata):
        raise ValueError("Unsupported ProphetNet generation_config fields")
    for key, expected in supported.items():
        value = policy.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Unsupported ProphetNet generation_config value for {key}")
    length = policy.get("max_length")
    if type(length) is not int or length < 2:
        raise ValueError("ProphetNet generation_config max_length must be an integer at least 2")
    return min(length - 1, config.capacity)


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if (request.task, request.backend, request.precision) != (
        "conditional_text_generation",
        "trt",
        "fp32",
    ):
        raise ValueError("ProphetNet requires the conditional generation task, TensorRT, and FP32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("prophetnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("prophetnet does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("ProphetNet requires unquantized single-GPU batch-one execution")

    directory = Path(request.model_dir)
    config = Config.parse(
        _read_config(directory / "config.json"),
        request.max_sequence_length,
    )
    tokenizer = _tokenizer(directory, config)
    default_new_tokens = _generation_limit(directory, config)
    weights = load_weights(directory, config)
    from .graph import build_engine

    writer.set_header(family="prophetnet", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", build_engine(config, weights, "encoder", request.verbose))
    writer.add_bytes("engine.plan", build_engine(config, weights, "decoder", request.verbose))
    writer.add_json(
        "runtime.json",
        {
            "width": config.width,
            "vocab": config.vocab,
            "capacity": config.capacity,
            "pad": config.pad,
            "eos": config.eos,
            "decoder_start": config.decoder_start,
            "default_new_tokens": default_new_tokens,
        },
    )
    writer.add_json("tokenizer.json", tokenizer)
