# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a bidirectional Megatron-BERT encoder in fp16 (default) or FP32."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _dimension(raw: dict, key: str, default: int) -> int:
    value = raw.get(key, default)
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"{key} must be a positive int32 dimension")
    return value


@dataclass(frozen=True)
class EncoderConfig:
    """Checkpoint dimensions and numerical policy used by the engine."""

    hidden: int
    heads: int
    layers: int
    intermediate: int
    positions: int
    vocab: int
    type_vocab: int
    pad_id: int
    epsilon: float

    @classmethod
    def load(cls, model_dir: Path) -> EncoderConfig:
        """Validate the supported pre-LayerNorm checkpoint topology."""
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if raw.get("model_type") != "megatron-bert":
            raise ValueError("Megatron-BERT requires model_type='megatron-bert'")
        if any(raw.get(key, False) is not False for key in ("is_decoder", "add_cross_attention")):
            raise ValueError("Megatron-BERT supports bidirectional encoder checkpoints")
        if raw.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Megatron-BERT requires absolute position embeddings")
        if raw.get("hidden_act", "gelu") != "gelu":
            raise ValueError("Megatron-BERT requires the exact GELU activation")
        if raw.get("quantization_config"):
            raise ValueError("Megatron-BERT requires unquantized checkpoint weights")

        hidden = _dimension(raw, "hidden_size", 1024)
        heads = _dimension(raw, "num_attention_heads", 16)
        if hidden % heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        vocab = _dimension(raw, "vocab_size", 29056)
        pad_id = raw.get("pad_token_id", 0)
        if type(pad_id) is not int or not 0 <= pad_id < vocab:
            raise ValueError("pad_token_id must identify a token in the vocabulary")
        epsilon = raw.get("layer_norm_eps", 1e-12)
        if type(epsilon) not in (int, float) or not 0 < epsilon <= 1 or not math.isfinite(epsilon):
            raise ValueError("layer_norm_eps must be positive, finite, and at most one")
        return cls(
            hidden,
            heads,
            _dimension(raw, "num_hidden_layers", 24),
            _dimension(raw, "intermediate_size", 4096),
            _dimension(raw, "max_position_embeddings", 512),
            vocab,
            _dimension(raw, "type_vocab_size", 2),
            pad_id,
            float(epsilon),
        )


def _load_checkpoint(path: Path):
    import torch

    state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # AutoModel checkpoints can store the encoder bare or within a pretraining wrapper.
    roots = [root for root in ("", "bert.") if root + "embeddings.word_embeddings.weight" in state]
    if len(roots) != 1:
        raise ValueError("Expected exactly one Megatron-BERT encoder weight namespace")
    root = roots[0]
    return {name[len(root) :]: value for name, value in state.items() if name.startswith(root)}


def _validate_tokenizer(document: dict, limit: int) -> None:
    """Check the subset of WordPiece settings supported by the native tokenizer."""
    model = document["model"]
    if (
        model["type"] != "WordPiece"
        or document["pre_tokenizer"] != {"type": "BertPreTokenizer"}
        or document["padding"] is not None
        or document["truncation"] is not None
        or (document["normalizer"] or {}).get("type") != "BertNormalizer"
    ):
        raise ValueError("Unsupported Megatron-BERT WordPiece settings")
    vocab = model["vocab"]
    count = len(vocab)
    if (
        not 0 < count <= limit
        or not all(type(index) is int for index in vocab.values())
        or set(vocab.values()) != set(range(count))
        or model["unk_token"] not in vocab
    ):
        raise ValueError("WordPiece vocabulary must have contiguous IDs within the embedding table")
    max_word = model["max_input_chars_per_word"]
    if type(max_word) is not int or not 1 <= max_word <= 1024:
        raise ValueError("Invalid WordPiece maximum word length")
    seen = set()
    for token in document["added_tokens"]:
        index = token["id"]
        if (
            type(index) is not int
            or index in seen
            or not token["content"]
            or vocab.get(token["content"]) != index
            or token["special"] is not True
            or any(
                token[name] is not False
                for name in ("normalized", "single_word", "lstrip", "rstrip")
            )
        ):
            raise ValueError("WordPiece supports only raw special tokens matching the vocabulary")
        seen.add(index)


def _tokenizer(model_dir: Path, config: EncoderConfig) -> tuple[bytes, int, int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if tokenizer.pad_token_id != config.pad_id:
        raise ValueError("Megatron-BERT tokenizer padding ID disagrees with the checkpoint")
    document = tokenizer.backend_tokenizer.to_str()
    _validate_tokenizer(json.loads(document), config.vocab)
    frame = tokenizer("", add_special_tokens=True)["input_ids"]
    if frame != [tokenizer.cls_token_id, tokenizer.sep_token_id] or any(
        type(token) is not int or not 0 <= token < config.vocab for token in frame
    ):
        raise ValueError("Megatron-BERT requires valid CLS and SEP single-sequence framing")
    probe = tokenizer("text", add_special_tokens=True)
    payload = tokenizer("text", add_special_tokens=False)["input_ids"]
    if probe["input_ids"] != [frame[0], *payload, frame[1]]:
        raise ValueError("Megatron-BERT requires CLS and SEP to frame nonempty text")
    if probe["token_type_ids"] != [0] * len(probe["input_ids"]):
        raise ValueError("Megatron-BERT requires single-sequence token type zero")
    if tokenizer.truncation_side != "right":
        raise ValueError("Megatron-BERT requires right-side truncation")
    return document.encode("utf-8"), frame[0], frame[1]


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Write the family encoder, tokenizer and static shape contract into a bundle."""
    precision = str(request.precision).lower()
    if (request.family, request.task, request.backend) != (
        "megatron_bert",
        "encoding",
        "trt",
    ) or precision not in ("fp16", "fp32"):
        raise ValueError("Megatron-BERT supports encoding on the TensorRT backend at fp16 or fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Megatron-BERT requires batch size and parallel sizes of one")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.fp32_layers:
        raise ValueError("Megatron-BERT builds one precision for all layers")
    if quantization is not None and quantization != "fp8":
        raise NotImplementedError(
            f"Megatron-BERT supports quantization fp8 or none, got {quantization!r}"
        )
    if quantization == "fp8" and precision != "fp16":
        raise ValueError("Megatron-BERT FP8 needs precision fp16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("megatron_bert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("megatron_bert does not support max_prefill_tokens")
    if request.mtp_seq_len is not None:
        raise ValueError("Megatron-BERT does not have an MTP head")
    if any(
        value is not None
        for value in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("Megatron-BERT supports text input")
    config = EncoderConfig.load(request.model_dir)
    sequence_length = (
        config.positions if request.max_sequence_length is None else request.max_sequence_length
    )
    if not 2 <= sequence_length <= config.positions:
        raise ValueError("max_sequence_length must allow special tokens and fit the checkpoint")
    tokenizer, cls_id, sep_id = _tokenizer(request.model_dir, config)
    weights = _load_checkpoint(request.model_dir)

    quant = None
    if quantization == "fp8":
        from .quantization import quantize_checkpoint

        quant = quantize_checkpoint(config, weights, quantization, precision=precision)

    from .network import build_plan

    plan = build_plan(
        config, weights, sequence_length, verbose=request.verbose, precision=precision, quant=quant
    )
    writer.set_header(family="megatron_bert", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": sequence_length,
            "hidden_size": config.hidden,
            "vocab_size": config.vocab,
            "pad_id": config.pad_id,
            "cls_id": cls_id,
            "sep_id": sep_id,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_bytes("engine.plan", plan)
