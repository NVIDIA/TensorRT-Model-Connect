# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a VisualBERT pretraining bundle from a resolved local checkpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tensorrt_model_connect.model_support import ModelMetadata

from .support import PRECISIONS, TASK, describe

if TYPE_CHECKING:
    from pathlib import Path

    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_FP32_MIN_NORMAL = 2.0**-126


def _dimension(raw: dict, name: str, default: int, minimum: int = 1) -> int:
    value = raw.get(name, default)
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"Invalid VisualBERT {name}: expected an int32 dimension >= {minimum}")
    return value


@dataclass(frozen=True)
class Config:
    hidden: int
    heads: int
    layers: int
    intermediate: int
    positions: int
    vocab: int
    type_vocab: int
    visual_width: int
    epsilon: float
    tie_word_embeddings: bool

    @classmethod
    def load(cls, model_dir: Path) -> Config:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or describe(ModelMetadata(raw, {})) is None:
            raise ValueError("VisualBERT requires a VisualBertForPreTraining checkpoint")
        if raw.get("bypass_transformer", False) is not False:
            raise ValueError("VisualBERT bypass_transformer must be false")
        if raw.get("hidden_act", "gelu") != "gelu" or raw.get("quantization_config"):
            raise ValueError("VisualBERT requires exact GELU and unquantized weights")

        hidden = _dimension(raw, "hidden_size", 768)
        heads = _dimension(raw, "num_attention_heads", 12)
        if hidden % heads:
            raise ValueError("VisualBERT hidden_size must be divisible by num_attention_heads")
        epsilon = raw.get("layer_norm_eps", 1e-12)
        if type(epsilon) not in (float, int) or not _FP32_MIN_NORMAL <= epsilon <= 1:
            raise ValueError("VisualBERT layer_norm_eps must be in the normal FP32 range up to one")
        tie_word_embeddings = raw.get("tie_word_embeddings", True)
        if type(tie_word_embeddings) is not bool:
            raise ValueError("VisualBERT tie_word_embeddings must be boolean")
        return cls(
            hidden,
            heads,
            _dimension(raw, "num_hidden_layers", 12),
            _dimension(raw, "intermediate_size", 3072),
            _dimension(raw, "max_position_embeddings", 512),
            _dimension(raw, "vocab_size", 30522),
            _dimension(raw, "type_vocab_size", 2, minimum=2),
            _dimension(raw, "visual_embedding_dim", 512),
            float(epsilon),
            tie_word_embeddings,
        )


def _complete_tied_weights(weights: dict, tie_word_embeddings: bool) -> dict:
    if not tie_word_embeddings:
        return weights
    completed = weights.copy()
    # Transformers preserves separately stored tensors and recovers a shared
    # parameter from the other key when exactly one side is missing.
    for source, target in (
        ("visual_bert.embeddings.word_embeddings.weight", "cls.predictions.decoder.weight"),
        ("cls.predictions.bias", "cls.predictions.decoder.bias"),
    ):
        if source in weights and target not in weights:
            completed[target] = weights[source]
        elif target in weights and source not in weights:
            completed[source] = weights[target]
    return completed


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if (request.family, request.task, request.backend) != ("visual_bert", TASK, "trt") or (
        request.precision not in PRECISIONS
    ):
        raise ValueError("VisualBERT supports its multimodal pretraining Task on TensorRT at fp16 or fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("VisualBERT requires batch size and parallel sizes of one")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and (quantization != "fp8" or request.precision != "fp16"):
        raise ValueError("VisualBERT supports quantization none, or fp8 with precision fp16")
    if request.fp32_layers:
        raise ValueError("VisualBERT builds one precision for every layer; fp32_layers does not apply")
    if request.dynamic_kv_cache:
        raise NotImplementedError("visual_bert does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise ValueError("VisualBERT pretraining does not use draft tokens")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames)):
        raise ValueError("VisualBERT consumes region embeddings supplied by the caller")

    config = Config.load(request.model_dir)
    text_limit = config.positions if request.max_sequence_length is None else request.max_sequence_length
    if type(text_limit) is not int or not 1 <= text_limit <= config.positions:
        raise ValueError("VisualBERT max_sequence_length must be an integer within position capacity")
    region_limit = 512

    import torch

    from .network import build_plan

    # The pinned upstream archive is a PyTorch state dictionary. Do not load objects from it.
    weights = torch.load(request.model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(weights, dict):
        raise ValueError("VisualBERT checkpoint must contain a tensor state dictionary")
    weights = _complete_tied_weights(weights, config.tie_word_embeddings)
    quant_ctx = None
    if quantization is not None:
        from .quantization import build_quant_context

        quant_ctx = build_quant_context(config, weights, quantization)
    plan = build_plan(
        config,
        weights,
        text_limit,
        region_limit,
        precision=request.precision,
        quant_ctx=quant_ctx,
        verbose=request.verbose,
    )
    writer.set_header(family="visual_bert", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "text_limit": text_limit,
            "region_limit": region_limit,
            "type_vocab": config.type_vocab,
            "vocab": config.vocab,
            "visual_width": config.visual_width,
        },
    )
    writer.add_bytes("engine.plan", plan)
