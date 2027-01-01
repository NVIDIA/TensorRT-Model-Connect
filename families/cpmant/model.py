# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPM-Ant builder for single-GPU fp16 or FP32 text continuation."""

from __future__ import annotations

import json
from pathlib import Path

from .checkpoint import Config, load_weights

_MAX_CAPACITY = 2048
PRECISIONS = ("fp16", "fp32")


def vocabulary(path: Path, config: Config) -> list[str]:
    with path.open(encoding="utf-8") as file:
        tokens = [line.removesuffix("\n") for line in file]
    if len(tokens) != config.vocab_size or len(tokens) != len(set(tokens)):
        raise ValueError("CPM-Ant vocabulary does not match the checkpoint size")
    if (
        tokens[0] != "<pad>"
        or tokens[config.bos_token_id] != "<s>"
        or tokens[config.eos_token_id] != "</s>"
        or "</_>" not in tokens
        or "</n>" not in tokens
    ):
        raise ValueError("CPM-Ant vocabulary does not match the checkpoint special tokens")
    words = {"</_>": " ", "</n>": "\n"}
    return [words.get(token, token) for token in tokens]


def build(request, writer) -> None:
    if (
        request.task != "text_continuation"
        or request.backend != "trt"
        or request.precision not in PRECISIONS
    ):
        raise ValueError("CPM-Ant requires text_continuation, TensorRT and fp16 or FP32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("CPM-Ant runs on a single GPU with batch size 1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cpmant does not support dynamic_kv_cache")
    if request.quantization not in (None, "none", "fp8") or request.fp32_layers:
        raise ValueError("CPM-Ant builds unquantized or with --quantization fp8")
    quantized = request.quantization == "fp8"
    if quantized and request.precision != "fp16":
        raise ValueError("CPM-Ant FP8 quantization builds with --precision fp16")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("CPM-Ant accepts only text sequence build options")

    model_dir = Path(request.model_dir)
    config = Config.from_dict(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = _MAX_CAPACITY
    if type(capacity) is not int or not config.prompt_length < capacity <= _MAX_CAPACITY:
        raise ValueError(
            f"CPM-Ant max_sequence_length must be in [{config.prompt_length + 1}, {_MAX_CAPACITY}]"
        )
    tokens = vocabulary(model_dir / "vocab.txt", config)

    from .graph import build_engine

    weights = load_weights(model_dir, config)
    input_scales = None
    if quantized:
        import tensorrt as trt
        from transformers import CpmAntTokenizer

        from .quantization import calibrate_input_scales

        logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
        tokenizer = CpmAntTokenizer(str(model_dir / "vocab.txt"))
        input_scales = calibrate_input_scales(config, weights, capacity, tokenizer, logger)
    plan = build_engine(
        config,
        weights,
        capacity=capacity,
        verbose=bool(request.verbose),
        precision=request.precision,
        input_scales=input_scales,
    )
    del weights
    writer.set_header(family="cpmant", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "head_dim": config.dim_head,
            "max_cache_length": capacity,
            "precision": request.precision,
            "prompt_length": config.prompt_length,
            "bos_token_id": config.bos_token_id,
            "eos_token_id": config.eos_token_id,
        },
    )
    writer.add_json("vocabulary.json", tokens)
