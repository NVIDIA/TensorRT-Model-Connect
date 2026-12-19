# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU VaultGemma text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, read_config, read_json, tensor_shapes
from .tokenizer import export_tokenizer
from .weights import load_weights


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("VaultGemma requires TensorRT and the text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("vaultgemma does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("vaultgemma does not support max_prefill_tokens")
    if (
        request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.graph_transform,
                request.mtp_seq_len,
            )
        )
    ):
        raise ValueError("VaultGemma supports one unquantized BF16 sequence with fixed KV")
    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    tokenizer = export_tokenizer(directory, config)
    weights = load_weights(directory, tensor_shapes(config))

    from .graph import build_engine

    plan = build_engine(config, weights, request.verbose)
    writer.set_header(family="vaultgemma", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "layers": config.layers,
            "kv_heads": config.kv_heads,
            "head_dim": config.head_dim,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "bos": config.bos,
            "eos": config.eos,
        },
    )
