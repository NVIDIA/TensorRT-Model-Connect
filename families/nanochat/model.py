# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the NanoChat TensorRT bundle from a local Hugging Face snapshot."""

from pathlib import Path

from .checkpoint import Config, load_weights, parse_tokenizer, tokenizer_metadata


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("NanoChat supports text_continuation on TensorRT")
    if request.precision != "bf16" or request.quantization not in (None, "none"):
        raise ValueError("NanoChat supports unquantized BF16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nanochat does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("nanochat does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.graph_transform is not None
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.mtp_seq_len,
            )
        )
    ):
        raise ValueError("NanoChat supports single-sequence, single-device text generation")
    root = Path(request.model_dir)
    config = Config.from_json((root / "config.json").read_bytes())
    maximum = config.length if request.max_sequence_length is None else request.max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= config.length:
        raise ValueError(f"NanoChat context must be an integer from 1 to {config.length}")
    with (root / "tokenizer.pkl").open("rb") as stream:
        pattern, ranks, specials = parse_tokenizer(stream.read((1 << 20) + 1))
    weights = load_weights(root / "pytorch_model.bin", config)
    from .graph import build_engine

    serialized = build_engine(weights, config, maximum, verbose=request.verbose)
    writer.set_header(family="nanochat", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", serialized)
    writer.add_json("runtime.json", {"max_sequence_length": maximum})
    writer.add_json("tokenizer.json", tokenizer_metadata(pattern, ranks, specials))
