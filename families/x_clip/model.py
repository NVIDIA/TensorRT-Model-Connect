# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an X-CLIP video relevance bundle from the safetensors checkpoint."""

from . import config as c
from .quantization import calibrate_x_clip
from .weights import load_weights

TASK = "text_video_to_relevance"


def build(request, writer):
    precision = request.precision.lower()
    if request.task != TASK or request.backend != "trt" or precision not in ("fp16", "fp32"):
        raise ValueError("X-CLIP requires text_video_to_relevance, the trt backend and fp16 or fp32")
    for name, value, expected, optional in (
        ("max_batch_size", request.max_batch_size, 1, False),
        ("tensor_parallel_size", request.tensor_parallel_size, 1, False),
        ("context_parallel_size", request.context_parallel_size, 1, False),
        ("video_num_frames", request.video_num_frames, c.FRAMES, True),
        ("image_height", request.image_height, c.IMAGE, True),
        ("image_width", request.image_width, c.IMAGE, True),
        ("max_sequence_length", request.max_sequence_length, c.TOKENS, True),
    ):
        if optional and value is None:
            continue
        if type(value) is not int or value != expected:
            raise ValueError(f"X-CLIP supports only {name}={expected}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("x_clip does not support dynamic_kv_cache")
    if (request.quantization not in (None, "none", "fp8") or request.fp32_layers
            or request.mtp_seq_len is not None
            or request.graph_transform is not None):
        raise ValueError("X-CLIP supports quantization fp8 or none and no precision overrides "
                         "or decoder options")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("x_clip does not support max_prefill_tokens")

    root = request.model_dir
    c.validate_config(c.read_json(root / "config.json"), c.read_json(root / "preprocessor_config.json"))
    with (root / "tokenizer.json").open("rb") as file:
        tokenizer = file.read(c.MAX_TOKENIZER_BYTES + 1)
    c.validate_tokenizer(tokenizer)
    weights = load_weights(root / "model.safetensors")
    from .graph import build_plan

    # fp8: the projections are quantized from the original checkpoint, so the weights
    # above stay as shipped and only the Q/DQ constants of quantized projections are new.
    quant = None
    if request.quantization == "fp8":
        quant = calibrate_x_clip(weights, c.read_json(root / "config.json"), "fp8",
                                 precision=precision)
    writer.set_header(family="x_clip", task=request.task, backend=request.backend)
    writer.add_bytes("video.plan", build_plan(weights, video=True, verbose=request.verbose,
                                              precision=precision, quant=quant))
    writer.add_bytes("scoring.plan", build_plan(weights, video=False, verbose=request.verbose,
                                                precision=precision, quant=quant))
    writer.add_bytes("tokenizer.json", tokenizer)
