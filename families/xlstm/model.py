# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from .config import Config

PRECISIONS = ("bf16", "fp32")


def build(request, writer):
    if (request.family, request.task, request.backend) != (
        "xlstm",
        "text_continuation",
        "trt",
    ) or request.precision not in PRECISIONS:
        raise ValueError("xlstm builds bf16 or FP32 TensorRT bundles for text_continuation")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("xlstm requires batch size one and a single device")
    if (
        any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.mtp_seq_len,
            )
        )
        or request.fp32_layers
    ):
        raise ValueError("xlstm does not support the supplied build options")
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError("xlstm builds unquantized or with --quantization fp8")
    quantized = request.quantization == "fp8"
    if quantized and request.precision != "bf16":
        raise ValueError("xlstm FP8 quantization builds with --precision bf16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("xlstm does not support dynamic_kv_cache")
    limit = request.max_sequence_length if request.max_sequence_length is not None else 2048
    if not 2 <= limit < 2**31:
        raise ValueError("xlstm requires a sequence length from 2 to INT32_MAX")

    from .network import build_plan

    directory = request.model_dir
    config = Config.from_hf(json.loads((directory / "config.json").read_text()))
    tokenizer = (directory / "tokenizer.json").read_bytes()
    writer.set_header(family="xlstm", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "layers": config.layers,
            "heads": config.heads,
            "query_head": config.query_head,
            "value_head": config.value_head,
            "vocab": config.vocab,
            "bos": config.bos,
            "eos": config.eos,
            "prepend_bos": config.prepend_bos,
            "max_sequence_length": limit,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
    input_scales = None
    if quantized:
        from .quantization import calibrate

        input_scales = calibrate(directory, config)
    plan = build_plan(
        directory, config, request.verbose, precision=request.precision, input_scales=input_scales
    )
    writer.add_bytes("engine.plan", plan)
