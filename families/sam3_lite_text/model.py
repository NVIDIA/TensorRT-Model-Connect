# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the family-owned FP32 image, MobileCLIP and segmentation engines."""

import json
from pathlib import Path
from safetensors.numpy import load_file
from . import quantization as quant
from .engines import compile_vision, compile_core
from .text_encoder import compile_text


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("sam3_lite_text does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("sam3_lite_text does not support max_prefill_tokens")
    if (
        request.task != "text_prompted_segmentation"
        or request.precision not in ("fp16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError(
            "sam3_lite_text requires text_prompted_segmentation, FP16 or FP32 and backend=trt"
        )
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"sam3_lite_text does not support {name}")
    if request.max_sequence_length not in (None, 32):
        raise ValueError("sam3_lite_text requires 32-token text inputs")
    if request.image_height not in (None, 1008) or request.image_width not in (None, 1008):
        raise ValueError("sam3_lite_text requires 1008x1008 RGB images")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in quant.SUPPORTED:
        raise NotImplementedError(
            f"sam3_lite_text supports quantization {quant.SUPPORTED}, got {quantization!r}"
        )
    from transformers import Sam3LiteTextConfig

    root = Path(request.model_dir)
    c = Sam3LiteTextConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "sam3_lite_text"
        or not c["text_config"]["use_repmixer_blocks"]
        or c["text_config"]["max_position_embeddings"] != 77
        or c["text_config"]["hidden_act"] != "gelu"
        or c["vision_config"]["backbone_config"]["image_size"] != 1008
        or c["detr_decoder_config"]["num_queries"] != 200
    ):
        raise ValueError("sam3_lite_text unsupported text or image profile")
    for part in ["detr_encoder_config", "detr_decoder_config"]:
        if c[part]["hidden_act"] != "relu":
            raise ValueError("sam3_lite_text requires the published decoder activations")
    ip = json.loads((root / "processor_config.json").read_text())["image_processor"]
    if (
        ip.get("image_mean") != [0.5] * 3
        or ip.get("image_std") != [0.5] * 3
        or not ip.get("do_rescale")
        or not ip.get("do_normalize")
    ):
        raise ValueError("sam3_lite_text unsupported image normalization")
    weights = load_file(str(root / "model.safetensors"))
    quant_ctx = (
        None
        if quantization is None
        else quant.calibrate(c["text_config"], weights, quantization)
    )
    writer.set_header(family="sam3_lite_text", task=request.task, backend=request.backend)
    writer.add_bytes(
        "vision.plan", compile_vision(root, c, request.verbose, precision=request.precision)
    )
    writer.add_bytes(
        "text.plan", compile_text(weights, c, request.verbose, quant_ctx=quant_ctx)
    )
    writer.add_bytes(
        "core.plan", compile_core(root, c, request.verbose, precision=request.precision)
    )
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            image_size=1008,
            text_length=32,
            num_queries=200,
            hidden_size=c["detr_encoder_config"]["hidden_size"],
            mask_size=288,
            fpn_shapes=c["vision_config"]["backbone_feature_sizes"],
            score_threshold=0.3,
            mask_threshold=0.5,
        ),
    )
