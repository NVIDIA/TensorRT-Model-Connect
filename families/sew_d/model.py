# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SEW-D CTC engine and its native runtime metadata."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from . import config


def _load_weights(directory):
    expected = config.weight_shapes()
    path = directory / "model.safetensors"
    weights = {}
    with safe_open(path, framework="numpy") as checkpoint:
        names = set(checkpoint.keys())
        training_only = {"sew_d.masked_spec_embed"}
        missing = expected.keys() - names
        extra = names - expected.keys() - training_only
        if missing or extra:
            raise ValueError(
                f"SEW-D checkpoint weights: missing {sorted(missing)}, extra {sorted(extra)}"
            )
        for name, shape in expected.items():
            tensor = checkpoint.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"SEW-D weight {name} must be FP32 with shape {shape}")
            value = checkpoint.get_tensor(name)
            if not np.isfinite(value).all():
                raise ValueError(f"SEW-D weight {name} contains non-finite values")
            weights[name] = value
    return weights


def build(request, writer):
    if request.task != "speech_transcription" or request.backend != "trt":
        raise ValueError("SEW-D requires speech_transcription and backend=trt")
    precision = str(request.precision).lower()
    if precision not in ("fp16", "fp32"):
        raise ValueError("SEW-D builds fp16 or fp32")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(f"SEW-D supports quantization fp8 or none, not {quantization}")
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("SEW-D quantization=fp8 builds on the fp16 graph")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SEW-D requires one utterance and one GPU")
    unsupported = (
        request.image_height,
        request.image_width,
        request.video_num_frames,
        request.mtp_seq_len,
        request.graph_transform,
    )
    if request.dynamic_kv_cache:
        raise NotImplementedError("sew_d does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("sew_d does not support max_prefill_tokens")
    if request.fp32_layers or any(item is not None for item in unsupported):
        raise ValueError("SEW-D does not support the requested build options")

    max_samples = request.max_sequence_length
    if max_samples is None:
        max_samples = config.MAX_SAMPLES
    if type(max_samples) is not int or not config.MIN_SAMPLES <= max_samples <= config.MAX_SAMPLES:
        raise ValueError(
            f"SEW-D max_sequence_length must be in [{config.MIN_SAMPLES}, {config.MAX_SAMPLES}]"
        )

    directory = Path(request.model_dir)
    if quantization is not None:
        from . import quantization as quantization_module

        quantization_module.refuse_quantized_checkpoint(directory)
    eps, feature_eps, normalize, tokens, blank = config.resolve(directory)
    weights = _load_weights(directory)
    quant = None
    if quantization is not None:
        quant = quantization_module.quant_context(weights, quantization)
    from .graph import build_engine

    plan = build_engine(
        weights,
        eps,
        feature_eps,
        max_samples,
        verbose=request.verbose,
        precision=precision,
        quant=quant,
    )
    writer.set_header(family="sew_d", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "normalize": normalize,
            "max_samples": max_samples,
            "tokens": tokens,
            "blank": blank,
        },
    )
