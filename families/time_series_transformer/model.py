# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the fixed Tourism Monthly encoder and causal decoder."""

import json
from pathlib import Path

CONTEXT = HORIZON = 24
HIDDEN = 26
HEADS = 2
FFN = 32
LAYERS = 2
CATEGORY_COUNT = 366
CATEGORY_WIDTH = 6
LAGS = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 23, 24, 25, 35, 36, 37]
PAST = CONTEXT + max(LAGS)
NUMERIC_FEATURES = len(LAGS) + 5

_PROFILE = {
    "model_type": "time_series_transformer",
    "architectures": ["TimeSeriesTransformerForPrediction"],
    "is_encoder_decoder": True,
    "input_size": 1,
    "context_length": CONTEXT,
    "prediction_length": HORIZON,
    "d_model": HIDDEN,
    "encoder_layers": LAYERS,
    "decoder_layers": LAYERS,
    "encoder_attention_heads": HEADS,
    "decoder_attention_heads": HEADS,
    "encoder_ffn_dim": FFN,
    "decoder_ffn_dim": FFN,
    "feature_size": NUMERIC_FEATURES + CATEGORY_WIDTH,
    "num_time_features": 2,
    "num_dynamic_real_features": 0,
    "num_static_categorical_features": 1,
    "num_static_real_features": 1,
    "cardinality": [CATEGORY_COUNT],
    "embedding_dimension": [CATEGORY_WIDTH],
    "scaling": True,
    "distribution_output": "student_t",
    "activation_function": "gelu",
    "lags_sequence": LAGS,
}

_SCALER_DEFAULTS = {
    "default_scale": None,
    "minimum_scale": 1e-10,
    "scaling_dim": 1,
    "keepdim": True,
}


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate checkpoint config key: {key}")
        value[key] = item
    return value


def _same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def validate_config(path):
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(config, dict):
        raise ValueError("checkpoint config must be an object")
    for key, expected in _PROFILE.items():
        if not _same_value(config.get(key), expected):
            raise ValueError(f"unsupported checkpoint config field: {key}")
    for key, expected in _SCALER_DEFAULTS.items():
        if not _same_value(config.get(key, expected), expected):
            raise ValueError(f"unsupported checkpoint scaler field: {key}")


def weight_shapes():
    shapes = {"model.embedder.embedders.0.weight": (CATEGORY_COUNT, CATEGORY_WIDTH)}

    def linear(prefix, inputs, outputs, *, bias=True):
        shapes[prefix + ".weight"] = (outputs, inputs)
        if bias:
            shapes[prefix + ".bias"] = (outputs,)

    def norm(prefix):
        for kind in ("weight", "bias"):
            shapes[f"{prefix}.{kind}"] = (HIDDEN,)

    for name in ("encoder", "decoder"):
        stack = f"model.{name}"
        linear(stack + ".value_embedding.value_projection", 27, HIDDEN, bias=False)
        shapes[stack + ".embed_positions.weight"] = (CONTEXT + HORIZON, HIDDEN)
        norm(stack + ".layernorm_embedding")
        for layer in range(LAYERS):
            prefix = f"{stack}.layers.{layer}"
            for attention in ("self_attn", "encoder_attn"):
                if name == "encoder" and attention == "encoder_attn":
                    continue
                for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    linear(f"{prefix}.{attention}.{projection}", HIDDEN, HIDDEN)
                norm(f"{prefix}.{attention}_layer_norm")
            linear(prefix + ".fc1", HIDDEN, FFN)
            linear(prefix + ".fc2", FFN, HIDDEN)
            norm(prefix + ".final_layer_norm")
    for index in range(3):
        linear(f"parameter_projection.proj.{index}", HIDDEN, 1)
    return shapes


def load_weights(path):
    import numpy as np
    from safetensors import safe_open

    expected = weight_shapes()
    with safe_open(path, framework="np") as checkpoint:
        if set(checkpoint.keys()) != expected.keys():
            raise ValueError("checkpoint tensor names do not match the Tourism Monthly profile")
        for name, shape in expected.items():
            tensor = checkpoint.get_slice(name)
            if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"invalid checkpoint dtype or shape for {name}")
        weights = {name: checkpoint.get_tensor(name) for name in expected}
    for name, weight in weights.items():
        if not np.isfinite(weight).all():
            raise ValueError(f"nonfinite checkpoint weight: {name}")
    return weights


def build(request, writer):
    if (
        request.task != "conditional_time_series_forecast"
        or request.precision != "fp32"
        or request.backend != "trt"
    ):
        raise ValueError("Time Series Transformer requires FP32 conditional forecasting on TRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("Time Series Transformer supports one series on one device")
    if request.max_sequence_length not in (None, PAST):
        raise ValueError("Time Series Transformer requires 61 history steps")
    if request.dynamic_kv_cache:
        raise NotImplementedError("time_series_transformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("time_series_transformer does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("unsupported build option for Time Series Transformer")

    root = Path(request.model_dir)
    validate_config(root / "config.json")
    weights = load_weights(root / "model.safetensors")

    from .graph import compile_engine

    writer.set_header(family="time_series_transformer", task=request.task, backend=request.backend)
    writer.add_bytes(
        "encoder.plan", compile_engine(weights, decoder=False, verbose=request.verbose)
    )
    writer.add_bytes("decoder.plan", compile_engine(weights, decoder=True, verbose=request.verbose))
