# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published LongT5 safetensors names and shapes."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import LongT5Config


ENCODER_ATTENTION = "TransientGlobalSelfAttention"


def weight_layout(config: LongT5Config) -> dict[str, tuple[int, ...]]:
    hidden, width = config.hidden, config.attention_width
    layout = {
        "shared.weight": (config.vocab, hidden),
        "lm_head.weight": (config.vocab, hidden),
        "encoder.final_layer_norm.weight": (hidden,),
        "decoder.final_layer_norm.weight": (hidden,),
    }

    def attention(prefix: str, name: str) -> None:
        layout[f"{prefix}.layer_norm.weight"] = (hidden,)
        for proj in ("q", "k", "v"):
            layout[f"{prefix}.{name}.{proj}.weight"] = (width, hidden)
        layout[f"{prefix}.{name}.o.weight"] = (hidden, width)

    def ffn(prefix: str) -> None:
        layout[f"{prefix}.layer_norm.weight"] = (hidden,)
        for proj in ("wi_0", "wi_1"):
            layout[f"{prefix}.DenseReluDense.{proj}.weight"] = (config.ffn, hidden)
        layout[f"{prefix}.DenseReluDense.wo.weight"] = (hidden, config.ffn)

    for layer in range(config.encoder_layers):
        block = f"encoder.block.{layer}.layer"
        attention(f"{block}.0", ENCODER_ATTENTION)
        layout[f"{block}.0.{ENCODER_ATTENTION}.global_input_layer_norm.weight"] = (hidden,)
        ffn(f"{block}.1")
    for layer in range(config.decoder_layers):
        block = f"decoder.block.{layer}.layer"
        attention(f"{block}.0", "SelfAttention")
        attention(f"{block}.1", "EncDecAttention")
        ffn(f"{block}.2")
    for prefix, names in (
        (
            f"encoder.block.0.layer.0.{ENCODER_ATTENTION}",
            ("relative_attention_bias", "global_relative_attention_bias"),
        ),
        ("decoder.block.0.layer.0.SelfAttention", ("relative_attention_bias",)),
    ):
        for name in names:
            layout[f"{prefix}.{name}.weight"] = (config.buckets, config.heads)
    return layout


def validate_weight_layout(checkpoint, layout: dict[str, tuple[int, ...]]) -> None:
    missing = layout.keys() - set(checkpoint.keys())
    if missing:
        raise ValueError(f"LongT5 checkpoint is missing {', '.join(sorted(missing))}")
    for name, shape in layout.items():
        tensor = checkpoint.get_slice(name)
        if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
            raise ValueError(f"LongT5 weight {name} must be F32 with shape {shape}")


def load_weights(directory: Path, config: LongT5Config) -> dict[str, np.ndarray]:
    layout = weight_layout(config)
    with safe_open(directory / "model.safetensors", framework="np") as checkpoint:
        validate_weight_layout(checkpoint, layout)
        weights = {}
        for name in layout:
            value = checkpoint.get_tensor(name)
            if not np.isfinite(value).all():
                raise ValueError(f"LongT5 weight {name} contains non-finite values")
            weights[name] = value
    return weights
