# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate model tensors directly from the local safetensors file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import ModelConfig


def load_weights(model_dir: Path, config: ModelConfig) -> dict[str, np.ndarray]:
    width = config.hidden_size
    inner = config.intermediate_size
    num_labels = len(config.labels)
    expected = {
        "model.embed_tokens.weight": (config.vocab_size, width),
        "model.norm.weight": (width,),
        "classifier.weight": (num_labels, width),
        "classifier.bias": (num_labels,),
    }
    layer_shapes = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
        "self_attn.q_proj.weight": (width, width),
        "self_attn.k_proj.weight": (width, width),
        "self_attn.v_proj.weight": (width, width),
        "self_attn.o_proj.weight": (width, width),
        "mlp.gate_proj.weight": (inner, width),
        "mlp.up_proj.weight": (inner, width),
        "mlp.down_proj.weight": (width, inner),
    }
    for index in range(config.num_hidden_layers):
        expected.update(
            (f"model.layers.{index}.{name}", shape) for name, shape in layer_shapes.items()
        )
    result = {}
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        missing = sorted(expected.keys() - keys)
        unexpected = sorted(keys - expected.keys())
        if missing or unexpected:
            raise ValueError(
                f"EuroBERT tensor names differ: missing={missing}, unexpected={unexpected}"
            )
        for name, shape in expected.items():
            metadata = checkpoint.get_slice(name)
            if tuple(metadata.get_shape()) != shape or metadata.get_dtype() not in (
                "BF16",
                "F16",
                "F32",
            ):
                raise ValueError(f"invalid EuroBERT tensor {name}: expected floating {shape}")
        for name in expected:
            values = checkpoint.get_tensor(name).float().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"EuroBERT tensor {name} contains nonfinite values")
            result[name] = values
    return result
