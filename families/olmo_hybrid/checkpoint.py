# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and read the BF16 tensors of the supported Olmo Hybrid checkpoint."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import FULL_ATTENTION, ModelConfig


BF16 = np.dtype(ml_dtypes.bfloat16)


def expected_tensors(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    h, inner = cfg.hidden_size, cfg.intermediate_size
    tensors = {
        "model.embed_tokens.weight": (cfg.vocab_size, h),
        "model.norm.weight": (h,),
        "lm_head.weight": (cfg.vocab_size, h),
    }
    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}."
        shapes = {
            "post_attention_layernorm.weight": (h,),
            "mlp.gate_proj.weight": (inner, h),
            "mlp.up_proj.weight": (inner, h),
            "mlp.down_proj.weight": (h, inner),
        }
        if kind == FULL_ATTENTION:
            shapes["post_feedforward_layernorm.weight"] = (h,)
            for projection in ("q", "k", "v", "o"):
                shapes[f"self_attn.{projection}_proj.weight"] = (h, h)
            for projection in ("q", "k"):
                shapes[f"self_attn.{projection}_norm.weight"] = (h,)
        else:
            shapes["input_layernorm.weight"] = (h,)
            for projection, width in (("q", cfg.key_width), ("k", cfg.key_width), ("v", cfg.value_width)):
                shapes[f"linear_attn.{projection}_proj.weight"] = (width, h)
                shapes[f"linear_attn.{projection}_conv1d.weight"] = (width, 1, cfg.kernel_size)
            for projection in ("a", "b"):
                shapes[f"linear_attn.{projection}_proj.weight"] = (cfg.linear_heads, h)
            shapes.update(
                {
                    "linear_attn.A_log": (cfg.linear_heads,),
                    "linear_attn.dt_bias": (cfg.linear_heads,),
                    "linear_attn.g_proj.weight": (cfg.value_width, h),
                    "linear_attn.o_proj.weight": (h, cfg.value_width),
                    "linear_attn.o_norm.weight": (cfg.value_dim,),
                }
            )
        tensors.update({prefix + name: shape for name, shape in shapes.items()})
    return tensors


def load_weights(model_dir: Path, cfg: ModelConfig) -> dict[str, np.ndarray]:
    expected = expected_tensors(cfg)
    with safe_open(model_dir / "model.safetensors", framework="numpy") as reader:
        names = set(reader.keys())
        missing, unexpected = expected.keys() - names, names - expected.keys()
        if missing or unexpected:
            raise ValueError(f"Olmo Hybrid tensor names differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name, shape in expected.items():
            tensor = reader.get_slice(name)
            if tensor.get_dtype() != "BF16" or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"Olmo Hybrid expected BF16 {name} with shape {shape}")
        return {name: reader.get_tensor(name) for name in expected}
