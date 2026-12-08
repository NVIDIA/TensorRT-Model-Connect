# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the dense hybrid decoder's validated safetensors."""

from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import HybridConfig


BF16 = np.dtype(ml_dtypes.bfloat16)


def expected_tensors(cfg: HybridConfig) -> dict[str, tuple[int, ...]]:
    hidden = cfg.hidden_size
    inner = cfg.mamba_inner
    conv = cfg.conv_width
    shared = cfg.shared_intermediate_size
    heads = cfg.mamba_n_heads
    tensors = {
        "model.embed_tokens.weight": (cfg.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    for index, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{index}."
        layer = {
            "input_layernorm.weight": (hidden,),
            "post_attention_layernorm.weight": (hidden,),
            "shared_mlp.input_linear.weight": (2 * shared, hidden),
            "shared_mlp.output_linear.weight": (hidden, shared),
        }
        if kind == "attention":
            layer |= {
                "self_attn.q_proj.weight": (hidden, hidden),
                "self_attn.k_proj.weight": (cfg.kv_width, hidden),
                "self_attn.v_proj.weight": (cfg.kv_width, hidden),
                "self_attn.o_proj.weight": (hidden, hidden),
            }
        else:
            layer |= {
                "mamba.A_log": (heads,),
                "mamba.D": (heads,),
                "mamba.dt_bias": (heads,),
                "mamba.conv1d.bias": (conv,),
                "mamba.conv1d.weight": (conv, 1, cfg.mamba_d_conv),
                "mamba.in_proj.weight": (inner + conv + heads, hidden),
                "mamba.norm.weight": (inner,),
                "mamba.out_proj.weight": (hidden, inner),
            }
        tensors.update((prefix + name, shape) for name, shape in layer.items())
    return tensors


def load_weights(model_dir: Path, cfg: HybridConfig) -> dict[str, np.ndarray]:
    expected = expected_tensors(cfg)
    with safe_open(model_dir / "model.safetensors", framework="numpy") as reader:
        actual = set(reader.keys())
        if actual != expected.keys():
            missing = sorted(expected.keys() - actual)
            extra = sorted(actual - expected.keys())
            raise ValueError(f"Granite 4.0 Hybrid checkpoint tensors differ: {missing=}, {extra=}")
        for name, shape in expected.items():
            item = reader.get_slice(name)
            if item.get_dtype() != "BF16" or tuple(item.get_shape()) != shape:
                raise ValueError(f"{name} must be BF16 with shape {shape}")
        weights = {name: reader.get_tensor(name) for name in expected}
    for name, value in weights.items():
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
    return weights
