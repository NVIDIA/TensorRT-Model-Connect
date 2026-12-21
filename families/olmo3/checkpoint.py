# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Olmo 3 checkpoint headers and open native BF16 weights."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import ModelConfig, read_json


BF16 = np.dtype(ml_dtypes.bfloat16)


def expected_tensors(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    h, kv, inner = cfg.hidden_size, cfg.kv_width, cfg.intermediate_size
    tensors = {
        "model.embed_tokens.weight": (cfg.vocab_size, h),
        "model.norm.weight": (h,),
        "lm_head.weight": (cfg.vocab_size, h),
    }
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        layer_shapes = {
            "self_attn.q_proj.weight": (h, h),
            "self_attn.k_proj.weight": (kv, h),
            "self_attn.v_proj.weight": (kv, h),
            "self_attn.o_proj.weight": (h, h),
            "self_attn.q_norm.weight": (h,),
            "self_attn.k_norm.weight": (kv,),
            "post_attention_layernorm.weight": (h,),
            "post_feedforward_layernorm.weight": (h,),
            "mlp.gate_proj.weight": (inner, h),
            "mlp.up_proj.weight": (inner, h),
            "mlp.down_proj.weight": (h, inner),
        }
        tensors.update({prefix + name: shape for name, shape in layer_shapes.items()})
    return tensors


def load_weights(
    model_dir: Path, cfg: ModelConfig, storage: np.dtype
) -> dict[str, np.ndarray]:
    expected = expected_tensors(cfg)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path).get("weight_map")
        if not isinstance(index, dict) or set(index) != set(expected):
            raise ValueError("Olmo 3 checkpoint index must map exactly the expected weights")
        for shard in index.values():
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or not shard.endswith(".safetensors")
            ):
                raise ValueError(f"Olmo 3 invalid shard filename {shard!r}")
    else:
        index = dict.fromkeys(expected, "model.safetensors")

    with ExitStack() as stack:
        readers = {
            shard: stack.enter_context(safe_open(model_dir / shard, framework="numpy"))
            for shard in sorted(set(index.values()))
        }
        for shard, reader in readers.items():
            names = {name for name, filename in index.items() if filename == shard}
            if set(reader.keys()) != names:
                raise ValueError(f"Olmo 3 shard {shard!r} disagrees with the weight map")
        for name, shape in expected.items():
            header = readers[index[name]].get_slice(name)
            if tuple(header.get_shape()) != shape or header.get_dtype() != "BF16":
                raise ValueError(f"Olmo 3 expected BF16 {name} with shape {shape}")
        return {
            name: readers[index[name]].get_tensor(name).astype(storage, copy=False)
            for name in expected
        }


def quantized_tensors(model_dir: Path) -> list[str]:
    """Tensor names or config entries that only a quantized checkpoint has."""
    config = read_json(model_dir / "config.json")
    found = ["config.json: quantization_config"] if "quantization_config" in config else []
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        names = read_json(index_path).get("weight_map", {})
    else:
        with safe_open(model_dir / "model.safetensors", framework="numpy") as reader:
            names = list(reader.keys())
    suffixes = ("weight_scale", "input_scale", "weight_scale_2", "_amax")
    return found + sorted(name for name in names if name.endswith(suffixes))
