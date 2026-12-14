# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and load unquantized AFMoE safetensors."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import AfmoeConfig, read_json

if TYPE_CHECKING:
    import numpy as np


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _mlp_shapes(prefix: str, hidden: int, inner: int) -> dict[str, tuple[int, ...]]:
    return {
        f"{prefix}.gate_proj.weight": (inner, hidden),
        f"{prefix}.up_proj.weight": (inner, hidden),
        f"{prefix}.down_proj.weight": (hidden, inner),
    }


def expected_tensors(config: AfmoeConfig) -> dict[str, tuple[int, ...]]:
    hidden = config.hidden_size
    shapes = {
        "model.embed_tokens.weight": (config.vocab_size, hidden),
        "lm_head.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        attn = f"{prefix}.self_attn"
        mlp = f"{prefix}.mlp"
        shapes.update(
            {
                f"{prefix}.input_layernorm.weight": (hidden,),
                f"{prefix}.post_attention_layernorm.weight": (hidden,),
                f"{prefix}.pre_mlp_layernorm.weight": (hidden,),
                f"{prefix}.post_mlp_layernorm.weight": (hidden,),
                f"{attn}.q_proj.weight": (config.q_width, hidden),
                f"{attn}.k_proj.weight": (config.kv_width, hidden),
                f"{attn}.v_proj.weight": (config.kv_width, hidden),
                f"{attn}.o_proj.weight": (hidden, config.q_width),
                f"{attn}.gate_proj.weight": (config.q_width, hidden),
                f"{attn}.q_norm.weight": (config.head_dim,),
                f"{attn}.k_norm.weight": (config.head_dim,),
            }
        )
        if layer < config.num_dense_layers:
            shapes.update(_mlp_shapes(mlp, hidden, config.intermediate_size))
            continue
        shapes[f"{mlp}.router.gate.weight"] = (config.num_experts, hidden)
        shapes[f"{mlp}.expert_bias"] = (config.num_experts,)
        inner = config.moe_intermediate_size
        shapes.update(
            _mlp_shapes(f"{mlp}.shared_experts", hidden, inner * config.num_shared_experts)
        )
        for expert in range(config.num_experts):
            shapes.update(_mlp_shapes(f"{mlp}.experts.{expert}", hidden, inner))
    return shapes


def load_weights(model_dir: Path, config: AfmoeConfig) -> dict[str, np.ndarray]:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open

    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index.name} needs a weight_map")
        if any(
            not isinstance(name, str)
            or not name.endswith(".safetensors")
            or Path(name).name != name
            for name in weight_map.values()
        ):
            raise ValueError(f"{index.name} contains an invalid shard filename")
        readers = {
            name: safe_open(str(model_dir / name), framework="numpy")
            for name in sorted(set(weight_map.values()))
        }
        for shard, reader in readers.items():
            expected_keys = {key for key, name in weight_map.items() if name == shard}
            if set(reader.keys()) != expected_keys:
                raise ValueError(f"{shard} tensor names do not match the checkpoint index")
        tensors = {key: readers[shard] for key, shard in weight_map.items()}
    else:
        reader = safe_open(str(model_dir / "model.safetensors"), framework="numpy")
        tensors = dict.fromkeys(reader.keys(), reader)

    shapes = expected_tensors(config)
    if tensors.keys() != shapes.keys():
        missing = sorted(shapes.keys() - tensors.keys())
        unexpected = sorted(tensors.keys() - shapes.keys())
        raise ValueError(
            f"AFMoE checkpoint tensor mismatch: missing={missing[:6]}, unexpected={unexpected[:6]}"
        )
    for name, reader in tensors.items():
        tensor = reader.get_slice(name)
        allowed_dtypes = ("BF16", "F32") if name.endswith(".expert_bias") else ("BF16",)
        if tuple(tensor.get_shape()) != shapes[name] or tensor.get_dtype() not in allowed_dtypes:
            raise ValueError(
                f"{name} has shape {tuple(tensor.get_shape())} and dtype {tensor.get_dtype()}, "
                f"expected {shapes[name]} and one of {allowed_dtypes}"
            )

    def read(name: str) -> np.ndarray:
        return tensors[name].get_tensor(name)

    result = {}
    for name in shapes:
        if ".mlp.experts." not in name:
            value = read(name)
            result[name] = value.astype(np.float32) if name.endswith(".expert_bias") else value
    for layer in range(config.num_dense_layers, config.num_hidden_layers):
        prefix = f"model.layers.{layer}.mlp.experts"
        for projection in PROJECTIONS:
            suffix = f"{projection}.weight"
            packed = np.empty(
                (config.num_experts, *shapes[f"{prefix}.0.{suffix}"]), dtype=ml_dtypes.bfloat16
            )
            for expert in range(config.num_experts):
                packed[expert] = read(f"{prefix}.{expert}.{suffix}")
            result[f"{prefix}.{suffix}"] = packed
    return result
