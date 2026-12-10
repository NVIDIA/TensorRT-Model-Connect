# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint header validation and loading for the family graph."""

from pathlib import Path
import re

from .config import GemmaConfig, read_object


def tensor_shapes(config: GemmaConfig) -> dict[str, tuple[int, ...]]:
    hidden, inner = config.hidden, config.intermediate
    heads, dim = config.query_heads, config.head_dim
    shapes = {
        "model.embed_tokens.weight": (config.vocab, hidden),
        "model.final_norm.weight": (hidden,),
    }
    for index, block in enumerate(config.blocks):
        layer = f"model.layers.{index}"
        for norm in ("temporal_pre_norm", "channel_pre_norm"):
            shapes[f"{layer}.{norm}.weight"] = (hidden,)
        for name, out, width in (
            ("gate_proj", inner, hidden),
            ("up_proj", inner, hidden),
            ("down_proj", hidden, inner),
        ):
            shapes[f"{layer}.mlp_block.{name}.weight"] = (out, width)
            shapes[f"{layer}.mlp_block.{name}.bias"] = (out,)
        temporal = f"{layer}.temporal_block"
        if block == "attention":
            kv_width = config.kv_heads * dim
            for name, width in (
                ("q_proj", hidden),
                ("k_proj", kv_width),
                ("v_proj", kv_width),
                ("o_proj", hidden),
            ):
                shapes[f"{temporal}.{name}.weight"] = (width, hidden)
            shapes[f"{temporal}.o_proj.bias"] = (hidden,)
            continue
        for name in ("linear_x", "linear_y", "linear_out"):
            shapes[f"{temporal}.{name}.weight"] = (hidden, hidden)
            shapes[f"{temporal}.{name}.bias"] = (hidden,)
        shapes[f"{temporal}.conv_1d.weight"] = (hidden, 1, config.conv_width)
        shapes[f"{temporal}.conv_1d.bias"] = (hidden,)
        lru = f"{temporal}.rg_lru"
        shapes[f"{lru}.recurrent_param"] = (hidden,)
        for name in ("input_gate", "recurrent_gate"):
            shapes[f"{lru}.{name}_weight"] = (heads, dim, dim)
            shapes[f"{lru}.{name}_bias"] = (heads, dim)
    return shapes


def read_weights(root: Path, config: GemmaConfig) -> dict:
    from safetensors import safe_open

    expected = tensor_shapes(config)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_object(index_path).get("weight_map")
        if not isinstance(index, dict) or index.keys() != expected.keys():
            raise ValueError(
                "checkpoint weight_map does not match the RecurrentGemma configuration"
            )
        if not all(
            isinstance(name, str) and re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)
            for name in index.values()
        ):
            raise ValueError("checkpoint index contains an invalid shard name")
        filenames = sorted(set(index.values()))
    else:
        index = dict.fromkeys(expected, "model.safetensors")
        filenames = ["model.safetensors"]
    for filename in filenames:
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            names = {name for name, path in index.items() if path == filename}
            if set(shard.keys()) != names:
                raise ValueError(f"{filename} tensors do not match the checkpoint index")
            for name in names:
                view = shard.get_slice(name)
                if view.get_dtype() != "BF16" or tuple(view.get_shape()) != expected[name]:
                    raise ValueError(f"{name} must have BF16 shape {expected[name]}")
    weights = {}
    for filename in filenames:
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            weights.update((name, shard.get_tensor(name)) for name in shard.keys())
    return weights
