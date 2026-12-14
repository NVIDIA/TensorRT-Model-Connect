# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The original Fuyu safetensors layout."""

import re
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import FuyuConfig, read_json

BF16 = np.dtype(ml_dtypes.bfloat16)
_SHARD = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
_TEXT = "language_model.model."


def expected_shapes(config: FuyuConfig):
    width, head, intermediate = config.width, config.head_dim, config.intermediate
    shapes = {
        _TEXT + "embed_tokens.weight": (config.vocab, width),
        _TEXT + "final_layernorm.weight": (width,),
        _TEXT + "final_layernorm.bias": (width,),
        "language_model.lm_head.weight": (config.vocab, width),
        "vision_embed_tokens.weight": (width, config.patch_values),
        "vision_embed_tokens.bias": (width,),
    }
    for layer in range(config.layers):
        prefix = f"{_TEXT}layers.{layer}."
        for name, size in (
            ("input_layernorm", width),
            ("post_attention_layernorm", width),
            ("self_attn.q_layernorm", head),
            ("self_attn.k_layernorm", head),
        ):
            shapes[prefix + name + ".weight"] = (size,)
            shapes[prefix + name + ".bias"] = (size,)
        for name, out_channels, in_channels in (
            ("self_attn.query_key_value", 3 * width, width),
            ("self_attn.dense", width, width),
            ("mlp.dense_h_to_4h", intermediate, width),
            ("mlp.dense_4h_to_h", width, intermediate),
        ):
            shapes[prefix + name + ".weight"] = (out_channels, in_channels)
            shapes[prefix + name + ".bias"] = (out_channels,)
    return shapes


class FuyuWeights:
    """Validate all headers before giving the graph access to any payload."""

    def __init__(self, root: Path, config: FuyuConfig):
        expected = expected_shapes(config)
        single = root / "model.safetensors"
        if single.is_file():
            shard = safe_open(single, framework="numpy")
            assigned = {name: single.name for name in shard.keys()}
            shards = {single.name: shard}
        else:
            assigned = read_json(root / "model.safetensors.index.json").get("weight_map")
            if not isinstance(assigned, dict) or any(
                not isinstance(name, str) or _SHARD.fullmatch(name) is None
                for name in assigned.values()
            ):
                raise ValueError("Invalid Fuyu safetensors index")
            shards = {
                name: safe_open(root / name, framework="numpy")
                for name in sorted(set(assigned.values()))
            }

        missing = sorted(expected.keys() - assigned.keys())
        extra = sorted(assigned.keys() - expected.keys())
        if missing or extra:
            raise ValueError(f"Fuyu checkpoint tensor mismatch: missing={missing[:4]}, extra={extra[:4]}")
        self._readers = {}
        for filename, shard in shards.items():
            listed = {key for key, name in assigned.items() if name == filename}
            if set(shard.keys()) != listed:
                raise ValueError(f"Fuyu shard contents differ from the index: {filename}")
            for name in listed:
                info = shard.get_slice(name)
                if info.get_dtype() != "BF16" or tuple(info.get_shape()) != expected[name]:
                    raise ValueError(f"Fuyu tensor {name} must be BF16 with shape {expected[name]}")
                self._readers[name] = shard

    def __getitem__(self, name):
        return self._readers[name].get_tensor(name)
