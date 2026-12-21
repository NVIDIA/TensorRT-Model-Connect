# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify native BF16 checkpoint headers and load tensors by exact name."""

from __future__ import annotations

import json
import re

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import ModelConfig

BF16 = np.dtype(ml_dtypes.bfloat16)
TEXT = "model.language_model"
VISION = "model.visual"
_SHARD = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")


def _unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate checkpoint JSON key: {key}")
        data[key] = value
    return data


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


class Checkpoint:
    """Maps validated checkpoint tensors without converting BF16 to FP32."""

    def __init__(self, directory, config: ModelConfig):
        weight_map = read_json(directory / "model.safetensors.index.json").get("weight_map")
        if (
            not isinstance(weight_map, dict)
            or not weight_map
            or any(
                not isinstance(name, str) or not _SHARD.fullmatch(name)
                for name in weight_map.values()
            )
        ):
            raise ValueError("invalid EXAONE safetensors shard map")

        self._readers = {}
        for shard in sorted(set(weight_map.values())):
            reader = safe_open(str(directory / shard), framework="numpy")
            for name in reader.keys():
                if weight_map.get(name) != shard or name in self._readers:
                    raise ValueError(f"EXAONE shard and index disagree for {name}")
                self._readers[name] = reader
        if self._readers.keys() != weight_map.keys():
            raise ValueError("EXAONE shard index refers to missing tensors")
        expected = self.expected(config)
        missing = expected.keys() - self._readers.keys()
        unused = {
            name for name in self._readers.keys() - expected.keys() if not name.startswith("mtp.")
        }
        if missing or unused:
            raise ValueError(
                f"invalid EXAONE tensor inventory (missing={sorted(missing)[:8]}, "
                f"unexpected={sorted(unused)[:8]})"
            )
        for name, shape in expected.items():
            header = self._readers[name].get_slice(name)
            if tuple(header.get_shape()) != shape or header.get_dtype() != "BF16":
                raise ValueError(f"{name} must be BF16 with shape {shape}")
        self._expected = expected

    @staticmethod
    def expected(config: ModelConfig) -> dict[str, tuple[int, ...]]:
        text, vision = config.text, config.vision
        hidden, kv = text.hidden_size, text.kv_heads * text.head_dim
        layout = {
            f"{TEXT}.embed_tokens.weight": (config.vocab_size, hidden),
            f"{TEXT}.norm.weight": (hidden,),
            "lm_head.weight": (config.vocab_size, hidden),
        }
        for index in range(len(text.local_attention)):
            prefix = f"{TEXT}.layers.{index}"
            for name, shape in {
                "self_attn.q_proj": (hidden, hidden),
                "self_attn.k_proj": (kv, hidden),
                "self_attn.v_proj": (kv, hidden),
                "self_attn.o_proj": (hidden, hidden),
                "self_attn.q_norm": (text.head_dim,),
                "self_attn.k_norm": (text.head_dim,),
                "post_attention_layernorm": (hidden,),
                "post_feedforward_layernorm": (hidden,),
                "mlp.gate_proj": (text.intermediate_size, hidden),
                "mlp.up_proj": (text.intermediate_size, hidden),
                "mlp.down_proj": (hidden, text.intermediate_size),
            }.items():
                layout[f"{prefix}.{name}.weight"] = shape

        width, intermediate = vision.hidden_size, vision.intermediate_size
        qkv = width + 2 * vision.kv_heads * vision.head_dim
        for index in range(vision.depth):
            prefix = f"{VISION}.blocks.{index}"
            for name, shape in {
                "attn.qkv": (qkv, width),
                "attn.proj": (width, width),
                "mlp.gate_proj": (intermediate, width),
                "mlp.up_proj": (intermediate, width),
                "mlp.down_proj": (width, intermediate),
            }.items():
                layout[f"{prefix}.{name}.weight"] = shape
                layout[f"{prefix}.{name}.bias"] = (shape[0],)
            layout[f"{prefix}.norm1.weight"] = (width,)
            layout[f"{prefix}.norm2.weight"] = (width,)
        merged_width = width * vision.merge_size**2
        layout.update(
            {
                f"{VISION}.patch_embed.proj.weight": (
                    width,
                    3,
                    vision.temporal_patch_size,
                    vision.patch_size,
                    vision.patch_size,
                ),
                f"{VISION}.merger.ln_q.weight": (width,),
                f"{VISION}.merger.mlp.0.weight": (merged_width, merged_width),
                f"{VISION}.merger.mlp.0.bias": (merged_width,),
                f"{VISION}.merger.mlp.2.weight": (hidden, merged_width),
                f"{VISION}.merger.mlp.2.bias": (hidden,),
            }
        )
        return layout

    def get(self, name: str) -> np.ndarray:
        if name not in self._expected:
            raise KeyError(name)
        return np.ascontiguousarray(self._readers[name].get_tensor(name), dtype=BF16)
