# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the OpenBMB FP32 checkpoint configuration and indexed PyTorch tensors."""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    dim_head: int
    dim_ff: int
    vocab_size: int
    segment_types: int
    prompt_length: int
    prompt_types: int
    position_bias_num_buckets: int
    position_bias_max_distance: int
    bos_token_id: int
    eos_token_id: int
    eps: float

    @classmethod
    def from_dict(cls, raw: dict) -> Config:
        if raw.get("model_type") != "cpmant":
            raise ValueError("expected the cpmant model_type")
        if raw.get("dtype", raw.get("torch_dtype")) != "float32":
            raise ValueError("CPM-Ant requires torch_dtype=float32")
        if raw.get("mask_modules") is not None:
            raise ValueError("CPM-Ant requires mask_modules=null")
        if type(raw.get("pad_token_id")) is not int or raw["pad_token_id"] != 0:
            raise ValueError("CPM-Ant requires pad_token_id=0")
        eps = raw.get("eps")
        if type(eps) not in (int, float) or not math.isfinite(eps) or not 0 < eps < 1:
            raise ValueError("invalid CPM-Ant eps")
        # Match the limits enforced by the native runtime before building.
        native_limits = {
            "num_hidden_layers": 128,
            "num_attention_heads": 128,
            "dim_head": 256,
            "vocab_size": 1_000_000,
        }
        ints = {}
        for name in cls.__dataclass_fields__:
            if name == "eps":
                continue
            value = raw.get(name)
            if type(value) is not int or not 0 < value <= native_limits.get(name, 2**31 - 1):
                raise ValueError(f"invalid CPM-Ant {name}")
            ints[name] = value
        config = cls(**ints, eps=float(eps))
        if config.segment_types < 3:
            raise ValueError("CPM-Ant segment_types must include prompt and continuation segments")
        if config.prompt_types < 3:
            raise ValueError("CPM-Ant prompt_types must include the text continuation prompt")
        if config.position_bias_num_buckets < 4 or config.position_bias_num_buckets % 4:
            raise ValueError("CPM-Ant position_bias_num_buckets must be a multiple of four")
        if config.position_bias_max_distance <= config.position_bias_num_buckets // 4:
            raise ValueError("invalid CPM-Ant position_bias_max_distance")
        if max(config.bos_token_id, config.eos_token_id) >= config.vocab_size:
            raise ValueError("CPM-Ant BOS/EOS token is outside the vocabulary")
        if config.bos_token_id == config.eos_token_id:
            raise ValueError("CPM-Ant BOS and EOS must differ")
        return config

    @property
    def embedding_rows(self) -> int:
        return self.vocab_size + self.prompt_length * self.prompt_types


def expected_shapes(config: Config) -> dict[str, tuple[int, ...]]:
    width = config.hidden_size
    attention_width = config.num_attention_heads * config.dim_head
    shapes = {
        "input_embedding.weight": (config.embedding_rows, width),
        "lm_head.weight": (config.vocab_size, width),
        "segment_embedding.weight": (config.segment_types, width),
        "position_bias.relative_attention_bias": (
            config.position_bias_num_buckets + config.segment_types**2,
            config.num_attention_heads,
        ),
        "encoder.output_layernorm.weight": (width,),
    }
    for index in range(config.num_hidden_layers):
        prefix = f"encoder.layers.{index}."
        att = prefix + "self_att.self_attention."
        for projection in ("project_q", "project_k", "project_v"):
            shapes[att + projection + ".weight"] = (attention_width, width)
        shapes[att + "attention_out.weight"] = (width, attention_width)
        shapes[prefix + "self_att.layernorm_before_attention.weight"] = (width,)
        shapes[prefix + "ffn.layernorm_before_ffn.weight"] = (width,)
        for projection in ("w_0", "w_1"):
            shapes[prefix + "ffn.ffn.w_in." + projection + ".weight"] = (config.dim_ff, width)
        shapes[prefix + "ffn.ffn.w_out.weight"] = (width, config.dim_ff)
    return shapes


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("CPM-Ant checkpoint index repeats a JSON key")
    return result


def load_weights(model_dir: Path, config: Config) -> dict[str, np.ndarray]:
    import torch

    index_path = model_dir / "pytorch_model.bin.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    expected = expected_shapes(config)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or weight_map.keys() != expected.keys() - {
        "lm_head.weight"
    }:
        raise ValueError("CPM-Ant checkpoint index must list exactly the expected tensors")

    shards: dict[str, set[str]] = {}
    for name, shard in weight_map.items():
        if not isinstance(shard, str) or not re.fullmatch(
            r"pytorch_model-\d{5}-of-\d{5}\.bin", shard
        ):
            raise ValueError(f"invalid CPM-Ant checkpoint shard for {name}")
        shards.setdefault(shard, set()).add(name)

    # The published index omits the LM head, but the embedding shard
    # physically stores it as a separate, vocabulary-sized tensor.
    shards[weight_map["input_embedding.weight"]].add("lm_head.weight")
    weights = {}
    for shard, names in sorted(shards.items()):
        path = model_dir / shard
        state = torch.load(
            path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path)
        )
        if not isinstance(state, dict) or state.keys() != names:
            raise ValueError(f"CPM-Ant shard {shard} differs from its index")
        for name, tensor in state.items():
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.layout != torch.strided
                or tensor.dtype != torch.float32
                or not tensor.is_contiguous()
                or tensor.shape != expected[name]
            ):
                raise ValueError(
                    f"CPM-Ant {name} must be contiguous FP32 with shape {expected[name]}"
                )
            array = tensor.detach().numpy()
            if any(not np.isfinite(chunk).all() for chunk in np.array_split(array, 32)):
                raise ValueError(f"CPM-Ant {name} contains nonfinite weights")
            weights[name] = array
    return weights
