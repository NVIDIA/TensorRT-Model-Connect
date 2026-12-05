# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the Cohere safetensors weights directly to FP16 graph constants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .checkpoint_json import decode_object
from .config import CohereConfig

FP16 = np.dtype(np.float16)
_SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")


@dataclass(frozen=True)
class LayerWeights:
    input_norm: np.ndarray
    q_proj: np.ndarray
    k_proj: np.ndarray
    v_proj: np.ndarray
    o_proj: np.ndarray
    gate_proj: np.ndarray
    up_proj: np.ndarray
    down_proj: np.ndarray


@dataclass(frozen=True)
class CohereWeights:
    # The output projection reuses this table (tie_word_embeddings).
    embedding: np.ndarray
    layers: tuple[LayerWeights, ...]
    final_norm: np.ndarray


def _tensor_readers(model_dir: Path) -> dict:
    single = model_dir / "model.safetensors"
    if single.is_file():
        reader = safe_open(str(single), framework="numpy")
        return dict.fromkeys(reader.keys(), reader)
    index = decode_object((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or any(
            not isinstance(shard, str) or _SHARD_NAME.fullmatch(shard) is None
            for shard in weight_map.values()
        )
    ):
        raise ValueError("Cohere checkpoint index contains an invalid shard mapping")
    readers = {}
    for shard in sorted(set(weight_map.values())):
        reader = safe_open(str(model_dir / shard), framework="numpy")
        for key in reader.keys():
            if weight_map.get(key) != shard or key in readers:
                raise ValueError(f"Cohere shard and index disagree for {key}")
            readers[key] = reader
    if readers.keys() != weight_map.keys():
        raise ValueError("Cohere checkpoint index refers to missing tensors")
    return readers


def load_weights(model_dir: Path, config: CohereConfig) -> CohereWeights:
    readers = _tensor_readers(model_dir)
    hidden, attention = config.hidden_size, config.attention_size
    kv, mlp = config.kv_size, config.intermediate_size
    layer_layout = {
        "input_norm": ("input_layernorm", (hidden,)),
        "q_proj": ("self_attn.q_proj", (attention, hidden)),
        "k_proj": ("self_attn.k_proj", (kv, hidden)),
        "v_proj": ("self_attn.v_proj", (kv, hidden)),
        "o_proj": ("self_attn.o_proj", (hidden, attention)),
        "gate_proj": ("mlp.gate_proj", (mlp, hidden)),
        "up_proj": ("mlp.up_proj", (mlp, hidden)),
        "down_proj": ("mlp.down_proj", (hidden, mlp)),
    }
    expected = {
        "model.embed_tokens.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    layer_keys = []
    for index in range(config.num_hidden_layers):
        keys = {}
        for field, (suffix, shape) in layer_layout.items():
            key = f"model.layers.{index}.{suffix}.weight"
            expected[key] = shape
            keys[field] = key
        layer_keys.append(keys)

    missing, unused = expected.keys() - readers.keys(), readers.keys() - expected.keys()
    if missing or unused:
        raise ValueError(
            f"Cohere checkpoint tensor inventory differs: missing={sorted(missing)[:8]}, "
            f"unused={sorted(unused)[:8]}"
        )
    for name, shape in expected.items():
        header = readers[name].get_slice(name)
        if tuple(header.get_shape()) != shape or header.get_dtype() != "F16":
            raise ValueError(f"Cohere {name} must be FP16 with shape {shape}")

    def tensor(name: str) -> np.ndarray:
        return np.ascontiguousarray(readers[name].get_tensor(name), dtype=FP16)

    return CohereWeights(
        embedding=tensor("model.embed_tokens.weight"),
        layers=tuple(
            LayerWeights(**{field: tensor(key) for field, key in keys.items()})
            for keys in layer_keys
        ),
        final_norm=tensor("model.norm.weight"),
    )
