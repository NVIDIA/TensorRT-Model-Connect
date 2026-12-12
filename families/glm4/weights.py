# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the GLM4 safetensors weights directly to BF16 graph constants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .checkpoint_json import decode_object
from .config import Glm4Config

BF16 = np.dtype(ml_dtypes.bfloat16)
_SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")


@dataclass(frozen=True)
class LayerWeights:
    input_norm: np.ndarray
    attn_output_norm: np.ndarray
    mlp_input_norm: np.ndarray
    mlp_output_norm: np.ndarray
    q_proj: np.ndarray
    k_proj: np.ndarray
    v_proj: np.ndarray
    o_proj: np.ndarray
    gate_up_proj: np.ndarray
    down_proj: np.ndarray


@dataclass(frozen=True)
class Glm4Weights:
    embedding: np.ndarray
    layers: tuple[LayerWeights, ...]
    final_norm: np.ndarray
    lm_head: np.ndarray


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
        raise ValueError("GLM4 checkpoint index contains an invalid shard mapping")
    readers = {}
    for shard in sorted(set(weight_map.values())):
        reader = safe_open(str(model_dir / shard), framework="numpy")
        for key in reader.keys():
            if weight_map.get(key) != shard or key in readers:
                raise ValueError(f"GLM4 shard and index disagree for {key}")
            readers[key] = reader
    if readers.keys() != weight_map.keys():
        raise ValueError("GLM4 checkpoint index refers to missing tensors")
    return readers


def load_weights(model_dir: Path, config: Glm4Config) -> Glm4Weights:
    readers = _tensor_readers(model_dir)
    hidden, attention = config.hidden_size, config.attention_size
    kv, mlp = config.kv_size, config.intermediate_size
    layer_layout = {
        "input_norm": ("input_layernorm", (hidden,)),
        "attn_output_norm": ("post_self_attn_layernorm", (hidden,)),
        "mlp_input_norm": ("post_attention_layernorm", (hidden,)),
        "mlp_output_norm": ("post_mlp_layernorm", (hidden,)),
        "q_proj": ("self_attn.q_proj", (attention, hidden)),
        "k_proj": ("self_attn.k_proj", (kv, hidden)),
        "v_proj": ("self_attn.v_proj", (kv, hidden)),
        "o_proj": ("self_attn.o_proj", (hidden, attention)),
        "gate_up_proj": ("mlp.gate_up_proj", (2 * mlp, hidden)),
        "down_proj": ("mlp.down_proj", (hidden, mlp)),
    }
    if len(readers) < 3 + len(layer_layout) * config.num_hidden_layers:
        raise ValueError("GLM4 checkpoint is missing tensors for its declared layer count")
    vocab_shape = (config.vocab_size, hidden)
    expected = {
        "model.embed_tokens.weight": vocab_shape,
        "model.norm.weight": (hidden,),
        "lm_head.weight": vocab_shape,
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
            f"GLM4 checkpoint tensor inventory differs: missing={sorted(missing)[:8]}, "
            f"unused={sorted(unused)[:8]}"
        )
    for name, shape in expected.items():
        header = readers[name].get_slice(name)
        if tuple(header.get_shape()) != shape or header.get_dtype() not in {"BF16", "F32"}:
            raise ValueError(f"GLM4 {name} must be BF16 or FP32 with shape {shape}")

    def tensor(name: str) -> np.ndarray:
        return np.ascontiguousarray(readers[name].get_tensor(name), dtype=BF16)

    return Glm4Weights(
        embedding=tensor("model.embed_tokens.weight"),
        layers=tuple(
            LayerWeights(**{field: tensor(key) for field, key in keys.items()})
            for keys in layer_keys
        ),
        final_norm=tensor("model.norm.weight"),
        lm_head=tensor("lm_head.weight"),
    )
