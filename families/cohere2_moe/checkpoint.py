# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the BF16 safetensors headers and pack experts in checkpoint order."""

from collections import defaultdict
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import Cohere2MoeConfig, read_object


BF16 = np.dtype(ml_dtypes.bfloat16)


def _mlp_shapes(hidden: int, inner: int):
    return {
        "gate_proj": (inner, hidden),
        "up_proj": (inner, hidden),
        "down_proj": (hidden, inner),
    }


def expected_tensors(cfg: Cohere2MoeConfig) -> dict[str, tuple[int, ...]]:
    hidden = cfg.hidden_size
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    for index in range(len(cfg.layer_types)):
        layer = f"model.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (hidden,)
        for projection, shape in (
            ("q_proj", (cfg.attention_width, hidden)),
            ("k_proj", (cfg.kv_width, hidden)),
            ("v_proj", (cfg.kv_width, hidden)),
            ("o_proj", (hidden, cfg.attention_width)),
        ):
            shapes[f"{layer}.self_attn.{projection}.weight"] = shape
        if index < cfg.dense_layers:
            for name, shape in _mlp_shapes(hidden, cfg.dense_intermediate_size).items():
                shapes[f"{layer}.mlp.{name}.weight"] = shape
        else:
            shapes[f"{layer}.mlp.gate.weight"] = (cfg.experts, hidden)
            expert_shapes = _mlp_shapes(hidden, cfg.intermediate_size)
            for expert in range(cfg.experts):
                for name, shape in expert_shapes.items():
                    shapes[f"{layer}.mlp.experts.{expert}.{name}.weight"] = shape
    return shapes


def _shards(model_dir: Path) -> dict[str, set[str] | None]:
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file():
        return {"model.safetensors": None}
    by_shard = defaultdict(set)
    weight_map = read_object(index).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("shard index requires a nonempty weight_map")
    for tensor, shard in weight_map.items():
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"invalid safetensors shard name {shard!r}")
        by_shard[shard].add(tensor)
    return dict(by_shard)


class Checkpoint:
    def __init__(self, directory: Path, config: Cohere2MoeConfig):
        self.config = config
        expected = expected_tensors(config)
        self.readers = {}
        for shard, names in _shards(directory).items():
            reader = safe_open(directory / shard, framework="numpy")
            keys = set(reader.keys())
            if names is not None and keys != names:
                raise ValueError(f"tensor keys in {shard} differ from the shard index")
            for name in keys:
                if name in self.readers or name not in expected:
                    raise ValueError(f"unexpected or repeated checkpoint tensor {name}")
                header = reader.get_slice(name)
                if header.get_dtype() != "BF16" or tuple(header.get_shape()) != expected[name]:
                    raise ValueError(f"{name} must be BF16 with shape {expected[name]}")
                self.readers[name] = reader
        if expected.keys() != self.readers.keys():
            missing = sorted(expected.keys() - self.readers.keys())
            raise ValueError(f"checkpoint is missing tensors: {missing[:8]}")

    def tensor(self, name: str) -> np.ndarray:
        return self.readers[name].get_tensor(name)

    def experts(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        inner, hidden = cfg.intermediate_size, cfg.hidden_size
        gate_up = np.empty((cfg.experts, 2 * inner, hidden), dtype=BF16)
        down = np.empty((cfg.experts, hidden, inner), dtype=BF16)
        for expert in range(cfg.experts):
            stem = f"model.layers.{layer}.mlp.experts.{expert}"
            gate_up[expert, :inner] = self.tensor(f"{stem}.gate_proj.weight")
            gate_up[expert, inner:] = self.tensor(f"{stem}.up_proj.weight")
            down[expert] = self.tensor(f"{stem}.down_proj.weight")
        return gate_up, down
