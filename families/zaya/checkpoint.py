# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate BF16 safetensors headers and read Zaya checkpoint weights."""

from collections import defaultdict
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import ZayaConfig, read_object


BF16 = np.dtype(ml_dtypes.bfloat16)


def expected_tensors(cfg: ZayaConfig) -> dict[str, tuple[int, ...]]:
    hidden = cfg.hidden_size
    conv_ch = cfg.conv_channels
    router_h = cfg.router_hidden_size
    router_classes = cfg.num_experts + 1
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab_size, hidden),
        "model.input_hidden_states_scale": (hidden,),
        "model.input_hidden_states_bias": (hidden,),
        "model.norm.weight": (hidden,),
    }
    for index in range(cfg.num_hidden_layers):
        layer = f"model.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (hidden,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (hidden,)
        for block in ("post_attention_residual_scale", "post_mlp_residual_scale"):
            for field in (
                "hidden_states_scale",
                "hidden_states_bias",
                "residual_scale",
                "residual_bias",
            ):
                shapes[f"{layer}.{block}.{field}"] = (hidden,)

        attn = f"{layer}.self_attn"
        shapes[f"{attn}.qkv_proj.q_proj.weight"] = (cfg.attention_width, hidden)
        shapes[f"{attn}.qkv_proj.k_proj.weight"] = (cfg.kv_width, hidden)
        shapes[f"{attn}.qkv_proj.v_proj_current.weight"] = (cfg.kv_width // 2, hidden)
        shapes[f"{attn}.qkv_proj.v_proj_delayed.weight"] = (cfg.kv_width // 2, hidden)
        shapes[f"{attn}.qkv_proj.conv_qk_depthwise.weight"] = (conv_ch, 1, cfg.cca_time0)
        shapes[f"{attn}.qkv_proj.conv_qk_depthwise.bias"] = (conv_ch,)
        shapes[f"{attn}.qkv_proj.conv_qk_grouped.weight"] = (conv_ch, cfg.head_dim, cfg.cca_time1)
        shapes[f"{attn}.qkv_proj.conv_qk_grouped.bias"] = (conv_ch,)
        shapes[f"{attn}.qk_norm.temp"] = (cfg.num_key_value_heads,)
        shapes[f"{attn}.o_proj.weight"] = (hidden, cfg.attention_width)

        gate = f"{layer}.mlp.gate"
        shapes[f"{gate}.down_proj.weight"] = (router_h, hidden)
        shapes[f"{gate}.down_proj.bias"] = (router_h,)
        if index > 0:
            shapes[f"{gate}.router_states_scale"] = (router_h,)
        shapes[f"{gate}.router_mlp.norm.weight"] = (router_h,)
        shapes[f"{gate}.router_mlp.fc1.weight"] = (router_h, router_h)
        shapes[f"{gate}.router_mlp.fc1.bias"] = (router_h,)
        shapes[f"{gate}.router_mlp.fc2.weight"] = (router_h, router_h)
        shapes[f"{gate}.router_mlp.fc2.bias"] = (router_h,)
        shapes[f"{gate}.router_mlp.out_proj.weight"] = (router_classes, router_h)
        shapes[f"{gate}.balancing_biases"] = (router_classes,)
        shapes[f"{layer}.mlp.experts.gate_up_proj"] = (
            cfg.num_experts,
            2 * cfg.moe_intermediate_size,
            hidden,
        )
        shapes[f"{layer}.mlp.experts.down_proj"] = (
            cfg.num_experts,
            hidden,
            cfg.moe_intermediate_size,
        )
    return shapes


def _shards(model_dir: Path) -> dict[str, set[str] | None]:
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file():
        single = model_dir / "model.safetensors"
        if not single.is_file():
            raise ValueError("checkpoint is missing model.safetensors or shard index")
        return {"model.safetensors": None}
    by_shard: dict[str, set[str]] = defaultdict(set)
    weight_map = read_object(index).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("shard index requires a nonempty weight_map")
    for tensor, shard in weight_map.items():
        if (
            not isinstance(tensor, str)
            or not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"invalid safetensors shard entry {tensor!r}: {shard!r}")
        by_shard[shard].add(tensor)
    return dict(by_shard)


class Checkpoint:
    def __init__(self, directory: Path, config: ZayaConfig):
        self.config = config
        expected = expected_tensors(config)
        self.readers = {}
        for shard, names in _shards(directory).items():
            shard_path = directory / shard
            if not shard_path.is_file():
                raise ValueError(f"missing safetensors shard {shard}")
            reader = safe_open(shard_path, framework="numpy")
            keys = set(reader.keys())
            if names is not None and keys != names:
                raise ValueError(f"tensor keys in {shard} differ from the shard index")
            for name in keys:
                if name in self.readers or name not in expected:
                    raise ValueError(f"unexpected or repeated checkpoint tensor {name}")
                header = reader.get_slice(name)
                if header.get_dtype() != "BF16" or tuple(header.get_shape()) != expected[name]:
                    raise ValueError(
                        f"{name} must be BF16 with shape {expected[name]}, "
                        f"got {header.get_dtype()} {tuple(header.get_shape())}"
                    )
                self.readers[name] = reader
        if expected.keys() != self.readers.keys():
            missing = sorted(expected.keys() - self.readers.keys())
            raise ValueError(f"checkpoint is missing tensors: {missing[:8]}")

    def tensor(self, name: str) -> np.ndarray:
        return self.readers[name].get_tensor(name)
