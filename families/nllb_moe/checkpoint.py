# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate NLLB-MoE metadata and read its sharded FP32 checkpoint."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


_INT32_MAX = 2**31 - 1
_MAX_STACK_DEPTH = 24
_SHARD_NAME = re.compile(r"pytorch_model-[0-9]{5}-of-[0-9]{5}\.bin")


def _positive_int(config, key, default=None):
    value = config.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"NLLB-MoE requires a positive integer {key}")
    return value


@dataclass(frozen=True)
class Stack:
    depth: int
    attention_heads: int
    ffn_width: int
    sparse_layers: tuple[int, ...]

    @classmethod
    def from_dict(cls, config, name, width):
        depth = _positive_int(config, f"{name}_layers")
        if depth > _MAX_STACK_DEPTH:
            raise ValueError(f"NLLB-MoE {name} depth exceeds {_MAX_STACK_DEPTH} layers")
        heads = _positive_int(config, f"{name}_attention_heads")
        ffn_width = _positive_int(config, f"{name}_ffn_dim")
        step = _positive_int(config, f"{name}_sparse_step", 4)
        if width % heads:
            raise ValueError(f"NLLB-MoE width must be divisible by the {name} head count")
        return cls(depth, heads, ffn_width, tuple(range(step - 1, depth, step)))


@dataclass(frozen=True)
class Config:
    width: int
    vocab_size: int
    pad_id: int
    max_sequence_length: int
    num_experts: int
    expert_scale: float
    scale_embedding: bool
    mask_expert_padding: bool
    encoder: Stack
    decoder: Stack

    @classmethod
    def from_dict(cls, config, max_sequence_length):
        if config.get("model_type") != "nllb-moe" or config.get("architectures") != [
            "NllbMoeModel"
        ]:
            raise ValueError("NLLB-MoE requires NllbMoeModel checkpoint metadata")
        native_dtype = config.get("dtype", config.get("torch_dtype", "float32"))
        if native_dtype != "float32" or config.get("router_dtype", "float32") != "float32":
            raise ValueError("NLLB-MoE requires FP32 weights and router")
        capacity = config.get("moe_eval_capacity_token_fraction", 1.0)
        if (
            config.get("activation_function", "relu") != "relu"
            or config.get("second_expert_policy", "all") != "all"
            or type(capacity) not in (float, int)
            or capacity != 1.0
            or config.get("normalize_router_prob_before_dropping", False) is not False
            or config.get("batch_prioritized_routing", False) is not False
            or config.get("router_bias", False) is not False
        ):
            raise ValueError(
                "NLLB-MoE requires ReLU and the checkpoint's deterministic top-two routing"
            )
        scale_embedding = config.get("scale_embedding", True)
        ignore_padding = config.get("router_ignore_padding_tokens", False)
        if not isinstance(scale_embedding, bool) or not isinstance(ignore_padding, bool):
            raise ValueError("NLLB-MoE expects boolean embedding and router flags")
        width = _positive_int(config, "d_model")
        vocab_size = _positive_int(config, "vocab_size")
        experts = _positive_int(config, "num_experts")
        if width < 4 or experts < 2:
            raise ValueError("NLLB-MoE requires at least four hidden features and two experts")
        if width > _INT32_MAX or vocab_size > _INT32_MAX:
            raise ValueError("NLLB-MoE width and vocabulary must fit int32")
        pad = config.get("pad_token_id", 1)
        if type(pad) is not int or not 0 <= pad < vocab_size:
            raise ValueError("NLLB-MoE pad token is outside the vocabulary")
        dropout = config.get("moe_token_dropout", 0.2)
        if type(dropout) not in (int, float) or not 0.0 <= dropout <= 1.0:
            raise ValueError("NLLB-MoE expert dropout must lie in [0, 1]")
        maximum = _positive_int(config, "max_position_embeddings")
        limit = min(64, maximum) if max_sequence_length is None else max_sequence_length
        if type(limit) is not int or not 1 <= limit <= maximum:
            raise ValueError("NLLB-MoE sequence length is outside the checkpoint range")
        if pad + limit >= _INT32_MAX:
            raise ValueError("NLLB-MoE position table dimensions must fit int32")
        return cls(
            width,
            vocab_size,
            pad,
            limit,
            experts,
            1.0 - dropout,
            scale_embedding,
            not ignore_padding,
            Stack.from_dict(config, "encoder", width),
            Stack.from_dict(config, "decoder", width),
        )


def load_json(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate key {key!r} in {path.name}")
            result[key] = value
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def load_weight_index(root):
    weights = load_json(Path(root) / "pytorch_model.bin.index.json")
    mapping = weights.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("NLLB-MoE checkpoint weight map is missing")
    for value in mapping.values():
        if not isinstance(value, str) or not _SHARD_NAME.fullmatch(value):
            raise ValueError(f"Invalid NLLB-MoE weight shard name: {value!r}")
    return mapping


class Weights:
    """Map shard storages on demand and retain only shards used by this stage."""

    def __init__(self, root, mapping):
        self.root = Path(root)
        self.mapping = mapping
        self.shards = {}

    def get(self, name, shape):
        import torch

        filename = self.mapping[name]
        if filename not in self.shards:
            self.shards[filename] = torch.load(
                self.root / filename, map_location="cpu", weights_only=True, mmap=True
            )
        tensor = self.shards[filename][name]
        if (
            tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"NLLB-MoE weight {name} must be contiguous FP32 with shape {shape}")
        return tensor.numpy()
