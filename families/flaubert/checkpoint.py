# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and load the FlauBERT encoder and tied masked language model head."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    width: int
    heads: int
    layers: int
    vocab: int
    positions: int
    epsilon: float
    pad_id: int
    mask_id: int


# Defaults follow FlaubertConfig in Transformers 5.2.
_REQUIRED_MODES = {
    "encoder_only": True,
    "is_encoder": True,
    "causal": False,
    "gelu_activation": True,
    "pre_norm": False,
    "sinusoidal_embeddings": False,
    "share_inout_emb": True,
    "tie_word_embeddings": True,
    "asm": False,
    "n_langs": 1,
}


def _unique_keys(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"duplicate configuration key: {key}")
        result[key] = value
    return result


def load_config(directory):
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"),
                     object_pairs_hook=_unique_keys)
    if not isinstance(raw, dict) or raw.get("model_type") != "flaubert":
        raise ValueError("expected FlauBERT config.json")
    if raw.get("architectures") != ["FlaubertWithLMHeadModel"]:
        raise ValueError("FlauBERT requires FlaubertWithLMHeadModel")
    for field, supported in _REQUIRED_MODES.items():
        value = raw.get(field, supported)
        if type(value) is not type(supported) or value != supported:
            raise ValueError(f"unsupported FlauBERT configuration: {field}={value!r}")

    def integer(name, minimum, maximum):
        value = raw.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"FlauBERT {name} must be an integer in [{minimum}, {maximum}]")
        return value

    width = integer("emb_dim", 1, 4096)
    heads = integer("n_heads", 1, width)
    if width % heads:
        raise ValueError("FlauBERT emb_dim must be divisible by n_heads")
    vocab = integer("vocab_size", 2, 262144)
    epsilon = raw.get("layer_norm_eps", 1e-12)
    smallest_normal = float(np.finfo(np.float32).tiny)
    if type(epsilon) not in (float, int) or not smallest_normal <= epsilon <= 1:
        raise ValueError("FlauBERT layer_norm_eps must be normal FP32 and no larger than one")
    pad_id = integer("pad_index", 0, vocab - 1)
    if "pad_token_id" in raw and integer("pad_token_id", 0, vocab - 1) != pad_id:
        raise ValueError("FlauBERT pad_index and pad_token_id must agree")
    mask_id = integer("mask_index", 0, vocab - 1)
    if pad_id == mask_id:
        raise ValueError("FlauBERT pad and mask IDs must differ")
    return Config(width, heads, integer("n_layers", 1, 64), vocab,
                  integer("max_position_embeddings", 2, 512), float(epsilon), pad_id, mask_id)


def weight_shapes(config):
    width = config.width
    shapes = {
        "transformer.embeddings.weight": (config.vocab, width),
        "transformer.position_embeddings.weight": (config.positions, width),
        "transformer.layer_norm_emb.weight": (width,),
        "transformer.layer_norm_emb.bias": (width,),
        "pred_layer.proj.bias": (config.vocab,),
    }
    for index in range(config.layers):
        for projection in ("q_lin", "k_lin", "v_lin", "out_lin"):
            root = f"transformer.attentions.{index}.{projection}"
            shapes[f"{root}.weight"] = (width, width)
            shapes[f"{root}.bias"] = (width,)
        for norm in ("layer_norm1", "layer_norm2"):
            shapes[f"transformer.{norm}.{index}.weight"] = (width,)
            shapes[f"transformer.{norm}.{index}.bias"] = (width,)
        for name, result_width, input_width in (("lin1", 4 * width, width),
                                                ("lin2", width, 4 * width)):
            root = f"transformer.ffns.{index}.{name}"
            shapes[f"{root}.weight"] = (result_width, input_width)
            shapes[f"{root}.bias"] = (result_width,)
    return shapes


def load_weights(directory, config):
    import torch

    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("FlauBERT checkpoint must be a tensor mapping")

    def tensor(name, shape):
        value = state.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"FlauBERT tensor {name} must have shape {shape}")
        if value.layout != torch.strided or value.dtype not in (
            torch.float32, torch.float16, torch.bfloat16
        ):
            raise ValueError(f"FlauBERT tensor {name} has an unsupported storage type")
        return value.detach()

    weights = {}
    for name, shape in weight_shapes(config).items():
        value = tensor(name, shape).to(dtype=torch.float32).contiguous().numpy()
        if not np.isfinite(value).all():
            raise ValueError(f"FlauBERT tensor {name} contains a non-finite value")
        weights[name] = value
    if "pred_layer.proj.weight" in state:
        embedding = weights["transformer.embeddings.weight"]
        tied = tensor("pred_layer.proj.weight", embedding.shape).to(dtype=torch.float32).numpy()
        if not np.array_equal(tied, embedding):
            raise ValueError("FlauBERT projection weight must match the tied token embedding")
    return weights
