# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate the checkpoint's BF16 tensors without executing model code."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open


BF16 = np.dtype(ml_dtypes.bfloat16)
TEXT = "model.language_model"
VISION = "model.visual"


def read_object(path: Path) -> dict:
    def unique_mapping(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate key {key!r} in {path.name}")
            result[key] = value
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_mapping)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _linear(shapes, name, output, input_width, bias=True):
    shapes[f"{name}.weight"] = (output, input_width)
    if bias:
        shapes[f"{name}.bias"] = (output,)


def _norm(shapes, name, width, bias=True):
    shapes[f"{name}.weight"] = (width,)
    if bias:
        shapes[f"{name}.bias"] = (width,)


def _text_shapes(cfg):
    shapes = {f"{TEXT}.embed_tokens.weight": (cfg.vocab_size, cfg.width)}
    _norm(shapes, f"{TEXT}.norm", cfg.width, bias=False)
    for index in range(len(cfg.sliding_layers)):
        layer = f"{TEXT}.layers.{index}"
        _norm(shapes, f"{layer}.input_layernorm", cfg.width, bias=False)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            width = cfg.head_dim * cfg.kv_heads if name in ("k_proj", "v_proj") else cfg.width
            _linear(shapes, f"{layer}.self_attn.{name}", width, cfg.width, bias=False)
        _linear(shapes, f"{layer}.mlp.gate_proj", cfg.intermediate, cfg.width, bias=False)
        _linear(shapes, f"{layer}.mlp.up_proj", cfg.intermediate, cfg.width, bias=False)
        _linear(shapes, f"{layer}.mlp.down_proj", cfg.width, cfg.intermediate, bias=False)
    return shapes


def _vision_shapes(cfg, text_width):
    shapes = {
        f"{VISION}.patch_embed.proj.weight": (
            cfg.width,
            3,
            cfg.temporal_patch_size,
            cfg.patch_size,
            cfg.patch_size,
        ),
        f"{VISION}.patch_embed.proj.bias": (cfg.width,),
        f"{VISION}.pos_embed.weight": (cfg.position_side**2, cfg.width),
    }
    for index in range(cfg.depth):
        layer = f"{VISION}.blocks.{index}"
        for name in ("norm1", "norm2"):
            _norm(shapes, f"{layer}.{name}", cfg.width)
        _linear(shapes, f"{layer}.attn.qkv", 3 * cfg.width, cfg.width)
        _linear(shapes, f"{layer}.attn.proj", cfg.width, cfg.width)
        _linear(shapes, f"{layer}.mlp.linear_fc1", cfg.intermediate, cfg.width)
        _linear(shapes, f"{layer}.mlp.linear_fc2", cfg.width, cfg.intermediate)
    packed_width = cfg.width * cfg.merge_size**2
    mergers = [f"{VISION}.merger"]
    mergers.extend(f"{VISION}.deepstack_merger_list.{i}" for i in range(len(cfg.deepstack_layers)))
    for index, name in enumerate(mergers):
        _norm(shapes, f"{name}.norm", packed_width if index else cfg.width)
        _linear(shapes, f"{name}.linear_fc1", packed_width, packed_width)
        _linear(shapes, f"{name}.linear_fc2", text_width, packed_width)
    return shapes


class Checkpoint:
    def __init__(self, directory, config):
        self._reader = safe_open(Path(directory) / "model.safetensors", framework="numpy")
        expected = _text_shapes(config.text) | _vision_shapes(config.vision, config.text.width)
        actual = set(self._reader.keys())
        if actual != expected.keys():
            missing = sorted(expected.keys() - actual)[:8]
            extra = sorted(actual - expected.keys())[:8]
            raise ValueError(f"unexpected checkpoint layout (missing={missing}, extra={extra})")
        for key, shape in expected.items():
            header = self._reader.get_slice(key)
            if header.get_dtype() != "BF16" or tuple(header.get_shape()) != shape:
                raise ValueError(f"{key} must be BF16 with shape {shape}")

    def __call__(self, key):
        return self._reader.get_tensor(key)
