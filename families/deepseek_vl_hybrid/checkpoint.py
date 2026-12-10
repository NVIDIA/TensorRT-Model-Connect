# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor schema and sharded load for DeepSeek-VL-7B-Chat."""

from collections import defaultdict
import json
import re

import numpy as np
from safetensors import safe_open


LANGUAGE = "model.language_model."
EMBEDDING = LANGUAGE + "embed_tokens.weight"
LOGITS = "lm_head.weight"
SIGLIP = "model.vision_model.vision_model."
SAM = "model.high_res_vision_model.vision_encoder."
EARLY_NECK = "model.high_res_vision_neck."
SAM_PROJECTION = "model.high_res_vision_proj."
SAM_ALPHA = "model.high_res_vision_alpha"
ALIGNER = "model.aligner."
HIDDEN = 4096
VOCAB = 102400
LAYERS = 30
HEADS = 32
HEAD_DIM = 128
IMAGE_TOKENS = 576
SIGLIP_SIZE = 384
SAM_SIZE = 1024
SAM_GLOBAL_LAYERS = (2, 5, 8, 11)


def _linear(shapes, prefix, output, inputs, *, bias=True):
    shapes[prefix + ".weight"] = (output, inputs)
    if bias:
        shapes[prefix + ".bias"] = (output,)


def _norm(shapes, prefix, width, *, bias=True):
    shapes[prefix + ".weight"] = (width,)
    if bias:
        shapes[prefix + ".bias"] = (width,)


def _neck(shapes, prefix):
    shapes[prefix + "conv1.weight"] = (256, 768, 1, 1)
    shapes[prefix + "conv2.weight"] = (256, 256, 3, 3)
    for index in (1, 2):
        _norm(shapes, f"{prefix}layer_norm{index}", 256)


def expected_shapes():
    """Return the exact native FP16 tensor schema, including untied embeddings."""
    shapes = {
        EMBEDDING: (VOCAB, HIDDEN),
        LOGITS: (VOCAB, HIDDEN),
        LANGUAGE + "norm.weight": (HIDDEN,),
        SAM_ALPHA: (1,),
        SAM + "pos_embed": (1, 64, 64, 768),
        SAM + "patch_embed.projection.weight": (768, 3, 16, 16),
        SAM + "patch_embed.projection.bias": (768,),
        SIGLIP + "embeddings.patch_embedding.weight": (1024, 3, 16, 16),
        SIGLIP + "embeddings.patch_embedding.bias": (1024,),
        SIGLIP + "embeddings.position_embedding.weight": (IMAGE_TOKENS, 1024),
        SAM_PROJECTION + "conv1.weight": (512, 256, 3, 3),
        SAM_PROJECTION + "conv2.weight": (1024, 512, 3, 3),
    }
    for index in range(LAYERS):
        prefix = f"{LANGUAGE}layers.{index}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            _norm(shapes, prefix + name, HIDDEN, bias=False)
        for projection in ("q", "k", "v", "o"):
            _linear(shapes, f"{prefix}self_attn.{projection}_proj", HIDDEN, HIDDEN, bias=False)
        _linear(shapes, prefix + "mlp.gate_proj", 11008, HIDDEN, bias=False)
        _linear(shapes, prefix + "mlp.up_proj", 11008, HIDDEN, bias=False)
        _linear(shapes, prefix + "mlp.down_proj", HIDDEN, 11008, bias=False)
    for index in range(24):
        prefix = f"{SIGLIP}encoder.layers.{index}."
        for norm in ("layer_norm1", "layer_norm2"):
            _norm(shapes, prefix + norm, 1024)
        for projection in ("q", "k", "v", "out"):
            _linear(shapes, f"{prefix}self_attn.{projection}_proj", 1024, 1024)
        _linear(shapes, prefix + "mlp.fc1", 4096, 1024)
        _linear(shapes, prefix + "mlp.fc2", 1024, 4096)
    _norm(shapes, SIGLIP + "post_layernorm", 1024)
    for index in range(12):
        prefix = f"{SAM}layers.{index}."
        for norm in ("layer_norm1", "layer_norm2"):
            _norm(shapes, prefix + norm, 768)
        _linear(shapes, prefix + "attn.qkv", 3 * 768, 768)
        _linear(shapes, prefix + "attn.proj", 768, 768)
        size = 64 if index in SAM_GLOBAL_LAYERS else 14
        for axis in ("h", "w"):
            shapes[prefix + "attn.rel_pos_" + axis] = (2 * size - 1, 64)
        _linear(shapes, prefix + "mlp.lin1", 3072, 768)
        _linear(shapes, prefix + "mlp.lin2", 768, 3072)
    _neck(shapes, SAM + "neck.")
    _neck(shapes, EARLY_NECK)
    _linear(shapes, ALIGNER + "vision_proj", HIDDEN // 2, 1024)
    _linear(shapes, ALIGNER + "high_res_vision_proj", HIDDEN // 2, 1024)
    _linear(shapes, ALIGNER + "proj", HIDDEN, HIDDEN)
    return shapes


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"DeepSeek-VL Hybrid JSON contains duplicate key {name}")
        result[name] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def validate_checkpoint(directory):
    """Check the index and every tensor header before loading weights."""
    shapes = expected_shapes()
    index = read_json(directory / "model.safetensors.index.json")
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or mapping.keys() != shapes.keys():
        raise ValueError("DeepSeek-VL Hybrid checkpoint index has an incompatible tensor inventory")
    shards = defaultdict(set)
    for name, filename in mapping.items():
        if not isinstance(filename, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]+\.safetensors", filename
        ):
            raise ValueError("DeepSeek-VL Hybrid checkpoint index contains an invalid shard name")
        shards[directory / filename].add(name)
    for path, names in shards.items():
        with safe_open(path, framework="np") as tensors:
            if set(tensors.keys()) != names:
                raise ValueError(
                    f"DeepSeek-VL Hybrid index disagrees with the tensor inventory in {path.name}"
                )
            for name in names:
                tensor = tensors.get_slice(name)
                if tuple(tensor.get_shape()) != shapes[name] or tensor.get_dtype() != "F16":
                    raise ValueError(
                        f"DeepSeek-VL Hybrid tensor {name} has an incompatible shape or storage type"
                    )
    return tuple(shards)


def load_weights(paths, prefixes):
    """Read the specified engine's constants in their original storage type."""
    weights = {}
    for path in paths:
        with safe_open(path, framework="np") as tensors:
            for name in tensors.keys():
                if name.startswith(prefixes):
                    value = tensors.get_tensor(name)
                    if not np.isfinite(value).all():
                        raise ValueError(
                            f"DeepSeek-VL Hybrid tensor {name} contains nonfinite weights"
                        )
                    weights[name] = value
    return weights
