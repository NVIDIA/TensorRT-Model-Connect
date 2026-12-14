# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V-SPLADE checkpoint tensor names and exact shape requirements."""

import ml_dtypes
import numpy as np

VISION = "encoder.encoder.model.vision_model"
TEXT = "encoder.encoder.model.text_model"
CONNECTOR = "encoder.encoder.model.connector.modality_projection.proj"
HEAD = "encoder.mlm_head"


def _shapes(vision, text):
    width = text["hidden_size"]
    vision_width = vision["hidden_size"]
    patch = vision["patch_size"]
    grid = vision["image_size"] // patch
    expanded = text["intermediate_size"]
    vision_expanded = vision["intermediate_size"]
    vocab = text["base_vocabulary"]
    shapes = {
        f"{VISION}.embeddings.patch_embedding.weight": (vision_width, 3, patch, patch),
        f"{VISION}.embeddings.patch_embedding.bias": (vision_width,),
        f"{VISION}.embeddings.position_embedding.weight": (grid * grid, vision_width),
        f"{VISION}.post_layernorm.weight": (vision_width,),
        f"{VISION}.post_layernorm.bias": (vision_width,),
        f"{CONNECTOR}.weight": (width, vision_width * vision["pixel_shuffle_factor"] ** 2),
        f"{TEXT}.embeddings.tok_embeddings.weight": (vocab, width),
        f"{TEXT}.embeddings.tok_embeddings.additional_embedding.weight": (
            text["vocab_size"] - vocab,
            width,
        ),
        f"{TEXT}.embeddings.norm.weight": (width,),
        f"{TEXT}.final_norm.weight": (width,),
        f"{HEAD}.dense.weight": (width, width),
        f"{HEAD}.dense.bias": (width,),
        f"{HEAD}.norm.weight": (width,),
        f"{HEAD}.norm.bias": (width,),
        f"{HEAD}.decoder.weight": (vocab, width),
        f"{HEAD}.decoder.bias": (vocab,),
    }
    for layer in range(vision["num_hidden_layers"]):
        prefix = f"{VISION}.encoder.layers.{layer}"
        for name in ("layer_norm1", "layer_norm2"):
            shapes[f"{prefix}.{name}.weight"] = (vision_width,)
            shapes[f"{prefix}.{name}.bias"] = (vision_width,)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{prefix}.self_attn.{name}.weight"] = (vision_width, vision_width)
            shapes[f"{prefix}.self_attn.{name}.bias"] = (vision_width,)
        shapes[f"{prefix}.mlp.fc1.weight"] = (vision_expanded, vision_width)
        shapes[f"{prefix}.mlp.fc1.bias"] = (vision_expanded,)
        shapes[f"{prefix}.mlp.fc2.weight"] = (vision_width, vision_expanded)
        shapes[f"{prefix}.mlp.fc2.bias"] = (vision_width,)
    for layer in range(text["num_hidden_layers"]):
        prefix = f"{TEXT}.layers.{layer}"
        if layer:
            shapes[f"{prefix}.attn_norm.weight"] = (width,)
        shapes[f"{prefix}.mlp_norm.weight"] = (width,)
        shapes[f"{prefix}.attn.Wqkv.weight"] = (3 * width, width)
        shapes[f"{prefix}.attn.Wo.weight"] = (width, width)
        shapes[f"{prefix}.mlp.Wi.weight"] = (2 * expanded, width)
        shapes[f"{prefix}.mlp.Wo.weight"] = (width, expanded)
    return shapes


def _validate(source, shapes):
    available = set(source.keys())
    for name, expected in shapes.items():
        if name not in available:
            raise ValueError(f"Missing V-SPLADE checkpoint tensor {name}")
        header = source.get_slice(name)
        if tuple(header.get_shape()) != expected or header.get_dtype() != "BF16":
            raise ValueError(
                f"V-SPLADE checkpoint tensor {name} must be BF16 with shape {expected}"
            )


def bf16_weights(directory, vision, text):
    from safetensors import safe_open

    shapes = _shapes(vision, text)
    with safe_open(directory / "model.safetensors", framework="numpy") as source:
        _validate(source, shapes)
        weights = {}
        for name in shapes:
            tensor = source.get_tensor(name)
            if tensor.dtype != np.dtype(ml_dtypes.bfloat16):
                raise ValueError(f"Unexpected V-SPLADE BF16 array dtype for {name}: {tensor.dtype}")
            weights[name] = tensor.view(np.uint16)
        return weights
