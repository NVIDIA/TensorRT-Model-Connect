# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original GOT-OCR 2.0 safetensors mapping and layout validation."""

import numpy as np
from safetensors import safe_open

from .config import IMAGE_SIZE, TEXT, VISION

LANGUAGE = "language_model.model."
VISION_TOWER = "vision_tower."
PROJECTOR = "multi_modal_projector."
EMBEDDING = LANGUAGE + "embed_tokens.weight"


def expected_shapes():
    """Describe every tensor in the published conditional-generation checkpoint."""
    shapes = {EMBEDDING: (TEXT["vocab_size"], TEXT["hidden_size"]),
              LANGUAGE + "norm.weight": (TEXT["hidden_size"],)}
    for layer in range(TEXT["num_hidden_layers"]):
        prefix = f"{LANGUAGE}layers.{layer}."
        width, middle = TEXT["hidden_size"], TEXT["intermediate_size"]
        shapes.update({prefix + suffix: shape for suffix, shape in {
            "input_layernorm.weight": (width,), "post_attention_layernorm.weight": (width,),
            "self_attn.q_proj.weight": (width, width), "self_attn.q_proj.bias": (width,),
            "self_attn.k_proj.weight": (width, width), "self_attn.k_proj.bias": (width,),
            "self_attn.v_proj.weight": (width, width), "self_attn.v_proj.bias": (width,),
            "self_attn.o_proj.weight": (width, width),
            "mlp.gate_proj.weight": (middle, width), "mlp.up_proj.weight": (middle, width),
            "mlp.down_proj.weight": (width, middle),
        }.items()})
    width, middle, neck = VISION["hidden_size"], VISION["mlp_dim"], VISION["output_channels"]
    patch = VISION["patch_size"]
    grid = IMAGE_SIZE // patch
    shapes.update({VISION_TOWER + suffix: shape for suffix, shape in {
        "pos_embed": (1, grid, grid, width),
        "patch_embed.projection.weight": (width, 3, patch, patch), "patch_embed.projection.bias": (width,),
        "neck.conv1.weight": (neck, width, 1, 1), "neck.conv2.weight": (neck, neck, 3, 3),
        "neck.layer_norm1.weight": (neck,), "neck.layer_norm1.bias": (neck,),
        "neck.layer_norm2.weight": (neck,), "neck.layer_norm2.bias": (neck,),
    }.items()})
    for layer in range(VISION["num_hidden_layers"]):
        prefix = f"{VISION_TOWER}layers.{layer}."
        size = grid if layer in VISION["global_attn_indexes"] else VISION["window_size"]
        relative = (2 * size - 1, width // VISION["num_attention_heads"])
        shapes.update({prefix + suffix: shape for suffix, shape in {
            "layer_norm1.weight": (width,), "layer_norm1.bias": (width,),
            "layer_norm2.weight": (width,), "layer_norm2.bias": (width,),
            "attn.qkv.weight": (3 * width, width), "attn.qkv.bias": (3 * width,),
            "attn.rel_pos_h": relative, "attn.rel_pos_w": relative,
            "attn.proj.weight": (width, width), "attn.proj.bias": (width,),
            "mlp.lin1.weight": (middle, width), "mlp.lin1.bias": (middle,),
            "mlp.lin2.weight": (width, middle), "mlp.lin2.bias": (width,),
        }.items()})
    hidden = TEXT["hidden_size"]
    shapes.update({PROJECTOR + suffix: shape for suffix, shape in {
        "conv_upsampler1.weight": (neck * 2, neck, 3, 3),
        "conv_upsampler2.weight": (hidden, neck * 2, 3, 3),
        "multimodal_projector.weight": (hidden, hidden),
        "multimodal_projector.bias": (hidden,),
    }.items()})
    return shapes


def validate_checkpoint(path):
    """Reject bad shapes, weights, or unexpected topology before compilation."""
    shapes = expected_shapes()
    with safe_open(path, framework="np") as tensors:
        names = set(tensors.keys())
        if names != shapes.keys():
            raise ValueError(f"GOT-OCR 2.0 tensor inventory differs: missing {sorted(shapes.keys() - names)}, "
                             f"extra {sorted(names - shapes.keys())}")
        for name, shape in shapes.items():
            tensor = tensors.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "BF16":
                raise ValueError(f"GOT-OCR 2.0 tensor {name} has incompatible shape or storage type")


def load_weights(path, prefixes):
    """Read full-precision views of weights for one engine."""
    with safe_open(path, framework="pt", device="cpu") as tensors:
        weights = {}
        for name in tensors.keys():
            if not name.startswith(prefixes):
                continue
            value = tensors.get_tensor(name).float().numpy()
            if not np.isfinite(value).all():
                raise ValueError(f"GOT-OCR 2.0 tensor {name} contains nonfinite values")
            weights[name] = value
    return weights
