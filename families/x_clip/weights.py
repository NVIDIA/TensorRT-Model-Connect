# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named TensorRT constants for the checkpoint's safetensors layout."""

from .config import EMBED, FRAMES, LAYERS, PATCH, PATCHES, PROMPT_LAYERS, TEXT, TOKENS, VISION, VOCAB


def _attention(prefix, width, *, output="out_proj", bias=True):
    shapes = {f"{prefix}{part}.weight": (width, width) for part in ("q_proj", "k_proj", "v_proj")}
    if bias:
        shapes.update({f"{prefix}{part}.bias": (width,) for part in ("q_proj", "k_proj", "v_proj")})
    shapes.update(_linear(prefix + output, width, width))
    return shapes


def _linear(prefix, output, source):
    return {prefix + ".weight": (output, source), prefix + ".bias": (output,)}


def _norm(prefix, width):
    return {prefix + ".weight": (width,), prefix + ".bias": (width,)}


def _encoder_block(prefix, width, *, message=False):
    shapes = _attention(prefix + "self_attn.", width)
    for norm in ("layer_norm1", "layer_norm2"):
        shapes.update(_norm(prefix + norm, width))
    shapes.update(_linear(prefix + "mlp.fc1", 4 * width, width))
    shapes.update(_linear(prefix + "mlp.fc2", width, 4 * width))
    if message:
        shapes.update(_linear(prefix + "message_fc", width, width))
        shapes.update(_norm(prefix + "message_ln", width))
        shapes.update(_attention(prefix + "message_attn.", width))
    return shapes


def expected_header():
    shapes = {
        "logit_scale": (),
        "mit.position_embedding": (1, FRAMES, EMBED),
        "prompts_generator.alpha": (EMBED,),
        "prompts_visual_projection": (VISION, EMBED),
        "text_projection.weight": (EMBED, TEXT),
        "visual_projection.weight": (EMBED, VISION),
        "text_model.embeddings.position_embedding.weight": (TOKENS, TEXT),
        "text_model.embeddings.token_embedding.weight": (VOCAB, TEXT),
        "vision_model.embeddings.class_embedding": (VISION,),
        "vision_model.embeddings.patch_embedding.weight": (VISION, 3, PATCH, PATCH),
        "vision_model.embeddings.position_embedding.weight": (PATCHES + 1, VISION),
    }
    for name, width in (
        ("text_model.final_layer_norm", TEXT),
        ("vision_model.pre_layernorm", VISION),
        ("vision_model.post_layernorm", VISION),
        ("prompts_visual_layernorm", VISION),
        ("prompts_generator.layernorm", EMBED),
    ):
        shapes.update(_norm(name, width))
    for index in range(LAYERS):
        shapes.update(_encoder_block(f"text_model.encoder.layers.{index}.", TEXT))
        shapes.update(_encoder_block(f"vision_model.encoder.layers.{index}.", VISION, message=True))
    shapes.update(_encoder_block("mit.encoder.layers.0.", EMBED))
    for index in range(PROMPT_LAYERS):
        prefix = f"prompts_generator.decoder.{index}."
        shapes.update(_attention(prefix + "cross_attn.", EMBED, output="proj", bias=False))
        shapes.update(_norm(prefix + "norm1", EMBED))
        shapes.update(_norm(prefix + "norm3", EMBED))
        shapes.update(_linear(prefix + "mlp.0", 4 * EMBED, EMBED))
        shapes.update(_linear(prefix + "mlp.3", EMBED, 4 * EMBED))
    return {
        **{key: ("F32", shape) for key, shape in shapes.items()},
        "text_model.embeddings.position_ids": ("I64", (1, TOKENS)),
        "vision_model.embeddings.position_ids": ("I64", (1, PATCHES + 1)),
    }


def validate_header(header):
    expected = expected_header()
    for key, entry in expected.items():
        if header.get(key) != entry:
            raise ValueError(f"X-CLIP tensor {key}: expected {entry}, got {header.get(key)}")
    extra = sorted(header.keys() - expected.keys())
    if extra:
        raise ValueError(f"unexpected X-CLIP tensors: {', '.join(extra)}")


def load_weights(path):
    import numpy as np
    from safetensors import safe_open

    with safe_open(path, framework="np") as handle:
        header = {}
        for key in handle.keys():
            tensor = handle.get_slice(key)
            header[key] = (tensor.get_dtype(), tuple(tensor.get_shape()))
        validate_header(header)
        weights = {}
        for key, (dtype, shape) in header.items():
            tensor = handle.get_tensor(key)
            if dtype == "I64":
                if not np.array_equal(tensor, np.arange(shape[1])[None, :]):
                    raise ValueError(f"X-CLIP tensor {key} is not the configured position range")
            else:
                if not np.isfinite(tensor).all():
                    raise ValueError(f"X-CLIP tensor {key} contains nonfinite values")
                weights[key] = tensor
        return weights
