# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor names and BF16 storage shapes for the pinned Diffusers Edge release."""

from collections.abc import Mapping


HIDDEN = 2048
HEADS = 16
HEAD_DIM = 128
TEXT_INPUT = 100352
TEXT_HIDDEN = 1024


def _parameters(prefix: str, *, patch_width: int) -> dict[str, tuple[int, ...]]:
    return {
        f"{prefix}patch_embed.proj.weight": (HIDDEN, patch_width),
        f"{prefix}time_embed.norm.weight": (HIDDEN,),
        f"{prefix}time_embed.t_embedder.linear_1.weight": (HIDDEN, HIDDEN),
        f"{prefix}time_embed.t_embedder.linear_2.weight": (3 * HIDDEN, HIDDEN),
        f"{prefix}crossattn_proj.0.weight": (TEXT_HIDDEN, TEXT_INPUT),
        f"{prefix}crossattn_proj.0.bias": (TEXT_HIDDEN,),
        f"{prefix}img_context_proj.0.weight": (HIDDEN, 1152),
        f"{prefix}img_context_proj.0.bias": (HIDDEN,),
    }


def _block(prefix: str) -> dict[str, tuple[int, ...]]:
    result = {
        f"{prefix}.ff.net.0.proj.weight": (4 * HIDDEN, HIDDEN),
        f"{prefix}.ff.net.2.weight": (HIDDEN, 4 * HIDDEN),
    }
    for norm in ("norm1", "norm2", "norm3"):
        result.update(
            {
                f"{prefix}.{norm}.linear_1.weight": (256, HIDDEN),
                f"{prefix}.{norm}.linear_2.weight": (3 * HIDDEN, 256),
            }
        )
    for name, context in (("attn1", HIDDEN), ("attn2", TEXT_HIDDEN)):
        attention = f"{prefix}.{name}"
        result.update(
            {
                f"{attention}.norm_k.weight": (HEAD_DIM,),
                f"{attention}.norm_q.weight": (HEAD_DIM,),
                f"{attention}.to_k.weight": (HIDDEN, context),
                f"{attention}.to_out.0.weight": (HIDDEN, HIDDEN),
                f"{attention}.to_q.weight": (HIDDEN, HIDDEN),
                f"{attention}.to_v.weight": (HIDDEN, context),
            }
        )
    for projection in ("q", "k", "v"):
        result[f"{prefix}.attn2.{projection}_img.weight"] = (HIDDEN, HIDDEN)
    for projection in ("q", "k"):
        result[f"{prefix}.attn2.{projection}_img_norm.weight"] = (HEAD_DIM,)
    return result


def transformer_shapes() -> dict[str, tuple[int, ...]]:
    result = _parameters("", patch_width=72)
    result.update(
        {
            "norm_out.linear_1.weight": (256, HIDDEN),
            "norm_out.linear_2.weight": (2 * HIDDEN, 256),
            "proj_out.weight": (64, HIDDEN),
        }
    )
    for index in range(28):
        result.update(_block(f"transformer_blocks.{index}"))
    return result


def controlnet_shapes() -> dict[str, tuple[int, ...]]:
    result = _parameters("", patch_width=520)
    result["patch_embed_base.proj.weight"] = (HIDDEN, 72)
    result["control_blocks.0.before_proj.weight"] = (HIDDEN, HIDDEN)
    result["control_blocks.0.before_proj.bias"] = (HIDDEN,)
    for index in range(4):
        prefix = f"control_blocks.{index}"
        result.update(_block(prefix))
        result[f"{prefix}.after_proj.weight"] = (HIDDEN, HIDDEN)
        result[f"{prefix}.after_proj.bias"] = (HIDDEN,)
    return result


def validate_tensors(
    shapes: Mapping[str, tuple[int, ...]],
    metadata: Mapping[str, tuple[tuple[int, ...], str]],
) -> None:
    for name, shape in shapes.items():
        if name not in metadata:
            raise ValueError(f"Missing tensor {name}")
        actual_shape, dtype = metadata[name]
        if actual_shape != shape:
            raise ValueError(f"Tensor {name} has shape {actual_shape}, expected {shape}")
        if dtype != "BF16":
            raise ValueError(f"Tensor {name} has dtype {dtype}, expected BF16")
