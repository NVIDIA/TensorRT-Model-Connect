# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the float32 GPTBigCode MQA projection and tied LM-head weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import GPTBigCodeConfig

_STORED_DTYPE = "F32"


@dataclass(frozen=True)
class LayerWeights:
    attn_weight: np.ndarray  # [n_embd + 2 * head_dim, n_embd], Q followed by one K and one V head
    attn_bias: np.ndarray
    attn_proj_weight: np.ndarray  # [n_embd, n_embd]
    attn_proj_bias: np.ndarray  # [n_embd]
    ln_1_weight: np.ndarray  # [n_embd]
    ln_1_bias: np.ndarray
    fc_weight: np.ndarray  # [n_inner, n_embd]
    fc_bias: np.ndarray  # [n_inner]
    mlp_proj_weight: np.ndarray  # [n_embd, n_inner]
    mlp_proj_bias: np.ndarray  # [n_embd]
    ln_2_weight: np.ndarray  # [n_embd]
    ln_2_bias: np.ndarray


@dataclass(frozen=True)
class GPTBigCodeWeights:
    tokens_embed: np.ndarray  # [vocab_size, n_embd], also the LM head
    positions_embed: np.ndarray  # [n_positions, n_embd]
    final_norm_weight: np.ndarray
    final_norm_bias: np.ndarray
    layers: tuple[LayerWeights, ...]


def expected_shapes(config: GPTBigCodeConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor the graph reads, with the shape ``config.json`` requires."""
    embd, inner = config.n_embd, config.inner_size
    qkv = embd + 2 * config.head_dim
    shapes = {
        "transformer.wte.weight": (config.vocab_size, embd),
        "transformer.wpe.weight": (config.n_positions, embd),
        "transformer.ln_f.weight": (embd,),
        "transformer.ln_f.bias": (embd,),
    }
    for index in range(config.n_layer):
        prefix = f"transformer.h.{index}"
        shapes.update(
            {
                f"{prefix}.attn.c_attn.weight": (qkv, embd),
                f"{prefix}.attn.c_attn.bias": (qkv,),
                f"{prefix}.attn.c_proj.weight": (embd, embd),
                f"{prefix}.attn.c_proj.bias": (embd,),
                f"{prefix}.ln_1.weight": (embd,),
                f"{prefix}.ln_1.bias": (embd,),
                f"{prefix}.mlp.c_fc.weight": (inner, embd),
                f"{prefix}.mlp.c_fc.bias": (inner,),
                f"{prefix}.mlp.c_proj.weight": (embd, inner),
                f"{prefix}.mlp.c_proj.bias": (embd,),
                f"{prefix}.ln_2.weight": (embd,),
                f"{prefix}.ln_2.bias": (embd,),
            }
        )
    return shapes


def check_header(
    names_to_header: dict[str, tuple[str, tuple[int, ...]]], config: GPTBigCodeConfig
) -> None:
    """Validate the stored names, dtypes and shapes against ``config`` before reading data."""
    # Check the count before constructing names from a user-provided layer count.
    count, layers = len(names_to_header), config.n_layer
    if count != 4 + 12 * layers:
        raise ValueError(
            f"GPTBigCode checkpoint has {count} tensors; n_layer={layers} needs {4 + 12 * layers}"
        )
    expected = expected_shapes(config)
    missing = sorted(set(expected) - set(names_to_header))
    if missing:
        raise ValueError("GPTBigCode checkpoint is missing tensors: " + ", ".join(missing[:8]))
    unused = sorted(set(names_to_header) - set(expected))
    if unused:
        raise ValueError(
            "GPTBigCode checkpoint has tensors this graph does not use: " + ", ".join(unused[:8])
        )
    for name, shape in expected.items():
        dtype, stored = names_to_header[name]
        if dtype != _STORED_DTYPE:
            raise ValueError(f"GPTBigCode tensor {name} must be stored as F32, got {dtype}")
        if stored != shape:
            raise ValueError(f"GPTBigCode tensor {name} must have shape {shape}, got {stored}")


def load_weights(model_dir: Path, config: GPTBigCodeConfig) -> GPTBigCodeWeights:
    """Read every tensor of the graph from ``model.safetensors``."""
    from safetensors import safe_open

    path = model_dir / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"GPTBigCode needs model.safetensors in {model_dir}")
    with safe_open(str(path), framework="numpy") as reader:
        header = {}
        for name in reader.keys():
            view = reader.get_slice(name)
            header[name] = (view.get_dtype(), tuple(view.get_shape()))
        check_header(header, config)

        def tensor(name: str) -> np.ndarray:
            value = np.ascontiguousarray(reader.get_tensor(name), dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"GPTBigCode tensor {name} holds NaN or infinite values")
            return value

        layers = []
        for index in range(config.n_layer):
            prefix = f"transformer.h.{index}"
            layers.append(
                LayerWeights(
                    attn_weight=tensor(f"{prefix}.attn.c_attn.weight"),
                    attn_bias=tensor(f"{prefix}.attn.c_attn.bias"),
                    attn_proj_weight=tensor(f"{prefix}.attn.c_proj.weight"),
                    attn_proj_bias=tensor(f"{prefix}.attn.c_proj.bias"),
                    ln_1_weight=tensor(f"{prefix}.ln_1.weight"),
                    ln_1_bias=tensor(f"{prefix}.ln_1.bias"),
                    fc_weight=tensor(f"{prefix}.mlp.c_fc.weight"),
                    fc_bias=tensor(f"{prefix}.mlp.c_fc.bias"),
                    mlp_proj_weight=tensor(f"{prefix}.mlp.c_proj.weight"),
                    mlp_proj_bias=tensor(f"{prefix}.mlp.c_proj.bias"),
                    ln_2_weight=tensor(f"{prefix}.ln_2.weight"),
                    ln_2_bias=tensor(f"{prefix}.ln_2.bias"),
                )
            )
        return GPTBigCodeWeights(
            tokens_embed=tensor("transformer.wte.weight"),
            positions_embed=tensor("transformer.wpe.weight"),
            final_norm_weight=tensor("transformer.ln_f.weight"),
            final_norm_bias=tensor("transformer.ln_f.bias"),
            layers=tuple(layers),
        )
