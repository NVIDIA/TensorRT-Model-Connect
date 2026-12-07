# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint tensors the EoMT graph reads, checked against the configuration before loading.

Every tensor must exist with the exact safetensors dtype and shape implied by `config.json`, and
the checkpoint may contain no extra tensors beyond the training-only `criterion.empty_weight`.
All loaded float values must be finite, and `attn_mask_probs` must be deterministic at inference
(`<= 0` for unmasked blocks or `>= 1` for always-masked blocks).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import EomtConfig

# Training-only loss buffer never read during inference.
_UNUSED = frozenset({"criterion.empty_weight"})


def expected_tensors(config: EomtConfig) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return tensor name -> (shape, safetensors dtype) for every tensor read by the graph."""

    tensors: dict[str, tuple[tuple[int, ...], str]] = {}

    def add(name: str, *shape: int, dtype: str = "F32") -> None:
        tensors[name] = (tuple(shape), dtype)

    def linear(prefix: str, out_features: int, in_features: int, *, bias: bool = True) -> None:
        add(f"{prefix}.weight", out_features, in_features)
        if bias:
            add(f"{prefix}.bias", out_features)

    def norm(prefix: str, width: int) -> None:
        add(f"{prefix}.weight", width)
        add(f"{prefix}.bias", width)

    hidden = config.hidden_size
    mlp_hidden = config.mlp_hidden_size
    patch = config.patch_size
    dinov3 = config.rope_theta is not None
    patch_projection = "embeddings.patch_embeddings"
    if not dinov3:
        patch_projection += ".projection"

    add("embeddings.cls_token", 1, 1, hidden)
    add("embeddings.register_tokens", 1, config.num_register_tokens, hidden)
    add(f"{patch_projection}.weight", hidden, 3, patch, patch)
    add(f"{patch_projection}.bias", hidden)
    if not dinov3:
        add("embeddings.position_embeddings.weight", config.num_patches, hidden)

    output_proj = "o_proj" if dinov3 else "out_proj"
    up_proj, down_proj = ("up_proj", "down_proj") if dinov3 else ("fc1", "fc2")
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}"
        norm(f"{prefix}.norm1", hidden)
        for proj in ("q_proj", "k_proj", "v_proj", output_proj):
            linear(
                f"{prefix}.attention.{proj}", hidden, hidden, bias=not (dinov3 and proj == "k_proj")
            )
        add(f"{prefix}.layer_scale1.lambda1", hidden)
        norm(f"{prefix}.norm2", hidden)
        linear(f"{prefix}.mlp.{up_proj}", mlp_hidden, hidden)
        linear(f"{prefix}.mlp.{down_proj}", hidden, mlp_hidden)
        add(f"{prefix}.layer_scale2.lambda1", hidden)

    norm("layernorm", hidden)
    add("query.weight", config.num_queries, hidden)

    for block in range(config.num_upscale_blocks):
        prefix = f"upscale_block.block.{block}"
        add(f"{prefix}.conv1.weight", hidden, hidden, 2, 2)
        add(f"{prefix}.conv1.bias", hidden)
        add(f"{prefix}.conv2.weight", hidden, 1, 3, 3)
        norm(f"{prefix}.layernorm2d", hidden)

    for idx in (1, 2, 3):
        linear(f"mask_head.fc{idx}", hidden, hidden)
    linear("class_predictor", config.num_labels + 1, hidden)
    add("attn_mask_probs", config.num_blocks)
    return tensors


def _names(kind: str, names: list[str]) -> str:
    shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
    return f"{len(names)} {kind} ({shown})"


def load(model_dir: Path, config: EomtConfig) -> dict[str, np.ndarray]:
    """Validate every tensor's name, dtype, shape and finiteness from model.safetensors."""

    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"missing eomt weights: {path}")
    expected = expected_tensors(config)
    with safe_open(str(path), framework="numpy") as reader:
        names = set(reader.keys())
        missing = sorted(set(expected) - names)
        unexpected = sorted(names - set(expected) - _UNUSED)
        if missing or unexpected:
            found = [
                _names(kind, items)
                for kind, items in (("missing", missing), ("unexpected", unexpected))
                if items
            ]
            raise ValueError(
                "eomt checkpoint tensors do not match its configuration: " + "; ".join(found)
            )
        for name, (shape, dtype) in expected.items():
            header = reader.get_slice(name)
            found = (tuple(header.get_shape()), header.get_dtype())
            if found != (shape, dtype):
                raise ValueError(
                    f"eomt tensor {name} is {found[1]} {list(found[0])}, "
                    f"but the configuration implies {dtype} {list(shape)}"
                )
        weights = {name: reader.get_tensor(name) for name in expected}

    for name, array in weights.items():
        if array.dtype != np.float32:
            raise ValueError(f"eomt tensor {name} did not load as F32")
        if array.size > 0 and not np.all(np.isfinite(array)):
            raise ValueError(f"eomt tensor {name} contains non-finite values")

    probs = weights["attn_mask_probs"]
    for idx, prob in enumerate(probs.tolist()):
        if 0.0 < prob < 1.0:
            raise NotImplementedError(
                f"eomt does not support stochastic attn_mask_probs[{idx}]={prob!r}; "
                "only <= 0.0 (unmasked) or >= 1.0 (always masked) are deterministic at inference"
            )
    return weights
