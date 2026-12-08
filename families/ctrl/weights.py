# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the released FP32 PyTorch state dict and expose its CPU weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import CtrlConfig


def expected_shapes(config: CtrlConfig) -> dict[str, tuple[int, ...]]:
    width, inner = config.n_embd, config.dff
    matrix = (config.vocab_size, width)
    shapes = {
        "transformer.w.weight": matrix,
        "transformer.layernorm.weight": (width,),
        "transformer.layernorm.bias": (width,),
        "lm_head.weight": matrix,
        "lm_head.bias": (config.vocab_size,),
    }
    for index in range(config.n_layer):
        prefix = f"transformer.h.{index}."
        for projection in ("Wq", "Wk", "Wv", "dense"):
            name = prefix + "multi_head_attention." + projection
            shapes[name + ".weight"] = (width, width)
            shapes[name + ".bias"] = (width,)
        for projection, output, inputs in (("0", inner, width), ("2", width, inner)):
            name = prefix + "ffn." + projection
            shapes[name + ".weight"] = (output, inputs)
            shapes[name + ".bias"] = (output,)
        for norm in ("layernorm1", "layernorm2"):
            shapes[prefix + norm + ".weight"] = (width,)
            shapes[prefix + norm + ".bias"] = (width,)
    return shapes


def load_weights(model_dir: Path, config: CtrlConfig) -> dict[str, np.ndarray]:
    import torch

    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or len(state) != 5 + 16 * config.n_layer:
        raise ValueError("CTRL checkpoint tensor count does not match its configuration")
    expected = expected_shapes(config)
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        raise ValueError(
            f"CTRL checkpoint tensor names differ from the graph; missing {missing[:5]}"
        )

    for name, shape in expected.items():
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.dtype != torch.float32
            or tensor.shape != shape
        ):
            raise ValueError(f"CTRL {name} must be strided FP32 with shape {shape}")
    head = state.pop("lm_head.weight")
    embedding = state["transformer.w.weight"]
    same_view = head.data_ptr() == embedding.data_ptr() and head.stride() == embedding.stride()
    if not same_view and not torch.equal(head, embedding):
        raise ValueError("CTRL output weights differ from the tied input embedding")

    weights = {}
    for name, tensor in state.items():
        array = tensor.detach().numpy()
        # Bound the temporary Boolean buffer even for large embedding tables.
        if any(not np.isfinite(chunk).all() for chunk in np.array_split(array, 32)):
            raise ValueError(f"CTRL checkpoint tensor {name} contains a non-finite value")
        weights[name] = array
    return weights
