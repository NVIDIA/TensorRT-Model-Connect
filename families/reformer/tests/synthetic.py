# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small deterministic Reformer checkpoints for CPU and GPU family tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def default_raw_config(*, axial: bool = True) -> dict:
    config = {
        "model_type": "reformer",
        "architectures": ["ReformerModelWithLMHead"],
        "vocab_size": 258,
        "hidden_size": 32,
        "num_attention_heads": 2,
        "attention_head_size": 16,
        "feed_forward_size": 64,
        "attn_layers": ["local", "lsh", "local"],
        "max_position_embeddings": 16,
        "axial_pos_embds": axial,
        "axial_pos_shape": [4, 4],
        "axial_pos_embds_dim": [8, 24],
        "local_attn_chunk_length": 4,
        "local_num_chunks_before": 1,
        "local_num_chunks_after": 0,
        "lsh_attn_chunk_length": 16,
        "lsh_num_chunks_before": 1,
        "lsh_num_chunks_after": 0,
        "num_buckets": 4,
        "num_hashes": 2,
        "hidden_act": "relu",
        "layer_norm_eps": 1e-12,
        "is_decoder": True,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": False,
    }
    return config


def write_synthetic_checkpoint(
    directory: Path,
    *,
    raw_config: dict | None = None,
    generation_config: dict | None = None,
    seed: int = 7,
    include_buffers: bool = True,
) -> dict:
    """Write a deterministic FP32 ``pytorch_model.bin`` + JSON configs for ``directory``."""
    import torch

    from families.reformer.config import parse_config
    from families.reformer.weights import expected_shapes

    directory.mkdir(parents=True, exist_ok=True)
    raw = default_raw_config() if raw_config is None else dict(raw_config)
    (directory / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    if generation_config is not None:
        (directory / "generation_config.json").write_text(
            json.dumps(generation_config, indent=2), encoding="utf-8"
        )
    parsed = parse_config(raw, generation_config)
    rng = np.random.default_rng(seed)
    state: dict[str, torch.Tensor] = {}
    for name, shape in expected_shapes(parsed).items():
        if name.endswith(".layer_norm.weight"):
            arr = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
        elif name.endswith(".layer_norm.bias"):
            arr = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.2, size=shape).astype(np.float32)
        state[name] = torch.from_numpy(arr)
    if include_buffers:
        state["lm_head.bias"] = torch.zeros(parsed.vocab_size, dtype=torch.float32)
        state["lm_head.decoder.bias"] = torch.zeros(parsed.vocab_size, dtype=torch.float32)
        for index, kind in enumerate(parsed.attn_layers):
            base = f"reformer.encoder.layers.{index}.attention.self_attention"
            state[f"{base}.mask_value_float16"] = torch.tensor(-1e4, dtype=torch.float32)
            state[f"{base}.mask_value_float32"] = torch.tensor(-1e9, dtype=torch.float32)
            if kind == "lsh":
                state[f"{base}.self_mask_value_float16"] = torch.tensor(-1e3, dtype=torch.float32)
                state[f"{base}.self_mask_value_float32"] = torch.tensor(-1e5, dtype=torch.float32)
    torch.save(state, directory / "pytorch_model.bin")
    return raw
