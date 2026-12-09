# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import numpy as np
import pytest

from families.flaubert.checkpoint import load_config, load_weights, weight_shapes


_CONFIG = {
    "model_type": "flaubert",
    "architectures": ["FlaubertWithLMHeadModel"],
    "vocab_size": 16,
    "emb_dim": 8,
    "n_layers": 1,
    "n_heads": 2,
    "max_position_embeddings": 16,
    "n_langs": 1,
    "encoder_only": True,
    "is_encoder": True,
    "causal": False,
    "gelu_activation": True,
    "pre_norm": False,
    "sinusoidal_embeddings": False,
    "share_inout_emb": True,
    "asm": False,
    "layer_norm_eps": 1e-12,
    "pad_index": 2,
    "mask_index": 5,
}


def _write_config(path, **overrides):
    (path / "config.json").write_text(json.dumps({**_CONFIG, **overrides}), encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_heads": 3},
        {"pre_norm": True},
        {"emb_dim": 8.0},
        {"n_langs": 2},
        {"layer_norm_eps": 1e-60},
        {"layer_norm_eps": 1e-40},
        {"pad_token_id": 4},
        {"tie_word_embeddings": False},
        {"mask_index": 2},
        {"causal": True},
    ],
)
def test_rejects_unsupported_or_lossy_config(tmp_path, overrides):
    _write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_load_checks_exact_tensor_shape(tmp_path):
    torch = pytest.importorskip("torch")
    _write_config(tmp_path)
    config = load_config(tmp_path)
    state = {name: torch.zeros(shape) for name, shape in weight_shapes(config).items()}
    torch.save(state, tmp_path / "pytorch_model.bin")
    assert load_weights(tmp_path, config)["transformer.embeddings.weight"].dtype == np.float32
    state["transformer.attentions.0.q_lin.weight"] = torch.zeros(64)
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="q_lin.weight"):
        load_weights(tmp_path, config)
