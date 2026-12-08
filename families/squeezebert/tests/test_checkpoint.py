# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.squeezebert.checkpoint import load_weights, tensor_shapes
from families.squeezebert.config import Config


@pytest.fixture
def state(tmp_path):
    torch = pytest.importorskip("torch")
    config = Config.from_dict(
        {
            "model_type": "squeezebert",
            "hidden_size": 4,
            "embedding_size": 4,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "intermediate_size": 8,
            "max_position_embeddings": 3,
            "vocab_size": 8,
        }
    )
    weights = {
        f"transformer.{name}": torch.zeros(shape, dtype=torch.float16)
        for name, shape in tensor_shapes(config).items()
    }

    def write():
        torch.save(weights, tmp_path / "pytorch_model.bin")
        return load_weights(tmp_path, config)

    return weights, write


def test_legacy_checkpoint_widens_to_float32(state):
    _, load = state
    weights = load()
    assert weights["encoder.layers.0.attention.query.weight"].shape == (4, 1, 1)
    assert weights["pooler.dense.weight"].dtype.name == "float32"


@pytest.mark.parametrize("problem", ["missing", "wrong_shape", "nonfinite"])
def test_checkpoint_rejects_invalid_pooler(state, problem):
    weights, load = state
    name = "transformer.pooler.dense.weight"
    if problem == "missing":
        del weights[name]
    elif problem == "wrong_shape":
        weights[name] = weights[name].reshape(2, 8)
    else:
        weights[name][0, 0] = float("inf")
    with pytest.raises(ValueError, match=r"pooler\.dense\.weight"):
        load()


def test_legacy_loader_requires_safe_torch_version(tmp_path, monkeypatch):
    import torch
    from transformers.utils import import_utils

    from families.squeezebert.checkpoint import _open_torch_checkpoint

    def unexpected_load(*args, **kwargs):
        pytest.fail("legacy load started before checking the PyTorch version")

    monkeypatch.setattr(import_utils, "is_torch_greater_or_equal", lambda version: False)
    monkeypatch.setattr(torch, "load", unexpected_load)
    with pytest.raises(ValueError, match="at least v2.6"):
        _open_torch_checkpoint(tmp_path)
