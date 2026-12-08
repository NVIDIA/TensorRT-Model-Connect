# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PLBART PyTorch checkpoint weight validation."""

import numpy as np
import pytest
import torch

from families.plbart.config import Config
from families.plbart.weights import (
    DECODER_EMBEDDING,
    ENCODER_EMBEDDING,
    FINAL_LOGITS_BIAS,
    LM_HEAD,
    SHARED_EMBEDDING,
    load_weights,
    weight_shapes,
)

from .test_config import MODEL


def _make_state(config: Config, *, include_bias: bool = True, tied: bool = True):
    state = {
        key: torch.zeros(shape, dtype=torch.float32) for key, shape in weight_shapes(config).items()
    }
    emb = torch.arange(config.vocab_size * config.d_model, dtype=torch.float32).reshape(
        config.vocab_size, config.d_model
    )
    if tied:
        state[SHARED_EMBEDDING] = emb.clone()
        state[ENCODER_EMBEDDING] = emb.clone()
        state[DECODER_EMBEDDING] = emb.clone()
        state[LM_HEAD] = emb.clone()
    else:
        state[ENCODER_EMBEDDING] = emb.clone()
        state[DECODER_EMBEDDING] = emb.clone() + 1.0
        state[LM_HEAD] = emb.clone() + 2.0
    if include_bias:
        state[FINAL_LOGITS_BIAS] = torch.full((1, config.vocab_size), 0.25, dtype=torch.float32)
    return state


def test_loads_tied_and_optional_final_logits_bias(tmp_path):
    cfg = Config.parse(MODEL, None, None)
    state = _make_state(cfg, include_bias=False, tied=True)
    torch.save(state, tmp_path / "pytorch_model.bin")
    loaded = load_weights(tmp_path, cfg)
    assert np.array_equal(loaded[ENCODER_EMBEDDING], loaded[DECODER_EMBEDDING])
    assert np.array_equal(loaded[ENCODER_EMBEDDING], loaded[LM_HEAD])
    assert loaded[FINAL_LOGITS_BIAS].shape == (1, cfg.vocab_size)
    assert float(np.abs(loaded[FINAL_LOGITS_BIAS]).max()) == 0.0


def test_loads_untied_and_nonzero_final_logits_bias(tmp_path):
    cfg = Config.parse({**MODEL, "tie_word_embeddings": False}, None, None)
    state = _make_state(cfg, include_bias=True, tied=False)
    torch.save(state, tmp_path / "pytorch_model.bin")
    loaded = load_weights(tmp_path, cfg)
    assert np.allclose(loaded[DECODER_EMBEDDING] - loaded[ENCODER_EMBEDDING], 1.0)
    assert np.allclose(loaded[LM_HEAD] - loaded[ENCODER_EMBEDDING], 2.0)
    assert np.allclose(loaded[FINAL_LOGITS_BIAS], 0.25)


@pytest.mark.parametrize("defect", ["dtype", "shape", "nonfinite", "tie", "extra", "missing"])
def test_rejects_defective_checkpoint(tmp_path, defect):
    cfg = Config.parse(MODEL, None, None)
    state = _make_state(cfg, include_bias=True, tied=True)
    if defect == "dtype":
        state["model.decoder.layers.0.fc1.weight"] = state[
            "model.decoder.layers.0.fc1.weight"
        ].to(torch.float16)
    elif defect == "shape":
        state["model.decoder.layers.0.fc1.weight"] = state["model.decoder.layers.0.fc1.weight"].T
    elif defect == "nonfinite":
        state["model.encoder.layers.0.fc1.bias"][0] = float("nan")
    elif defect == "tie":
        state[LM_HEAD] = state[LM_HEAD] + 1.0
    elif defect == "extra":
        state["unexpected.weight"] = torch.zeros(1)
    elif defect == "missing":
        del state["model.encoder.layernorm_embedding.weight"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError):
        load_weights(tmp_path, cfg)
