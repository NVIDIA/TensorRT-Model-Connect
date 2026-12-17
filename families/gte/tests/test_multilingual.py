# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multilingual checkpoint mapping, equivalent rotary spellings, and output semantics."""

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.gte import config, model, rope
from .test_model import _BASE, _HIDDEN, _weights


def test_the_prefixed_token_classification_checkpoint_exposes_its_encoder(tmp_path):
    weights = _weights()
    saved = {"new." + key: value for key, value in weights.items()}
    saved["classifier.weight"] = np.ones((1, _HIDDEN), np.float32)
    save_file(saved, str(tmp_path / "model.safetensors"))
    actual = model._open_checkpoint(tmp_path)
    assert actual.keys() == weights.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], weights[key])


def test_linear_representation_preserves_the_publishers_static_ntk_frequencies():
    old_cos, old_sin = rope.tables(128, 64, 20000.0, 8.0)
    new_cos, new_sin = rope.tables(128, 64, 160000.0, linear_factor=8.0 ** (2 / 64))
    np.testing.assert_allclose(new_cos, old_cos, rtol=0, atol=2e-6)
    np.testing.assert_allclose(new_sin, old_sin, rtol=0, atol=2e-6)


def test_multilingual_token_type_row_and_linear_parameters_are_read(tmp_path):
    values = {**_BASE, "model_type": "gte", "type_vocab_size": 1, "rope_scaling": None,
        "rope_parameters": {"rope_type": "linear", "factor": 1.1, "rope_theta": 160000.0}}
    (tmp_path / "config.json").write_text(json.dumps(values))
    weights = _weights(**{"embeddings.token_type_embeddings.weight": np.ones((1, _HIDDEN), np.float32)})
    cfg = config.resolve(tmp_path, weights)
    assert cfg["type_vocab_size"] == 1
    assert cfg["rope_theta"] == 160000.0
    assert cfg["rope_linear_factor"] == 1.1
    assert cfg["rope_scaling_factor"] == 1.0
    weights.pop("embeddings.token_type_embeddings.weight")
    with pytest.raises(ValueError, match="token-type table"):
        config.resolve(tmp_path, weights)


def test_normalization_comes_from_the_published_module_list(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"gte"}')
    with pytest.raises(FileNotFoundError, match="modules.json"):
        model._normalize_embedding(tmp_path)
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling/config.json").write_text('{"pooling_mode_cls_token":true}')
    modules = [{"type": "sentence_transformers.models." + name}
               for name in ("Transformer", "Pooling")]
    (tmp_path / "modules.json").write_text(json.dumps(modules))
    assert not model._normalize_embedding(tmp_path)
    modules.append({"type": "sentence_transformers.models.Normalize"})
    (tmp_path / "modules.json").write_text(json.dumps(modules))
    assert model._normalize_embedding(tmp_path)
