# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.roberta import model
from families.roberta.config import ModelConfig


def test_xlm_roberta_bin_matches_safetensors(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from packaging.version import Version
    from safetensors.torch import save_file

    if Version(torch.__version__) < Version("2.10"):
        pytest.skip("PyTorch 2.10 or newer is required for .bin checkpoints")
    config = transformers.XLMRobertaConfig(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=18,
        type_vocab_size=1,
        pad_token_id=1,
    )
    config.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        state = transformers.XLMRobertaModel(config).state_dict()
    save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "pytorch_model.bin").write_bytes(b"invalid")
    parsed = ModelConfig.from_dir(tmp_path)
    expected = model._RobertaModel().load_weights(str(tmp_path), parsed)
    torch.save(state, tmp_path / "pytorch_model.bin")
    (tmp_path / "model.safetensors").unlink()
    actual = model._RobertaModel().load_weights(str(tmp_path), parsed)

    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
