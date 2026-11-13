# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original Data2VecText packaging and its bidirectional encoder ownership."""

import json

import numpy as np
import pytest

from families.roberta import model, support
from families.roberta.config import ModelConfig
from tensorrt_model_connect.model_support import ModelMetadata


def test_data2vec_base_resolves_to_one_encoder_owner():
    metadata = ModelMetadata(config={"model_type": "data2vec-text",
                                     "architectures": ["Data2VecTextModel"]}, model_index={})
    capabilities = support.describe(metadata)
    assert capabilities.tasks == ("encoding",)
    assert capabilities.default_task == "encoding"


@pytest.mark.parametrize("root", ["roberta.", "model.roberta.", "data2vec_text.", ""])
def test_weight_roots_map_the_same_encoder(root):
    from families.roberta.checkpoint_mapper import _ReaderCollection

    reader = type("Reader", (), {"keys": lambda self: [root + "embeddings.word_embeddings.weight"]})()
    assert model._detect_prefix(_ReaderCollection([reader])) == root


def test_multiple_encoder_roots_are_rejected():
    from families.roberta.checkpoint_mapper import _ReaderCollection

    keys = [root + "embeddings.word_embeddings.weight" for root in ("", "roberta.")]
    reader = type("Reader", (), {"keys": lambda self: keys})()
    with pytest.raises(ValueError, match="exactly one"):
        model._detect_prefix(_ReaderCollection([reader]))


def test_original_torch_checkpoint_matches_safetensors_mapping(tmp_path):
    import torch
    from safetensors.numpy import load_file
    from .test_quantization import _write_tiny_roberta

    _write_tiny_roberta(tmp_path)
    expected = model._RobertaModel().load_weights(str(tmp_path), ModelConfig.from_dir(tmp_path))
    original = load_file(str(tmp_path / "model.safetensors"))
    torch.save({key.removeprefix("roberta."): torch.from_numpy(value)
                for key, value in original.items()}, tmp_path / "pytorch_model.bin")
    (tmp_path / "model.safetensors").unlink()
    config = json.loads((tmp_path / "config.json").read_text())
    config.update(model_type="data2vec-text", architectures=["Data2VecTextModel"])
    (tmp_path / "config.json").write_text(json.dumps(config))
    actual = model._RobertaModel().load_weights(str(tmp_path), ModelConfig.from_dir(tmp_path))
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        np.testing.assert_array_equal(value, expected[name])


def test_non_tensor_state_is_rejected(tmp_path):
    import torch

    path = tmp_path / "pytorch_model.bin"
    torch.save({"metadata": "not a weight"}, path)
    with pytest.raises(ValueError, match="tensor state dictionary"):
        model._TorchReader(path)
