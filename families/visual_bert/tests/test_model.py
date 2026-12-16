# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.visual_bert.model import Config


def _config():
    return {
        "model_type": "visual_bert",
        "architectures": ["VisualBertForPreTraining"],
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "max_position_embeddings": 512,
        "vocab_size": 30522,
        "type_vocab_size": 2,
        "visual_embedding_dim": 2048,
        "layer_norm_eps": 1e-12,
    }


@pytest.mark.parametrize(
    "override, message",
    [
        ({"bypass_transformer": True}, "bypass"),
        ({"hidden_size": 767}, "divisible"),
        ({"type_vocab_size": 1}, "type_vocab_size"),
        ({"visual_embedding_dim": True}, "visual_embedding_dim"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": 1e-50}, "layer_norm_eps"),
        ({"hidden_size": None}, "hidden_size"),
        ({"tie_word_embeddings": 1}, "tie_word_embeddings"),
    ],
)
def test_builder_rejects_unsupported_topology(tmp_path, override, message):
    (tmp_path / "config.json").write_text(json.dumps(_config() | override), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Config.load(tmp_path)


def test_preserves_checkpoint_shape_and_epsilon(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    config = Config.load(tmp_path)
    assert (config.visual_width, config.type_vocab, config.positions) == (2048, 2, 512)
    assert config.epsilon == 1e-12


def test_omissions_use_visualbert_defaults(tmp_path):
    minimal = {"model_type": "visual_bert", "architectures": ["VisualBertForPreTraining"]}
    (tmp_path / "config.json").write_text(json.dumps(minimal), encoding="utf-8")
    config = Config.load(tmp_path)
    assert (config.hidden, config.heads, config.layers) == (768, 12, 12)
    assert (config.intermediate, config.positions, config.vocab) == (3072, 512, 30522)
    assert (config.visual_width, config.type_vocab, config.epsilon) == (512, 2, 1e-12)
    assert config.tie_word_embeddings is True


def test_tied_parameters_reconstruct_only_missing_checkpoint_keys():
    from families.visual_bert.model import _complete_tied_weights

    word_key = "visual_bert.embeddings.word_embeddings.weight"
    decoder_key = "cls.predictions.decoder.weight"
    bias_key = "cls.predictions.bias"
    decoder_bias_key = "cls.predictions.decoder.bias"
    weights = {word_key: object(), bias_key: object()}
    actual = _complete_tied_weights(weights, True)
    assert actual[decoder_key] is weights[word_key]
    assert actual[decoder_bias_key] is weights[bias_key]
    assert decoder_key not in _complete_tied_weights(weights, False)

    decoder = object()
    separate = weights | {decoder_key: decoder}
    assert _complete_tied_weights(separate, True)[decoder_key] is decoder
    assert _complete_tied_weights({decoder_key: decoder}, True)[word_key] is decoder


@pytest.mark.parametrize("length", [True, 3.5])
def test_build_rejects_nonintegral_profile_length(tmp_path, length):
    from tensorrt_model_connect import BuildRequest

    from families.visual_bert.model import build
    from families.visual_bert.support import TASK

    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="visual_bert",
        task=TASK,
        precision="fp32",
        max_sequence_length=length,
    )
    with pytest.raises(ValueError, match="max_sequence_length"):
        build(request, None)
