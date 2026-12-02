# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.big_bird.config import read_config


@pytest.fixture
def config():
    return {
        "model_type": "big_bird",
        "architectures": ["BigBirdForPreTraining"],
        "attention_type": "block_sparse",
        "block_size": 64,
        "hidden_act": "gelu_new",
        "num_random_blocks": 3,
        "position_embedding_type": "absolute",
        "rescale_embeddings": False,
        "use_bias": True,
        "hidden_size": 768,
        "intermediate_size": 3072,
        "max_position_embeddings": 4096,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "type_vocab_size": 2,
        "vocab_size": 50358,
        "layer_norm_eps": 1e-12,
    }


def test_duplicate_checkpoint_config_key(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert read_config(tmp_path) == config
    path.write_text('{"attention_type": "original_full", ' + json.dumps(config)[1:],
                    encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate BigBird config field: attention_type"):
        read_config(tmp_path)


def test_untied_checkpoint_config_is_rejected(tmp_path, config):
    config["tie_word_embeddings"] = False
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="requires tie_word_embeddings"):
        read_config(tmp_path)


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_duplicated_decoder_tensors_must_match(parameter):
    torch = pytest.importorskip("torch")
    from families.big_bird.model import validate_tied_decoder

    state = {
        "bert.embeddings.word_embeddings.weight": torch.ones(2, 3),
        "cls.predictions.bias": torch.zeros(2),
    }
    validate_tied_decoder(state)
    state["cls.predictions.decoder." + parameter] = (
        torch.zeros(2, 3) if parameter == "weight" else torch.ones(2)
    )
    with pytest.raises(ValueError, match=f"decoder.{parameter} must match"):
        validate_tied_decoder(state)
