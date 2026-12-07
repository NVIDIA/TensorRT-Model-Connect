# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from families.instructblip.model import load_weights, relative_buckets, required_shapes, resolve_config


def _config():
    return resolve_config({"model_type": "instructblip", "num_query_tokens": 4,
        "vision_config": {"hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 4, "image_size": 16, "patch_size": 4},
        "qformer_config": {"hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 53},
        "text_config": {"model_type": "t5", "d_model": 32, "d_ff": 48, "d_kv": 8, "num_heads": 4,
            "num_layers": 2, "vocab_size": 71, "feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu", "tie_word_embeddings": False}})


def test_checkpoint_scaling_and_activation_are_retained():
    config = _config()
    assert config["text_config"]["dense_act_fn"] == "gelu"
    assert config["text_config"]["scale_decoder_outputs"] is False
    assert config["qformer_config"]["encoder_hidden_size"] == 24
    with pytest.raises(ValueError):
        resolve_config({"model_type": "instructblip", "text_config": {"model_type": "opt"}})


def test_relative_buckets_preserve_direction_and_causality():
    bidirectional = relative_buckets(128, 128, True, 32, 128)
    np.testing.assert_array_equal(np.diag(bidirectional), np.zeros(128))
    assert bidirectional[10, 11] == 17 and bidirectional[11, 10] == 1
    causal = relative_buckets(128, 128, False, 32, 128)
    assert causal[0, 127] == 0 and causal[127, 0] == 31
    assert causal[10, 9] == 1 and causal[10, 10] == 0


def test_index_rejects_missing_tensors_and_unsafe_shards(tmp_path):
    config = _config()
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="omits"):
        load_weights(tmp_path, config)
    index.write_text(json.dumps({"weight_map": {name: "../weights.safetensors" for name in required_shapes(config)}}))
    with pytest.raises(ValueError, match="unsafe shard"):
        load_weights(tmp_path, config)
