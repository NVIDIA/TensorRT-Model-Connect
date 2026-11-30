# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.longt5.config import LongT5Config, sequence_limits


def write_config(path, **updates):
    config = dict(
        model_type="longt5", architectures=["LongT5ForConditionalGeneration"],
        is_encoder_decoder=True, encoder_attention_type="transient-global",
        feed_forward_proj="gated-gelu", dense_act_fn="gelu_new", is_gated_act=True,
        tie_word_embeddings=False, d_model=768, d_kv=64, d_ff=2048, num_heads=12,
        num_layers=12, num_decoder_layers=12, vocab_size=32128,
        local_radius=127, global_block_size=16, relative_attention_num_buckets=32,
        relative_attention_max_distance=128, layer_norm_epsilon=1e-6,
        decoder_start_token_id=0, eos_token_id=1, pad_token_id=0,
    )
    config.update(updates)
    path.write_text(json.dumps(config), encoding="utf-8")


def test_longt5_config_accepts_checkpoint_geometry(tmp_path):
    write_config(tmp_path / "config.json")
    config = LongT5Config.from_directory(tmp_path)
    assert config.attention_width == 768
    assert config.local_block_size == 128
    assert sequence_limits(129) == (129, 256, 129)
    assert sequence_limits(4096) == (4096, 4096, 1024)
    assert sequence_limits(None) == (4096, 4096, 1024)


@pytest.mark.parametrize(
    "updates",
    [
        {"global_block_size": 8},
        {"d_model": True},
        {"d_model": 768.0},
        {"layer_norm_epsilon": float("inf")},
        {"relative_attention_num_buckets": 31},
        {"encoder_attention_type": "local"},
        {"decoder_start_token_id": -1},
        {"is_gated_act": False},
        {"tie_word_embeddings": True},
    ],
)
def test_rejects_values_outside_implemented_checkpoint_contract(tmp_path, updates):
    write_config(tmp_path / "config.json", **updates)
    with pytest.raises(ValueError):
        LongT5Config.from_directory(tmp_path)


@pytest.mark.parametrize("value", [0, True, 1.0, "128", 4097])
def test_rejects_invalid_source_limits(value):
    with pytest.raises(ValueError):
        sequence_limits(value)


def test_rejects_duplicate_json_fields(tmp_path):
    path = tmp_path / "config.json"
    write_config(path)
    path.write_text(path.read_text()[:-1] + ', "d_model": 768}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        LongT5Config.from_directory(tmp_path)
