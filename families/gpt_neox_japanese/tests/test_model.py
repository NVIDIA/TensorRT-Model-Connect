# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.gpt_neox_japanese.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="gpt_neox_japanese",
        architectures=["GPTNeoXJapaneseForCausalLM"],
        hidden_size=2560,
        num_hidden_layers=32,
        num_attention_heads=32,
        vocab_size=32000,
        max_position_embeddings=2048,
        intermediate_multiple_size=4,
        hidden_act="gelu",
        rotary_pct=1.0,
        rotary_emb_base=10000,
        layer_norm_eps=1e-5,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_full_rotary_heads_and_bounded_sequence_profile(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] // cfg["num_attention_heads"] == 80
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 2048)["max_sequence_length"] == 2048


@pytest.mark.parametrize("maximum", [0, 2049, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu_new"},
        {"rotary_pct": 0.5},
        {"num_attention_heads": 7},
        {"layer_norm_eps": 0},
        {"rotary_emb_base": 0},
        {"intermediate_multiple_size": 0},
    ],
)
def test_incompatible_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "gpt_neox_japanese", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
