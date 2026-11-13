# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.perceiver.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="perceiver",
        architectures=["PerceiverForMaskedLM"],
        hidden_act="gelu",
        use_query_residual=True,
        vocab_size=262,
        d_model=768,
        d_latents=1280,
        num_latents=256,
        num_blocks=1,
        num_self_attends_per_block=26,
        num_cross_attention_heads=8,
        num_self_attention_heads=8,
        qk_channels=256,
        v_channels=1280,
        cross_attention_widening_factor=1,
        self_attention_widening_factor=1,
        max_position_embeddings=2048,
        layer_norm_eps=1e-12,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    special = {
        key + "_token": {"content": "[" + key.upper() + "]"}
        for key in ("pad", "bos", "eos", "mask", "cls", "sep")
    }
    (root / "special_tokens_map.json").write_text(json.dumps(special))
    (root / "tokenizer_config.json").write_text(
        json.dumps(dict(special, tokenizer_class="PerceiverTokenizer"))
    )
    return cfg


def test_byte_vocabulary_and_independent_query_profile(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["mask_index"] == 3
    assert cfg["vocabulary_id"] == "deepmind/language-perceiver"
    assert cfg["max_sequence_length"] == 64
    assert cfg["hidden_size"] == 768
    assert resolve(tmp_path, 2048)["max_sequence_length"] == 2048


def test_changed_special_token_order_is_rejected(tmp_path):
    _config(tmp_path)
    path = tmp_path / "special_tokens_map.json"
    special = json.loads(path.read_text())
    special["mask_token"] = "[PAD]"
    path.write_text(json.dumps(special))
    with pytest.raises(ValueError, match="special-token"):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 2049, True, 1.5])
def test_out_of_range_or_noninteger_profile_is_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"architectures": ["PerceiverModel"]},
        {"hidden_act": "gelu_new"},
        {"use_query_residual": False},
        {"vocab_size": 261},
        {"qk_channels": 255},
        {"v_channels": 768},
        {"num_latents": 0},
    ],
)
def test_incompatible_language_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "perceiver", "masked_text_to_token_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
