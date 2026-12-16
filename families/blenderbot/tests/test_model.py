# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.blenderbot.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "blenderbot",
        "architectures": ["BlenderbotForConditionalGeneration"],
        "activation_function": "gelu",
        "d_model": 1280,
        "encoder_attention_heads": 32,
        "encoder_layers": 2,
        "encoder_ffn_dim": 5120,
        "max_position_embeddings": 128,
        "scale_embedding": True,
        "vocab_size": 8008,
        "normalize_before": True,
        "normalize_embedding": False,
        "static_position_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_encoder_scale_and_native_position_profile_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] == 1280
    assert cfg["num_hidden_layers"] == 2
    assert cfg["num_attention_heads"] == 32
    assert cfg["scale_embedding"] is True
    assert cfg["layer_norm_eps"] == 1e-5
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 128)["max_sequence_length"] == 128


@pytest.mark.parametrize("maximum", [0, 129, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"activation_function": "gelu_new"},
        {"normalize_before": False},
        {"normalize_embedding": True},
        {"static_position_embeddings": True},
        {"extra_pos_embeddings": 2},
        {"encoder_attention_heads": 3},
        {"encoder_layers": 0},
    ],
)
def test_incompatible_encoder_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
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
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "blenderbot", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
