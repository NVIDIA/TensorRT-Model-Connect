# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.mvp.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "mvp",
        "activation_function": "gelu",
        "d_model": 1024,
        "encoder_attention_heads": 16,
        "encoder_layers": 12,
        "encoder_ffn_dim": 4096,
        "max_position_embeddings": 1024,
        "scale_embedding": False,
        "vocab_size": 50267,
        "use_prompt": False,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_unprompted_encoder_and_position_capacity_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] == 1024
    assert cfg["num_hidden_layers"] == 12
    assert cfg["num_attention_heads"] == 16
    assert cfg["scale_embedding"] is False
    assert cfg["layer_norm_eps"] == 1e-5
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 1024)["max_sequence_length"] == 1024


@pytest.mark.parametrize("maximum", [0, 1025, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"activation_function": "gelu_new"},
        {"use_prompt": True},
        {"normalize_before": True},
        {"encoder_attention_heads": 3},
        {"encoder_layers": 0},
    ],
)
def test_incompatible_prompt_and_encoder_semantics_are_rejected(tmp_path, changes):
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
        tmp_path, tmp_path / "model.bundle", "mvp", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
