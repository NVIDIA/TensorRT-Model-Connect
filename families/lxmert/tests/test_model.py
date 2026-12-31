# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.lxmert.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root, **changes):
    cfg = {
        "model_type": "lxmert",
        "architectures": ["LxmertModel"],
        "hidden_size": 36,
        "num_attention_heads": 6,
        "l_layers": 9,
        "type_vocab_size": 2,
        "intermediate_size": 62,
        "vocab_size": 1024,
        "max_position_embeddings": 512,
    }
    cfg.update(changes)
    (root / "config.json").write_text(json.dumps(cfg))


def test_sequence_profile_is_bounded_by_learned_positions(tmp_path):
    _config(tmp_path)
    assert resolve(tmp_path)["max_sequence_length"] == 64
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512
    for length in (0, 513, True):
        with pytest.raises(ValueError):
            resolve(tmp_path, length)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_decoder": True},
        {"add_cross_attention": True},
        {"hidden_act": "gelu_new"},
        {"position_embedding_type": "relative_key"},
        {"num_attention_heads": 5},
        {"layer_norm_eps": 0},
    ],
)
def test_unsupported_encoder_semantics_are_rejected(tmp_path, changes):
    _config(tmp_path, **changes)
    with pytest.raises((NotImplementedError, ValueError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"precision": "fp16", "quantization": "int8"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
        {"quantization": "fp8"},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "lxmert", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
