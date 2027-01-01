# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.markuplm.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="markuplm",
        architectures=["MarkupLMForPretraining"],
        hidden_act="gelu",
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        vocab_size=50267,
        max_position_embeddings=514,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        max_depth=50,
        xpath_unit_hidden_size=32,
        max_xpath_tag_unit_embeddings=256,
        max_xpath_subs_unit_embeddings=1024,
        pad_token_id=1,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_default_xpath_padding_and_shifted_position_capacity(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["tag_pad_id"] == 216
    assert cfg["subs_pad_id"] == 1001
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512


@pytest.mark.parametrize("maximum", [0, 513, True, 4.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu_new"},
        {"position_embedding_type": "relative_key"},
        {"pad_token_id": 0},
        {"tag_pad_id": 256},
        {"subs_pad_id": -1},
        {"max_depth": 0},
        {"num_attention_heads": 7},
        {"layer_norm_eps": 0},
    ],
)
def test_incompatible_xpath_or_encoder_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"precision": "fp16", "quantization": "int8"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "markuplm", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
