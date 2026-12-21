# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.kandinsky_s2v.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    (root / "text_encoder_2").mkdir(exist_ok=True)
    cfg = dict(
        model_type="clip_text_model",
        architectures=["CLIPTextModel"],
        hidden_act="quick_gelu",
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        num_hidden_layers=12,
        max_position_embeddings=77,
        vocab_size=49408,
        layer_norm_eps=1e-5,
    )
    pipeline = dict(
        _class_name="KandinskyS2VDistilledModularPipeline",
        text_encoder_2=["transformers", "CLIPTextModel"],
        transformer=["diffusers", "KandinskyS2VTransformer3DModel"],
    )
    (root / "modular_model_index.json").write_text(json.dumps(pipeline))
    (root / "text_encoder_2/config.json").write_text(json.dumps(cfg))
    return cfg


def test_complete_prompt_encoder_metadata(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["num_hidden_layers"] == 12 and cfg["max_sequence_length"] == 77


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"num_attention_heads": 17},
        {"layer_norm_eps": 0},
        {"num_hidden_layers": 0},
        {"add_cross_attention": True},
    ],
)
def test_incompatible_component_metadata_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "text_encoder_2/config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 78, True, 1.5])
def test_profile_respects_clip_position_capacity(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"task": "text_to_video"},
        {"quantization": "fp8"},
        {"image_height": 512},
    ],
)
def test_unsupported_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "kandinsky_s2v", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
