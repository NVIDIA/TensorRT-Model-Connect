# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.bigbird_pegasus.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="bigbird_pegasus",
        architectures=["BigBirdPegasusForConditionalGeneration"],
        activation_function="gelu_new",
        attention_type="block_sparse",
        use_bias=False,
        d_model=1024,
        encoder_attention_heads=16,
        encoder_layers=16,
        encoder_ffn_dim=4096,
        vocab_size=96103,
        max_position_embeddings=4096,
        block_size=64,
        num_random_blocks=3,
        scale_embedding=True,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_short_input_profile_is_bounded_by_reference_fallback(tmp_path):
    _config(tmp_path)
    assert resolve(tmp_path)["max_sequence_length"] == 64
    assert resolve(tmp_path, 704)["max_sequence_length"] == 704


@pytest.mark.parametrize("maximum", [0, 705, True, 4.5])
def test_sparse_input_and_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"activation_function": "gelu"},
        {"use_bias": True},
        {"attention_type": "original_full"},
        {"encoder_attention_heads": 7},
        {"block_size": 0},
    ],
)
def test_incompatible_checkpoint_topology_is_rejected(tmp_path, changes):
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
        tmp_path, tmp_path / "model.bundle", "bigbird_pegasus", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
