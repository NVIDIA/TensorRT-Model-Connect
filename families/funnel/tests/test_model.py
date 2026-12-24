# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.funnel.model import (
    build,
    build_engine,
    pooling_indices,
    relative_positions,
    resolve,
    upsampling_indices,
)
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "funnel",
        "architectures": ["FunnelModel"],
        "attention_type": "relative_shift",
        "pooling_type": "mean",
        "hidden_act": "gelu_new",
        "block_sizes": [4, 4, 4],
        "block_repeats": [1, 1, 1],
        "d_model": 768,
        "n_head": 12,
        "d_head": 64,
        "d_inner": 3072,
        "num_decoder_layers": 2,
        "vocab_size": 30522,
        "max_position_embeddings": 512,
        "layer_norm_eps": 1e-9,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_padded_capacity_preserves_checkpoint_epsilon_and_vocabulary(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 64
    assert cfg["hidden_size"] == 768
    assert cfg["pad_token_id"] == 0
    assert cfg["layer_norm_eps"] == 1e-9
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512


def test_cls_duplication_truncation_and_zero_tail_upsampling():
    np.testing.assert_array_equal(pooling_indices(8), [0, 0, 1, 2, 3, 4, 5, 6])
    source = np.arange(8)[pooling_indices(8)].reshape(4, 2).mean(axis=1)
    np.testing.assert_array_equal(source, [0, 1.5, 3.5, 5.5])
    np.testing.assert_array_equal(upsampling_indices(8), [0, 1, 1, 1, 1, -1, -1, -1])
    with pytest.raises(ValueError):
        pooling_indices(7)


def test_relative_tables_match_independent_shift_reference():
    import torch
    from transformers import FunnelConfig
    from transformers.models.funnel.modeling_funnel import FunnelAttentionStructure

    cfg = FunnelConfig(
        block_sizes=[4, 4, 4], block_repeats=[1, 1, 1], attention_type="relative_shift"
    )
    reference = FunnelAttentionStructure(cfg).eval()
    for length in (16, 64):
        expected = reference.get_position_embeds(length, torch.float32, torch.device("cpu"))
        actual = relative_positions(length, cfg.d_model)
        for observed, target in zip(actual, expected):
            for values, tensor in zip(observed, target):
                if tensor is None:
                    assert values is None
                else:
                    np.testing.assert_allclose(values, tensor.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("maximum", [0, 7, 65, 513, True, 4.5])
def test_invalid_padded_capacities_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"attention_type": "factorized"},
        {"pool_q_only": False},
        {"truncate_seq": False},
        {"block_repeats": [1, 2, 1]},
        {"hidden_act": "gelu"},
        {"layer_norm_eps": 0},
    ],
)
def test_changed_pooling_and_attention_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "text_to_head_scores"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"quantization": "nvfp4", "precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "funnel", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_engine_precision_must_be_fp16_or_fp32():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine({}, {}, precision="bf16")
