# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.wav2vec2_conformer.model import build, feature_length, geometry, sample_bounds


def _config():
    return {"model_type": "wav2vec2-conformer", "hidden_size": 1024, "intermediate_size": 4096,
            "num_hidden_layers": 24, "num_attention_heads": 16, "vocab_size": 32, "max_source_positions": 5000,
            "conv_depthwise_kernel_size": 31, "conv_dim": [512] * 7, "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
            "conv_stride": [5, 2, 2, 2, 2, 2, 2], "feat_extract_norm": "layer", "position_embeddings_type": "rotary",
            "feat_extract_activation": "gelu", "hidden_act": "swish", "pad_token_id": 0}


def test_convolution_capacity_has_no_padding():
    config = _config()
    assert geometry(config) == 1024
    assert sample_bounds(config, 1024) == (400, 327760)
    assert feature_length(config, 399) == 0
    assert feature_length(config, 400) == 1
    assert feature_length(config, 249734) == 780
    assert feature_length(config, 327760) == 1024
    with pytest.raises(NotImplementedError, match="rotary"):
        geometry({**config, "position_embeddings_type": "relative"})
    with pytest.raises(NotImplementedError, match="adapter"):
        geometry({**config, "add_adapter": True})


def test_unsupported_profiles_fail_before_loading(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "wav2vec2_conformer", "transcription", "fp32")
    for update in ({"precision": "bf16"}, {"precision": "int8"}, {"task": "text_generation"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
