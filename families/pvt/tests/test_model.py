# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.pvt.model import build, validate_config


def test_class_token_stage_retains_its_full_sequence():
    config = {"model_type": "pvt", "num_encoder_blocks": 4, "hidden_sizes": [64,128,320,512],
              "depths": [2,2,2,2], "num_attention_heads": [1,2,5,8],
              "sequence_reduction_ratios": [8,4,2,1], "patch_sizes": [4,2,2,2],
              "strides": [4,2,2,2], "mlp_ratios": [8,8,4,4]}
    assert validate_config(config)["layer_norm_eps"] == 1e-6
    assert validate_config({**config, "layer_norm_eps": 1e-5})["layer_norm_eps"] == 1e-5
    with pytest.raises(ValueError, match="class-token"):
        validate_config({**config, "sequence_reduction_ratios": [8,4,2,2]})


def test_unsupported_profiles_fail_before_checkpoint_access(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "pvt", "classification", "fp32")
    for update in ({"precision": "fp16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"max_sequence_length": 32},
                   {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
