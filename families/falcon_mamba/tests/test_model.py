# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from tensorrt_model_connect import BuildRequest
from families.falcon_mamba.config import ModelConfig
from families.falcon_mamba.model import build


def test_intermediate_width_is_explicit():
    config = ModelConfig.from_json(json.dumps({"model_type": "falcon_mamba", "hidden_size": 8,
        "intermediate_size": 32, "expand": 2, "num_hidden_layers": 2}))
    assert config.intermediate_size == 32
    assert config.intermediate_size != config.hidden_size * config.raw["expand"]


def test_reject_unsupported_profiles(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "falcon_mamba", "text_continuation", "fp32")
    for update in ({"precision": "fp16"}, {"task": "encoding"}, {"max_batch_size": 2},
                   {"tensor_parallel_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
