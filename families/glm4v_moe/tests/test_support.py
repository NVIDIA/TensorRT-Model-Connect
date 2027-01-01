# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-4.5V identity and explicit build-profile rejection."""

from dataclasses import replace
import json
import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family
from families.glm4v_moe.support import describe


def test_published_checkpoint_resolves(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(dict(model_type="glm4v_moe", architectures=["GLM-4.5VMoeModelLM"]))
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "glm4v_moe"
    assert support.default_task == "vision_language_generation"
    assert support.default_precision == "bf16"


def test_other_moe_models_are_not_claimed():
    for name in ("llada", "deepseek_v2", "qwen3_moe"):
        assert describe(ModelMetadata(dict(model_type=name), {})) is None


def test_unsupported_builds_fail_before_reading_assets(tmp_path):
    from families.glm4v_moe.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "glm.bundle", "glm4v_moe", "vision_language_generation", "bf16"
    )
    cases = [
        dict(dynamic_kv_cache=True),
        dict(task="encoding"),
        dict(precision="fp32"),
        dict(backend="trt_rtx"),
        dict(max_batch_size=2),
        dict(tensor_parallel_size=2),
        dict(context_parallel_size=2),
        dict(quantization="nvfp4"),
        dict(fp32_layers=(0,)),
        dict(mtp_seq_len=2),
        dict(max_sequence_length=320),
        dict(image_height=64),
        dict(image_width=64),
        dict(video_num_frames=1),
    ]
    for change in cases:
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **change), None)
