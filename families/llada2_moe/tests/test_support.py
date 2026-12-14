# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLaDA2 identity and explicit build-profile rejection."""

from dataclasses import replace
import json
import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family
from families.llada2_moe.support import describe


def test_published_checkpoint_resolves(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(dict(model_type="llada2_moe", architectures=["LLaDA2MoeModelLM"]))
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "llada2_moe"
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation", "text_generation")
    assert support.default_precision == "fp32"


def test_other_moe_models_are_not_claimed():
    for name in ("llada", "deepseek_v2", "qwen3_moe"):
        assert describe(ModelMetadata(dict(model_type=name), {})) is None


def test_unsupported_builds_fail_before_reading_assets(tmp_path):
    from families.llada2_moe.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "llada.bundle", "llada2_moe", "text_generation", "fp32"
    )
    cases = [
        dict(dynamic_kv_cache=True),
        dict(task="encoding"),
        dict(precision="bf16"),
        dict(backend="trt_rtx"),
        dict(max_batch_size=2),
        dict(tensor_parallel_size=2),
        dict(context_parallel_size=2),
        dict(quantization="fp8"),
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
