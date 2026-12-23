# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published pipeline identity and explicit build-profile rejection."""

import json
from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family
from families.hunyuan_video.support import describe


def test_published_pipeline_resolves(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps(dict(_class_name="HunyuanVideoPipeline")))
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "hunyuan_video"
    assert support.default_task == "image_generation"
    assert support.default_precision == "bf16"


def test_other_pipelines_are_not_claimed():
    for name in ("HunyuanVideo15Pipeline", "HunyuanVideoImageToVideoPipeline", "CogVideoXPipeline"):
        assert describe(ModelMetadata({}, dict(_class_name=name))) is None


def test_unsupported_builds_fail_before_reading_assets(tmp_path):
    from families.hunyuan_video.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "video.bundle", "hunyuan_video", "image_generation", "fp32"
    )
    cases = [
        dict(dynamic_kv_cache=True),
        dict(task="text_generation"),
        dict(precision="fp16"),
        dict(backend="trt_rtx"),
        dict(max_batch_size=2),
        dict(tensor_parallel_size=2),
        dict(context_parallel_size=2),
        dict(quantization="fp8"),
        dict(fp32_layers=(0,)),
        dict(mtp_seq_len=2),
        dict(max_sequence_length=32),
        dict(image_height=128),
        dict(image_width=128),
        dict(video_num_frames=9),
    ]
    for change in cases:
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **change), None)


def test_bf16_and_fp32_builds_pass_validation(tmp_path):
    from families.hunyuan_video.model import build

    for precision in ("bf16", "BF16", "fp32"):
        request = BuildRequest(
            tmp_path, tmp_path / "video.bundle", "hunyuan_video", "image_generation", precision
        )
        # Validation passes; the build then stops at the missing pipeline index.
        with pytest.raises(FileNotFoundError):
            build(request, None)
