# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_latte_pipeline_resolves_to_native_video_task():
    family, support = resolve_family(ModelMetadata({}, {"_class_name": "LattePipeline"}))
    assert family == "latte"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "fp16"
    assert [variant.precision for variant in support.variants] == ["fp16", "fp32"]
