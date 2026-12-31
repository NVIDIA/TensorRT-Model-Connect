# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.shap_e.support import TASK, describe


def test_discover_text_to_mesh():
    match = describe(ModelMetadata({}, {"_class_name": "ShapEPipeline"}))
    assert match is not None
    assert match.default_task == TASK
    assert match.tasks == (TASK,)
    assert match.default_precision == "fp16"


def test_reject_image_variant():
    assert describe(ModelMetadata({}, {"_class_name": "ShapEImg2ImgPipeline"})) is None


def test_declare_fp16_and_fp32_variants():
    match = describe(ModelMetadata({}, {"_class_name": "ShapEPipeline"}))
    assert {variant.precision for variant in match.variants} == {"fp16", "fp32"}


def test_reject_bf16_before_loading():
    from types import SimpleNamespace

    import pytest

    from families.shap_e.model import build

    request = SimpleNamespace(task=TASK, backend="trt", precision="bf16")
    with pytest.raises(ValueError, match="fp16 and FP32"):
        build(request, None)
