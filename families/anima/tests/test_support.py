# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.anima.support import describe


def test_anima_owner():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "AnimaModularPipeline"})
    family, support = resolve_family(metadata)
    assert family == "anima" and support.default_task == "text_to_image"
    assert support.default_precision == "bf16"
    assert {variant.precision for variant in support.variants} == {"bf16", "fp32"}
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "OtherPipeline"})) is None
