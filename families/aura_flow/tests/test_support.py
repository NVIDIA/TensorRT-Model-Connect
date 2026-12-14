# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.aura_flow.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_auraflow_pipeline_resolves_to_fp32_text_to_image():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "AuraFlowPipeline"})
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_to_image"
    assert support.tasks == ("text_to_image",)
    assert support.default_precision == "fp32"


def test_bare_denoiser_is_not_a_pipeline_checkpoint():
    metadata = ModelMetadata(config={"architectures": ["AuraFlowTransformer2DModel"]}, model_index={})
    assert describe(metadata) is None
