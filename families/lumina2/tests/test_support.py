# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.lumina2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_lumina2_pipeline_resolves_to_bf16_text_to_image():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "Lumina2Pipeline"})
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_to_image"
    assert support.tasks == ("text_to_image",)
    assert support.default_precision == "bf16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("bf16", None),
        ("bf16", "fp8"),
        ("fp32", None),
    ]


def test_bare_denoiser_is_not_a_pipeline_checkpoint():
    metadata = ModelMetadata(config={"architectures": ["Lumina2Transformer2DModel"]}, model_index={})
    assert describe(metadata) is None
