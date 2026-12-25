# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.sana.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_sana_has_a_text_to_image_default():
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "SanaPipeline"}))
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"
    assert {(variant.precision, variant.quantization) for variant in support.variants} >= {
        ("bf16", None),
        ("fp32", None),
        ("bf16", "fp8"),
    }


def test_other_flow_pipelines_are_not_claimed():
    for pipeline in ("SanaVideoPipeline", "FluxPipeline", "PixArtAlphaPipeline"):
        assert describe(ModelMetadata(config={}, model_index={"_class_name": pipeline})) is None
