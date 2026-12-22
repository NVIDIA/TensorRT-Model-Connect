# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.swin2sr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_declares_images_text_to_image_edit_for_super_resolution():
    metadata = ModelMetadata(
        config={"model_type": "swin2sr", "architectures": ["Swin2SRForImageSuperResolution"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_task == "images_text_to_image_edit"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
    ]


def test_does_not_claim_swin_classifiers_or_headless_backbones():
    for model_type, architecture in (
        ("swinv2", "Swinv2ForImageClassification"),
        ("swin", "SwinForImageClassification"),
        ("swin2sr", "Swin2SRModel"),
    ):
        assert (
            describe(
                ModelMetadata(
                    config={"model_type": model_type, "architectures": [architecture]},
                    model_index={},
                )
            )
            is None
        )
