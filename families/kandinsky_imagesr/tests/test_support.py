# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for kandinsky_imagesr support registration and checkpoint matching."""

from __future__ import annotations

from families.kandinsky_imagesr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_declares_images_text_to_image_edit_for_kandinsky_imagesr() -> None:
    metadata = ModelMetadata(
        config={},
        model_index={
            "_class_name": "KandinskyImageSRPipeline",
            "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKL"],
        },
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_task == "images_text_to_image_edit"
    assert support.default_precision == "bf16"


def test_does_not_claim_other_kandinsky_pipelines() -> None:
    for pipeline_class in (
        "KandinskyPipeline",
        "KandinskyV22Pipeline",
        "Kandinsky3Pipeline",
        "Kandinsky5T2IPipeline",
        "Kandinsky6Pipeline",
    ):
        assert (
            describe(ModelMetadata(config={}, model_index={"_class_name": pipeline_class})) is None
        )
