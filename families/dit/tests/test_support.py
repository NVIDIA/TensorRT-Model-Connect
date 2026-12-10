# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity and variant tests for the DiT family."""

from families.dit.support import describe
from tensorrt_model_connect.model_support import (
    ModelMetadata,
    Variant,
    resolve_family,
)


def test_dit_pipeline_resolves_to_dit_text_to_image() -> None:
    metadata = ModelMetadata(config={}, model_index={"_class_name": "DiTPipeline"})
    family, support = resolve_family(metadata)
    assert family == "dit"
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "fp32"
    assert support.variants == (
        Variant(precision="fp32"),
        Variant(precision="bf16"),
        Variant(precision="fp16"),
    )


def test_unrelated_diffusion_and_vision_backbones_are_not_claimed() -> None:
    for pipeline_class in (
        "PixArtAlphaPipeline",
        "PixArtSigmaPipeline",
        "HunyuanDiTPipeline",
        "DDPMPipeline",
        "StableDiffusionPipeline",
    ):
        assert (
            describe(ModelMetadata(config={}, model_index={"_class_name": pipeline_class})) is None
        )

    assert (
        describe(
            ModelMetadata(
                config={"model_type": "beit", "architectures": ["BeitForImageClassification"]},
                model_index={},
            )
        )
        is None
    )
