# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.pixtral_mlx.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_affine_pixtral_has_a_meaningful_default():
    supported = describe(
        ModelMetadata(
            config={"model_type": "pixtral", "quantization": {"bits": 4, "group_size": 64}},
            model_index={},
        )
    )
    assert supported.tasks == ("images_text_to_text",)
    assert supported.default_task == "images_text_to_text"
    assert supported.default_precision == "fp16"


def test_other_formats_and_backbones_are_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "pixtral"}, model_index={})) is None
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "mistral", "quantization": {"bits": 4, "group_size": 64}},
                model_index={},
            )
        )
        is None
    )


def test_discovery_declines_quantization_metadata_the_builder_rejects():
    for quantization in (
        {"bits": 4, "group_size": 64, "mode": "affine"},
        "affine",
        None,
    ):
        assert (
            describe(
                ModelMetadata(
                    config={"model_type": "pixtral", "quantization": quantization}, model_index={}
                )
            )
            is None
        )
