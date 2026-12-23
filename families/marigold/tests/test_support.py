# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata


def test_appearance_owns_only_the_appearance_task():
    from families.marigold.support import describe

    properties = {
        "target_names": ["albedo", "material"],
        "albedo": {"prediction_space": "srgb"},
        "material": {"prediction_space": "stack", "sub_target_names": ["roughness", "metallicity", None]},
        "roughness": {"prediction_space": "linear", "up_to_scale": False},
        "metallicity": {"prediction_space": "linear", "up_to_scale": False},
    }
    appearance = {
        "_class_name": "MarigoldIntrinsicsPipeline",
        "prediction_type": "intrinsics",
        "target_properties": properties,
    }
    support = describe(ModelMetadata({}, appearance))
    assert support.default_task == "images_text_to_image_edit"
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_precision == "fp16"
    assert {(variant.precision, variant.quantization) for variant in support.variants} == {
        ("fp16", None), ("fp32", None), ("fp16", "fp8"),
    }
    assert describe(ModelMetadata({}, {**appearance, "_class_name": "MarigoldDepthPipeline"})) is None
    lighting = {**appearance, "target_properties": {"target_names": ["albedo", "diffuse", "residual"]}}
    assert describe(ModelMetadata({}, lighting)) is None
    swapped = {**appearance, "target_properties": {**properties, "target_names": ["material", "albedo"]}}
    assert describe(ModelMetadata({}, swapped)) is None
