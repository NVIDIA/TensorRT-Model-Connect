# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify the Marigold appearance checkpoint by its declared output layout."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_SUPPORT = FamilySupport(
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)

_APPEARANCE = {
    "target_names": ["albedo", "material"],
    "albedo": {"prediction_space": "srgb"},
    "material": {"prediction_space": "stack", "sub_target_names": ["roughness", "metallicity", None]},
    "roughness": {"prediction_space": "linear", "up_to_scale": False},
    "metallicity": {"prediction_space": "linear", "up_to_scale": False},
}


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.pipeline_class != "MarigoldIntrinsicsPipeline":
        return None
    if metadata.model_index.get("prediction_type") != "intrinsics":
        return None
    properties = metadata.model_index.get("target_properties")
    if properties != _APPEARANCE:
        return None
    if properties["roughness"]["up_to_scale"] is not False or properties["metallicity"]["up_to_scale"] is not False:
        return None
    return _SUPPORT
