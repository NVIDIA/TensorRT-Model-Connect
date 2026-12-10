# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for flux."""

from tensorrt_model_connect.model_support import ModelMetadata, family_support


_flux1 = family_support(
    model_types=("flux",),
    pipeline_classes=("FluxPipeline",),
    tasks=("text_to_image", "batch_text_to_image", "image_generation", "image_generation_batch"),
    default_task="text_to_image",
)


_flux2 = family_support(
    model_types=("flux.2",),
    pipeline_classes=("Flux2KleinPipeline", "Flux2Pipeline"),
    tasks=("text_to_image", "image_generation", "image_generation_batch"),
    default_task="text_to_image",
)


def describe(metadata: ModelMetadata):
    return _flux2(metadata) or _flux1(metadata)
