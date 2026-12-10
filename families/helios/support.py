# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity and Task binding for the Diffusers Helios base pipeline."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata


_COMPONENTS = {
    "scheduler": ["diffusers", "HeliosScheduler"],
    "text_encoder": ["transformers", "UMT5EncoderModel"],
    "tokenizer": ["transformers", "T5TokenizerFast"],
    "transformer": ["diffusers", "HeliosTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
}
_SUPPORT = FamilySupport(
    tasks=("video_text_to_future_video",),
    default_task="video_text_to_future_video",
    default_precision="bf16",
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.pipeline_class != "HeliosPipeline":
        return None
    if any(metadata.model_index.get(name) != value for name, value in _COMPONENTS.items()):
        return None
    return _SUPPORT
