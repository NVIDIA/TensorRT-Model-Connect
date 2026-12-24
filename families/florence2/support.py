# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    config = metadata.config
    text = config.get("text_config", {})
    vision = config.get("vision_config", {})
    if not isinstance(text, dict) or not isinstance(vision, dict):
        return None
    # The original Florence-2 Base storage layout and DaViT/BART topology.
    if (
        config.get("model_type") == "florence2"
        and metadata.architectures == ("Florence2ForConditionalGeneration",)
        and text.get("d_model") == 768
        and text.get("encoder_layers") == 6
        and text.get("decoder_layers") == 6
        and vision.get("model_type") == "davit"
        and vision.get("depths") == [1, 1, 9, 1]
    ):
        return FamilySupport(("images_text_to_text",), "images_text_to_text", "fp16")
    return None
