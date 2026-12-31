# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model discovery for VideoPrism LvT."""

from tensorrt_model_connect.model_support import Variant, family_support

_describe = family_support(
    model_types=("videoprism",),
    architectures=("VideoPrismClipModel",),
    tasks=("text_video_to_relevance", "text_image_to_relevance"),
    default_task="text_video_to_relevance",
    # fp16 is about 7x faster than fp32 on B200 and B300 and passes its own E2E cases;
    # --precision fp32 still builds the float32 graph.
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def describe(metadata):
    if metadata.model_type != "videoprism" or metadata.architectures != ("VideoPrismClipModel",):
        return None
    text = metadata.config.get("text_config")
    vision = metadata.config.get("vision_config")
    if not isinstance(text, dict) or not isinstance(vision, dict):
        return None
    if (
        metadata.config.get("dtype") != "float32"
        or vision.get("image_size") != 288
        or vision.get("num_frames") != 16
        or vision.get("hidden_size") != 768
        or vision.get("tubelet_size") != [1, 18, 18]
        or text.get("max_position_embeddings") != 64
        or text.get("vocab_size") != 32000
    ):
        return None
    return _describe(metadata)
