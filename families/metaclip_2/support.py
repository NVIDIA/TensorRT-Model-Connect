# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and task ownership for MetaCLIP 2."""

from tensorrt_model_connect.model_support import Variant, family_support

# fp16 is faster than fp32 on B200 and B300 and passes its own E2E case;
# --precision fp32 still builds the float32 engines.
_describe_dual_encoder = family_support(
    model_types=("metaclip_2",),
    architectures=("MetaClip2Model",),
    tasks=("text_image_to_relevance",),
    default_task="text_image_to_relevance",
    default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32")),
)


def describe(metadata):
    if metadata.architectures and "MetaClip2Model" not in metadata.architectures:
        return None
    return _describe_dual_encoder(metadata)
