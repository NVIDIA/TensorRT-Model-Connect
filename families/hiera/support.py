# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant

# fp16 is faster than fp32 on B200 and B300 and passes its own E2E case;
# --precision fp32 still builds the float32 graph.
_VARIANTS = (Variant(precision="fp16"), Variant(precision="fp32"))


def describe(metadata):
    if metadata.model_type == "hiera" and metadata.architectures == ("HieraModel",):
        return FamilySupport(
            ("image_to_pooled_features",), "image_to_pooled_features", "fp16", _VARIANTS
        )
    return None
