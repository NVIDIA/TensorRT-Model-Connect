# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UperNet Swin ownership and its semantic segmentation Task."""


from tensorrt_model_connect.model_support import family_support


_describe = family_support(model_types=("upernet",), tasks=("segmentation",),
                          default_task="segmentation", default_precision="fp32")


def describe(metadata):
    if metadata.config.get("backbone_config", {}).get("model_type") != "swin":
        return None
    return _describe(metadata)
