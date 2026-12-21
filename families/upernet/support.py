# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UperNet Swin ownership and its semantic segmentation Task."""


from tensorrt_model_connect.model_support import family_support


_describe = family_support(model_types=("upernet",), tasks=("segmentation",),
                          default_task="segmentation", default_precision="fp32")


def describe(metadata):
    if metadata.model_type != "upernet":
        return None
    backbone = metadata.config.get("backbone_config")
    if not isinstance(backbone, dict) or backbone.get("model_type") != "swin":
        return None
    return _describe(metadata)
