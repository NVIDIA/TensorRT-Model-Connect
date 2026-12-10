# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model discovery through the shared build entrypoint."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_skyreels_v2_defaults_to_the_exact_text_to_video_task():
    family, support = resolve_family(ModelMetadata({}, {"_class_name": "SkyReelsV2Pipeline"}))
    assert family == "skyreels_v2"
    assert support.default_task == "text_to_video"
    assert support.tasks == ("text_to_video",)
    assert support.default_precision == "bf16"
