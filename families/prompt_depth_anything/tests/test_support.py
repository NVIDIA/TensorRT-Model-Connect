# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.prompt_depth_anything.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_exact_checkpoint_architecture_has_one_depth_owner():
    metadata = ModelMetadata(
        dict(
            model_type="prompt_depth_anything",
            architectures=["PromptDepthAnythingForDepthEstimation"],
        ),
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "prompt_depth_anything"
    assert support.default_task == "monocular_depth"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="depth_anything"), {})) is None
