# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.git.support import describe


def test_git_owner():
    metadata = ModelMetadata(config={"model_type": "git", "architectures": ["GitForCausalLM"]}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "git"
    assert support.default_task == "vision_language_generation"
    assert describe(ModelMetadata(config={"model_type": "clip"}, model_index={})) is None
