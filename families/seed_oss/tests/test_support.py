# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_seed_oss_checkpoint_identity_and_default_task():
    metadata = ModelMetadata(
        {"model_type": "seed_oss", "architectures": ["SeedOssForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "seed_oss"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
