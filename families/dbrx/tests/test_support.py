# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "dbrx"},
        {"architectures": ["DbrxForCausalLM"]},
        {"model_type": "dbrx", "architectures": ["DbrxForCausalLM"]},
    ],
    ids=["model-type-only", "architecture-only", "combined"],
)
def test_dbrx_checkpoint_identity_and_default_task(config):
    metadata = ModelMetadata(config, {})
    family, support = resolve_family(metadata)
    assert family == "dbrx"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
