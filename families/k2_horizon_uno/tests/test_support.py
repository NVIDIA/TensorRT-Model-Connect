# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata
from families.k2_horizon_uno.support import describe


def test_uno_adapter_binds_continuation():
    metadata = ModelMetadata(config={}, model_index={}, files=frozenset({"adapter_config.json", "adapter_model.safetensors"}))
    support = describe(metadata)
    assert support is not None and support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
    assert "text_generation" in support.tasks
    assert describe(ModelMetadata(config={}, model_index={})) is None
