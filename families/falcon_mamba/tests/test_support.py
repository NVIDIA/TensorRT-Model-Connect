# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.falcon_mamba.support import describe


def test_distinct_falcon_mamba_owner():
    metadata = ModelMetadata(config={"model_type": "falcon_mamba",
        "architectures": ["FalconMambaForCausalLM"]}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "falcon_mamba"
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "mamba"}, model_index={})) is None
