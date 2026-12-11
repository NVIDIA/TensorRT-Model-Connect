# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.minicpm3.support import describe


def test_minicpm3_owner():
    metadata = ModelMetadata(config={"model_type": "minicpm3", "architectures": ["MiniCPM3ForCausalLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "minicpm3"
    assert support.default_task == "text_continuation"
    assert describe(ModelMetadata(config={"model_type": "minicpm"}, model_index={})) is None
