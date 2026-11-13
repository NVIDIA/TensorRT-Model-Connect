# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.seamless_m4t.support import describe


def test_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "seamless_m4t"}, model_index={})
    )
    assert family == "seamless_m4t" and support.default_task == "text_generation"
    assert describe(ModelMetadata(config={"model_type": "m2m_100"}, model_index={})) is None
