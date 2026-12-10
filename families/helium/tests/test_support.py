# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.helium.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_helium_support():
    family, support = resolve_family(
        ModelMetadata({"model_type": "helium", "architectures": ["HeliumForCausalLM"]}, {})
    )
    assert family == "helium"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
    assert (
        describe(ModelMetadata({"model_type": "helium", "architectures": ["HeliumModel"]}, {}))
        is None
    )
