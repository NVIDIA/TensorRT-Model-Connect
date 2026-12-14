# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.exaone4.support import describe


def test_support_selects_exaone4():
    support = describe(ModelMetadata(config={"model_type": "exaone4"}, model_index={}))
    assert support.tasks == ("text_generation",)
    assert support.default_task == "text_generation"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "exaone"}, model_index={})) is None
