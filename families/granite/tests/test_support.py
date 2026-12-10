# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.granite.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_granite_owns_text_continuation():
    support = describe(ModelMetadata(config={"model_type": "granite"}, model_index={}))
    assert support is not None and support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation", "text_generation")
    assert describe(ModelMetadata(config={"model_type": "granitemoe"}, model_index={})) is None
