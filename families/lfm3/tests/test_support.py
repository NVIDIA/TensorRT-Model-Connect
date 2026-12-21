# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.lfm3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_lfm3_uses_text_continuation():
    support = describe(ModelMetadata(config={"model_type": "lfm3"}, model_index={}))
    assert support is not None and support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert describe(ModelMetadata(config={"model_type": "lfm2"}, model_index={})) is None
