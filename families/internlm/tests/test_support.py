# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.internlm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_internlm_owns_text_continuation():
    for model_type in ("internlm", "internlm2"):
        support = describe(ModelMetadata(config={"model_type": model_type}, model_index={}))
        assert support is not None
        assert support.tasks == ("text_continuation",)
        assert support.default_task == "text_continuation"
        assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
