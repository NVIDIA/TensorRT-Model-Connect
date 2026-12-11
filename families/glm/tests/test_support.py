# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.glm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_glm_supports_text_continuation():
    support = describe(ModelMetadata({"model_type": "glm"}, {}))
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert describe(ModelMetadata({"model_type": "glm4v"}, {})) is None
