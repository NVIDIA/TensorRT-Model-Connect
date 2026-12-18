# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.mistral.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("model_type", ["Mistral", "mistral"])
def test_mistral_owns_continuation(model_type):
    support = describe(ModelMetadata(config={"model_type": model_type}, model_index={}))
    assert support is not None
    assert support.default_task == "text_continuation"
    assert "text_generation" in support.tasks
    assert describe(ModelMetadata(config={"model_type": "mixtral"}, model_index={})) is None
