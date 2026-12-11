# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.cwm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_cwm_checkpoint_support():
    support = describe(ModelMetadata(config={"model_type": "cwm"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
