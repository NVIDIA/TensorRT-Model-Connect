# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.mamba.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_mamba_checkpoint_owns_continuation():
    support = describe(ModelMetadata(config={"model_type": "mamba"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert describe(ModelMetadata(config={"model_type": "mamba2"}, model_index={})) is None
