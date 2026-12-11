# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_flex_olmo_checkpoint_owns_text_continuation():
    metadata = ModelMetadata(
        {"model_type": "flex_olmo", "architectures": ["FlexOlmoForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "flex_olmo"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"
