# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.emu3.support import describe


def test_emu3_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "emu3"}, model_index={}), requested_family="emu3"
    )
    assert family == "emu3" and support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
