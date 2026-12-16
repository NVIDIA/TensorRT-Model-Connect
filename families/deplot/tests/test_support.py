# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.deplot.support import describe


def test_support_selects_pix2struct():
    support = describe(ModelMetadata(config={"model_type": "pix2struct"}, model_index={}))
    assert support.tasks == ("vision_language_generation",)
    assert support.default_task == "vision_language_generation"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "t5"}, model_index={})) is None
