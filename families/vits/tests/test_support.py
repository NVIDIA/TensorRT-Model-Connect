# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.vits.support import describe


def test_vits_speech_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "vits", "architectures": ["VitsModel"]}, model_index={})
    )
    assert family == "vits"
    assert support.default_task == "text_to_speech"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}
    assert describe(ModelMetadata(config={"model_type": "bark"}, model_index={})) is None
