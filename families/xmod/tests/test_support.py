# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.xmod.support import describe


def test_xmod_owner():
    metadata = ModelMetadata(config={"model_type": "xmod", "architectures": ["XmodForMaskedLM"]}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "xmod"
    assert support.default_task == "encoding"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None), ("fp32", None), ("fp16", "fp8")}
    assert describe(ModelMetadata(config={"model_type": "xlm-roberta"}, model_index={})) is None
