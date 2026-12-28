# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.tipsv2_dpt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_tipsv2_dpt_resolves_to_aligned_spatial_features():
    metadata = ModelMetadata({"model_type": "tipsv2_dpt", "architectures": ["TIPSv2DPTModel"]}, {})
    family, support = resolve_family(metadata)
    assert family == "tipsv2_dpt"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp16"
    assert {(v.precision, v.quantization) for v in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }
    assert describe(ModelMetadata(dict(metadata.config, model_type="llama"), {})) is None
