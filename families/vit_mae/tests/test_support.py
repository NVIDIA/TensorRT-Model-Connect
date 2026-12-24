# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, Variant, resolve_family
from families.vit_mae.support import describe


def test_vit_mae_owner():
    metadata = ModelMetadata(config={"model_type": "vit_mae", "architectures": ["ViTMAEForPreTraining"]}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "vit_mae"
    assert support.default_task == "image_to_token_features"
    assert support.default_precision == "fp16"
    assert support.variants == (Variant("fp16"), Variant("fp32"), Variant("fp16", "fp8"))
    assert describe(ModelMetadata(config={"model_type": "vit"}, model_index={})) is None
