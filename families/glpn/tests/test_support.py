# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.glpn.support import describe


def test_glpn_resolves_trained_encoder_task():
    metadata = ModelMetadata(
        config={"model_type": "glpn", "architectures": ["GLPNForDepthEstimation"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "glpn"
    assert support.default_task == "image_to_spatial_features"
    assert support.tasks == ("image_to_spatial_features",)
    assert support.default_precision == "fp32"


def test_glpn_rejects_undeclared_checkpoint():
    metadata = ModelMetadata(
        config={"model_type": "glpn", "architectures": ["GLPNModel"]}, model_index={}
    )
    assert describe(metadata) is None
