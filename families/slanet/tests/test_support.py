# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.slanet.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_without_architecture_metadata_has_one_image_owner():
    metadata = ModelMetadata(dict(model_type="slanet"), {})
    family, support = resolve_family(metadata)
    assert family == "slanet"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(model_type="pp_lcnet"), {})) is None
