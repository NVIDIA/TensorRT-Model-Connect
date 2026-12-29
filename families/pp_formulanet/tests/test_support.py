# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.pp_formulanet.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_without_architecture_metadata_has_one_image_owner():
    metadata = ModelMetadata(dict(model_type="pp_formulanet"), {})
    family, support = resolve_family(metadata)
    assert family == "pp_formulanet"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}
    assert describe(ModelMetadata(dict(model_type="sam_hq"), {})) is None
