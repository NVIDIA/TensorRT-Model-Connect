# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "pp_doclayout_v2"},
        {"architectures": ["PPDocLayoutV2ForObjectDetection"]},
        {"model_type": "pp_doclayout_v2", "architectures": ["PPDocLayoutV2ForObjectDetection"]},
    ],
)
def test_pp_doclayout_v2_resolves_to_both_tasks(config):
    family, support = resolve_family(ModelMetadata(config, {}))
    assert family == "pp_doclayout_v2"
    assert support.tasks == ("document_layout", "image_to_boxes")
    assert support.default_task == "document_layout"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "pp_doclayout_v3", "architectures": ["PPDocLayoutV3ForObjectDetection"]},
        {"model_type": "rt_detr_v2", "architectures": ["RTDetrV2ForObjectDetection"]},
        {"model_type": "pp_doclayout_v2_extra"},
    ],
)
def test_pp_doclayout_v2_does_not_claim_unrelated_metadata(config):
    from families.pp_doclayout_v2.support import describe

    assert describe(ModelMetadata(config, {})) is None
