# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from families.seggpt.model import build
from families.seggpt.support import TASK, describe
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata


def test_checkpoint_identity_and_default_task():
    metadata = ModelMetadata(
        config={"model_type": "seggpt", "architectures": ["SegGptForImageSegmentation"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("image_mask_exemplar_to_semantic_segmentation",)
    assert support.default_task == "image_mask_exemplar_to_semantic_segmentation"
    assert support.default_precision == "fp16"


def test_encoder_only_checkpoint_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "seggpt", "architectures": ["SegGptModel"]},
        model_index={},
    )
    assert describe(metadata) is None


@pytest.mark.parametrize("precision", ["bf16", "fp8", "int8"])
def test_build_refuses_other_precisions_before_loading(tmp_path, precision):
    request = BuildRequest(Path(tmp_path), tmp_path / "seggpt.bundle", "seggpt", TASK, precision)
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, None)
