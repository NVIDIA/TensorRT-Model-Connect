# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata
from families.colpali.model import build
from families.colpali.support import describe


def test_fp16_is_the_default():
    support = describe(ModelMetadata(config={"architectures": ["ColPaliForRetrieval"]},
        model_index={}))
    assert support.default_precision == "fp16"


def test_bf16_is_not_qualified(tmp_path):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="colpali", task="text_image_to_relevance", precision="fp16")
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build(replace(request, precision="bf16"), None)
