# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.pp_ocrv5_det.model import build


@pytest.mark.parametrize("change", [{"precision": "fp16"}, {"dynamic_kv_cache": True},
    {"max_batch_size": 2}, {"tensor_parallel_size": 2}, {"context_parallel_size": 2},
    {"image_width": 320}, {"image_height": 320}, {"max_sequence_length": 40}])
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="pp_ocrv5_det", task="image_to_semantic_segmentation", precision="fp32")
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)
