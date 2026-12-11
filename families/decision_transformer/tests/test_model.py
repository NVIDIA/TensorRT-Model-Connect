# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unsupported build profiles fail before loading the checkpoint or importing GPU tools."""
from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.decision_transformer.model import build


@pytest.mark.parametrize("change,error", [
    ({"task": "text_continuation"}, ValueError),
    ({"precision": "fp16"}, NotImplementedError),
    ({"dynamic_kv_cache": True}, NotImplementedError),
    ({"max_batch_size": 2}, NotImplementedError),
    ({"tensor_parallel_size": 2}, NotImplementedError),
    ({"context_parallel_size": 2}, NotImplementedError),
    ({"image_width": 224}, NotImplementedError),
    ({"video_num_frames": 8}, NotImplementedError),
    ({"mtp_seq_len": 2}, NotImplementedError),
])
def test_unimplemented_profiles_are_rejected(tmp_path, change, error):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="decision_transformer", task="trajectory_to_control_predictions", precision="fp32")
    with pytest.raises(error):
        build(replace(request, **change), None)
