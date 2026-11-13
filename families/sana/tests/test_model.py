# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.sana.model import build, validate_scheduler


@pytest.mark.parametrize("change", [{"precision": "bf16"}, {"dynamic_kv_cache": True},
    {"max_batch_size": 2}, {"tensor_parallel_size": 2}, {"context_parallel_size": 2},
    {"image_width": 512}, {"image_height": 512}, {"max_sequence_length": 128}])
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="sana", task="text_to_image", precision="fp32")
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


@pytest.mark.parametrize("change", [{"prediction_type": "epsilon"}, {"solver_order": 3},
    {"solver_type": "heun"}, {"flow_shift": 1.0}, {"thresholding": True}])
def test_other_solver_dataflows_are_rejected(change):
    config = {"algorithm_type": "dpmsolver++", "prediction_type": "flow_prediction",
        "solver_order": 2, "solver_type": "midpoint", "use_flow_sigmas": True,
        "final_sigmas_type": "zero", "lower_order_final": True, "thresholding": False,
        "num_train_timesteps": 1000, "flow_shift": 3.0, "use_karras_sigmas": False,
        "use_lu_lambdas": False, "use_exponential_sigmas": False, "use_beta_sigmas": False}
    with pytest.raises(NotImplementedError):
        validate_scheduler({**config, **change})
