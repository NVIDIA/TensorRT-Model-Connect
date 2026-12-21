# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.ddpm.model import build, scheduler_alphas


def test_linear_alphas_match_diffusers():
    from diffusers import DDPMScheduler

    config = {"num_train_timesteps": 1000, "beta_start": 0.0001, "beta_end": 0.02,
              "beta_schedule": "linear", "variance_type": "fixed_large"}
    actual = scheduler_alphas(config)
    reference = DDPMScheduler(**config).alphas_cumprod.numpy()
    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1e-7)
    with pytest.raises(NotImplementedError, match="variance_type"):
        scheduler_alphas({**config, "variance_type": "fixed_small"})


def test_unsupported_requests_fail_before_checkpoint_access(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "ddpm", "image_generation", "fp32")
    for update in ({"precision": "fp16"}, {"task": "text_generation"}, {"max_batch_size": 2},
                   {"tensor_parallel_size": 2}, {"dynamic_kv_cache": True},
                   {"max_sequence_length": 32}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
