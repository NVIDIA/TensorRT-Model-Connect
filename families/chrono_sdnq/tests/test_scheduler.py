# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest


@pytest.mark.parametrize("count", [1, 2, 3, 7])
def test_native_predictor_and_corrector_match_original_unipc(count, tmp_path):
    import torch
    from diffusers import UniPCMultistepScheduler

    root = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    if not root:
        pytest.skip("set TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT for the scheduler comparison")
    scheduler = UniPCMultistepScheduler(
        solver_order=2,
        solver_type="bh2",
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=5.0,
        predict_x0=True,
        lower_order_final=True,
        final_sigmas_type="zero",
    )
    scheduler.set_timesteps(count)
    sample = torch.tensor([-2.0, 0.5, 1.0]).reshape(1, 3, 1, 1, 1)
    velocities = [
        (torch.sin(torch.arange(3).float() + step * 0.3) * 0.1).reshape_as(sample)
        for step in range(count)
    ]
    data = {
        "time": scheduler.timesteps.tolist(),
        "sigma": scheduler.sigmas.tolist(),
        "sample": sample.reshape(-1).tolist(),
        "velocities": [value.reshape(-1).tolist() for value in velocities],
    }
    expected = []
    for time, velocity in zip(scheduler.timesteps, velocities):
        sample = scheduler.step(velocity, time, sample).prev_sample
        expected.append(sample.numpy().reshape(-1).copy())
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    subprocess.run(
        [str(Path(root) / "test_chrono_sdnq_scheduler"), str(source), str(destination)], check=True
    )
    actual = np.asarray(json.loads(destination.read_text())["values"])
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
