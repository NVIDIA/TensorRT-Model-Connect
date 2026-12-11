# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def test_compiled_ddpm_coefficients_match_the_original_scheduler(monkeypatch):
    import torch
    from diffusers import DDPMScheduler
    import diffusers.schedulers.scheduling_ddpm as original
    from families.kandinsky22.graph import compile_schedules

    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="linear",
        clip_sample=True,
        prediction_type="epsilon",
        steps_offset=1,
    )
    schedules = compile_schedules(scheduler)
    sample = torch.tensor([[[[-2.0, -0.25], [0.5, 2.0]]]])
    prediction = torch.tensor([[[[0.2, -0.4], [0.7, -0.1]]]])
    noise = torch.tensor([[[[0.3, -1.0], [0.25, 0.8]]]])
    monkeypatch.setattr(original, "randn_tensor", lambda *args, **kwargs: noise)
    for count in [1, 2, 3, 50, 999]:
        scheduler.set_timesteps(count)
        for index in sorted({0, count // 2, count - 1}):
            timestep = scheduler.timesteps[index]
            step = schedules[count][index]
            expected = scheduler.step(prediction, timestep, sample).prev_sample
            estimate = ((sample - step["beta_sqrt"] * prediction) / step["alpha_sqrt"]).clamp(
                -1.0, 1.0
            )
            actual = (
                step["original_coeff"] * estimate
                + step["sample_coeff"] * sample
                + step["noise_std"] * noise
            )
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-7)
    with pytest.raises(NotImplementedError):
        compile_schedules(DDPMScheduler(variance_type="learned_range"))
