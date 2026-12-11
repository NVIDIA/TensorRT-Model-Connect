# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from families.helios.schedule import build_schedule


def run_schedule(schedule, initial, flows):
    state = initial
    last_sample = older_model = last_model = 0.0
    observed = []
    for flow, step in zip(flows, schedule, strict=True):
        model = state - step.sigma * flow
        if step.corrector is None:
            corrected = state
        else:
            a, b, c, d = step.corrector
            corrected = a * last_sample + b * last_model + c * model + d * older_model
        a, b, c = step.predictor
        state = a * corrected + b * model + c * last_model
        last_sample = corrected
        older_model, last_model = last_model, model
        observed.append(state)
    return observed


def test_constant_flow_integrates_to_zero_noise():
    schedule = build_schedule(50, 384, 640)
    values = run_schedule(schedule, 1.25, [0.32] * len(schedule))
    expected = 1.25 - schedule[0].sigma * 0.32
    assert math.isclose(values[-1], expected, abs_tol=1e-7)
    assert all(math.isfinite(value) for value in values)


def test_schedule_has_warmup_and_terminal_first_order():
    schedule = build_schedule(5, 384, 640)
    assert all(a.sigma > b.sigma for a, b in zip(schedule, schedule[1:]))
    assert all(step.timestep == 1000.0 * step.sigma for step in schedule)
    assert schedule[0].corrector is None
    assert schedule[1].corrector[-1] == 0.0
    assert schedule[2].corrector[-1] != 0.0
    assert schedule[-1].predictor[-1] == 0.0
    assert math.isclose(schedule[-1].predictor[1], 1.0, abs_tol=1e-7)


def test_nonconstant_flow_matches_diffusers_reference():
    import numpy as np
    import pytest

    torch = pytest.importorskip("torch")
    scheduler_module = pytest.importorskip("diffusers.schedulers.scheduling_helios")
    steps = 12
    schedule = build_schedule(steps, 384, 640)
    scheduler = scheduler_module.HeliosScheduler(
        stages=1, stage_range=[0, 1], use_dynamic_shifting=True
    )
    mu = 0.5 + (9 * 24 * 40 - 256) * (1.15 - 0.5) / (4096 - 256)
    scheduler.set_timesteps(steps, sigmas=np.linspace(0.999, 0.0, steps + 1)[:-1], mu=mu)
    flows = [math.sin(i + 0.1) for i in range(steps)]
    sample = torch.tensor([[1.25]], dtype=torch.float32)
    expected = []
    for t, flow in zip(scheduler.timesteps, flows, strict=True):
        sample = scheduler.step(torch.tensor([[flow]]), t, sample).prev_sample
        expected.append(sample.item())
    assert run_schedule(schedule, 1.25, flows) == pytest.approx(expected, abs=3e-6)
