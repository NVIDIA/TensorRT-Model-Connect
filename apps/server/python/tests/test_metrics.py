# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from trtmc_server.metrics import DURATION_BUCKETS, Metrics

INFERENCE = "trtmc_server_inference_duration_seconds"
PREFILL = "trtmc_server_task_prefill_duration_seconds"


def finish(metrics: Metrics, model: str, seconds: float, status: int = 200) -> None:
    metrics.begin()
    metrics.finish(
        "/v1/completions",
        status,
        model=model,
        inference_seconds=seconds,
        timings={"setup_ms": 1.0, "prefill_ms": 2.0, "decode_ms": 3.0},
    )


def samples(metrics: Metrics) -> dict[str, float]:
    lines = metrics.render(ready=True, busy=0, saturation_routes={}).splitlines()
    return {
        name: float(value)
        for name, value in (line.rsplit(" ", 1) for line in lines if not line.startswith("#"))
    }


def test_buckets_are_cumulative_and_include_their_upper_bound() -> None:
    metrics = Metrics()
    for seconds in (0.5, 0.6, 10_000.0):
        finish(metrics, "a", seconds)
    values = samples(metrics)
    assert values[f'{INFERENCE}_bucket{{model="a",le="0.25"}}'] == 0
    assert values[f'{INFERENCE}_bucket{{model="a",le="0.5"}}'] == 1
    assert values[f'{INFERENCE}_bucket{{model="a",le="1"}}'] == 2
    assert values[f'{INFERENCE}_bucket{{model="a",le="600"}}'] == 2
    assert values[f'{INFERENCE}_bucket{{model="a",le="+Inf"}}'] == 3
    assert values[f'{INFERENCE}_count{{model="a"}}'] == 3
    assert values[f'{INFERENCE}_sum{{model="a"}}'] == 10_001.1
    assert list(DURATION_BUCKETS) == sorted(set(DURATION_BUCKETS))


def test_models_are_separate_and_failures_have_no_task_timings() -> None:
    metrics = Metrics()
    finish(metrics, "a", 1.0)
    finish(metrics, "b", 1.0, status=504)
    values = samples(metrics)
    for model in ("a", "b"):
        assert values[f'{INFERENCE}_count{{model="{model}"}}'] == 1
    assert values[f'{PREFILL}_count{{model="a"}}'] == 1
    assert values[f'{PREFILL}_count{{model="b"}}'] == 0
    assert values['trtmc_server_requests_total{model="b",route="/v1/completions",status="504"}'] == 1


def test_every_metric_has_one_help_line_directly_before_its_type() -> None:
    metrics = Metrics()
    finish(metrics, "a", 1.0)
    finish(metrics, "b", 1.0)
    lines = metrics.render(ready=True, busy=0, saturation_routes={}).splitlines()
    types = [index for index, line in enumerate(lines) if line.startswith("# TYPE ")]
    names = [lines[index].split()[2] for index in types]
    assert len(names) == len(set(names)) == 10
    for index, name in zip(types, names, strict=True):
        assert lines[index - 1].startswith(f"# HELP {name} ")


def test_saturation_counters_start_at_zero_and_keep_later_counts() -> None:
    metrics = Metrics()
    routes = {"a": ["/v1/completions", "/v1/responses"]}
    series = 'trtmc_server_requests_total{model="a",route="/v1/completions",status="429"}'
    assert f"{series} 0" in metrics.render(ready=True, busy=0, saturation_routes=routes)
    metrics.reject("/v1/completions", 429, model="a")
    text = metrics.render(ready=True, busy=0, saturation_routes=routes)
    assert f"{series} 1" in text
    assert text.count('status="429"') == 2
