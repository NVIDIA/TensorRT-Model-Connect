# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce raw worker observations into task-aware performance metrics."""

from __future__ import annotations

import math
from statistics import fmean
from typing import Any, Mapping, Sequence

from .operations import operation_for_name
from .types import BenchmarkError


def _numbers(observations: Sequence[Mapping[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for observation in observations:
        value = observation.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        converted = float(value)
        if math.isfinite(converted):
            values.append(converted)
    return values


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise BenchmarkError("cannot compute a percentile from no observations")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "mean": fmean(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values),
    }


def _engine_gpu_metrics(
    observations: Sequence[Mapping[str, Any]], sample_count: int
) -> dict[str, Any]:
    """Summarize TensorRT engine GPU time when every observation reports it."""

    gpu = _numbers(observations, "engine_gpu_ms")
    if not gpu or len(gpu) != sample_count:
        return {}
    result: dict[str, Any] = {"engine_gpu_ms": _summary(gpu)}
    launches = _numbers(observations, "engine_launches")
    if len(launches) == sample_count:
        result["engine_launches"] = _summary(launches)
    labels = sorted({
        label
        for observation in observations
        if isinstance(observation.get("engine_gpu_ms_by_label"), Mapping)
        for label in observation["engine_gpu_ms_by_label"]
    })
    by_label = {}
    for label in labels:
        # A label without launches in a call used no GPU time in that call.
        values = [
            float(observation.get("engine_gpu_ms_by_label", {}).get(label, 0.0))
            for observation in observations
        ]
        if all(math.isfinite(value) for value in values):
            by_label[label] = _summary(values)
    if by_label:
        result["engine_gpu_ms_by_label"] = by_label
    return result


def reduce_metrics(
    operation: str,
    observations: Sequence[Mapping[str, Any]],
    *,
    request: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return common latency plus operation-specific rate/stage metrics."""

    operation_spec = operation_for_name(operation)
    latency = _numbers(observations, "runtime_e2e_wall_ms")
    if not latency:
        raise BenchmarkError("worker returned no runtime_e2e_wall_ms observations")
    if len(latency) != len(observations):
        raise BenchmarkError("worker must report finite runtime_e2e_wall_ms in every observation")
    total_seconds = sum(latency) / 1000.0
    if total_seconds <= 0:
        raise BenchmarkError("worker returned a non-positive total measured duration")
    metrics: dict[str, Any] = {
        "sample_count": len(latency),
        "latency_ms": _summary(latency),
        "request_throughput_per_s": len(latency) / total_seconds,
        "primary": {
            "name": "runtime_e2e_wall_ms.p50",
            "value": _percentile(latency, 0.50),
            "unit": "ms",
        },
    }

    rate_metrics, per_item = operation_spec.metrics_for_request(request or {})
    for rate in rate_metrics:
        values = _numbers(observations, rate.observation_field)
        if len(values) != len(latency):
            raise BenchmarkError(
                f"worker operation {operation!r} must report finite "
                f"{rate.observation_field} in every observation"
            )
        rate_value = sum(values) / total_seconds
        metrics[rate.result_name] = rate_value
        if rate.inverse_result_name is not None and rate_value > 0:
            metrics[rate.inverse_result_name] = 1.0 / rate_value

    engine_gpu = _engine_gpu_metrics(observations, len(latency))
    if engine_gpu:
        metrics.update(engine_gpu)

    stages = {}
    for field in operation_spec.stage_timings:
        values = _numbers(observations, field)
        if values:
            stages[field] = _summary(values)
    if stages:
        metrics["reported_stages_ms"] = stages

    if per_item is not None:
        counts = _numbers(observations, per_item.count_field)
        if len(counts) != len(latency):
            raise BenchmarkError(
                f"worker operation {operation!r} must report finite "
                f"{per_item.count_field} in every observation"
            )
        seconds_per_item = [
            duration_ms / count / 1000.0
            for duration_ms, count in zip(latency, counts, strict=False)
            if count > 0
        ]
        if seconds_per_item:
            metrics[per_item.result_name] = _percentile(seconds_per_item, 0.50)
    return metrics
