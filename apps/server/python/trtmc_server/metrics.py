# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small dependency-free Prometheus accumulator for the text MVP."""

from __future__ import annotations

import threading
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping

# One set covers sub-millisecond admission through multi-minute video requests.
DURATION_BUCKETS = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
    1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
)

_DURATIONS = {
    "queue": (
        "trtmc_server_queue_duration_seconds",
        "Time spent acquiring a worker replica for an admitted request.",
    ),
    "inference": (
        "trtmc_server_inference_duration_seconds",
        "Time from worker submission to the end of the request, including failures.",
    ),
    "setup": (
        "trtmc_server_task_setup_duration_seconds",
        "Setup time reported by the model family for a successful text request.",
    ),
    "prefill": (
        "trtmc_server_task_prefill_duration_seconds",
        "Prefill time reported by the model family for a successful text request.",
    ),
    "decode": (
        "trtmc_server_task_decode_duration_seconds",
        "Decode time reported by the model family for a successful text request.",
    ),
}


class _Histogram:
    def __init__(self) -> None:
        self._counts = [0] * (len(DURATION_BUCKETS) + 1)
        self._sum = 0.0

    def observe(self, seconds: float) -> None:
        self._counts[bisect_left(DURATION_BUCKETS, seconds)] += 1
        self._sum += seconds

    def render(self, name: str, model: str) -> list[str]:
        lines = []
        cumulative = 0
        bounds = [*(f"{bound:g}" for bound in DURATION_BUCKETS), "+Inf"]
        for bound, count in zip(bounds, self._counts, strict=True):
            cumulative += count
            lines.append(f'{name}_bucket{{model="{model}",le="{bound}"}} {cumulative}')
        lines.append(f'{name}_sum{{model="{model}"}} {self._sum}')
        lines.append(f'{name}_count{{model="{model}"}} {cumulative}')
        return lines


class Metrics:
    """Accumulate request metrics.

    Callers pass only registered model names, whose syntax needs no label escaping.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._active = 0
        self._durations: dict[str, dict[str, _Histogram]] = {}

    def begin(self) -> None:
        with self._lock:
            self._active += 1

    def finish(
        self,
        route: str,
        status: int,
        *,
        model: str,
        queue_seconds: float = 0.0,
        inference_seconds: float = 0.0,
        timings: dict[str, float] | None = None,
    ) -> None:
        with self._lock:
            self._requests[(model, route, status)] += 1
            self._active = max(0, self._active - 1)
            durations = self._model_durations(model)
            durations["queue"].observe(queue_seconds)
            durations["inference"].observe(inference_seconds)
            if status == 200 and timings is not None:
                for phase in ("setup", "prefill", "decode"):
                    durations[phase].observe(timings[f"{phase}_ms"] / 1000.0)

    def reject(self, route: str, status: int, *, model: str | None) -> None:
        """Count a request refused before admission; None means no registered model."""
        with self._lock:
            self._requests[(model or "", route, status)] += 1

    def render(
        self, *, ready: bool, busy: int, saturation_routes: Mapping[str, Iterable[str]]
    ) -> str:
        """Render all metrics.

        saturation_routes maps each registered model to its routes that can return 429.
        Their counters and the model's histograms start at zero, because rate() cannot
        see the first increment of a series that did not exist at the previous scrape.
        """
        with self._lock:
            for model, routes in saturation_routes.items():
                self._model_durations(model)
                for route in routes:
                    self._requests[(model, route, 429)] += 0
            lines: list[str] = []
            for name, help_text, value in (
                ("ready", "Whether every configured model is ready (1) or not (0).", int(ready)),
                ("queue_depth", "Queued requests; always 0 because the server does not queue.", 0),
                ("active_requests", "Admitted requests that have not finished.", self._active),
                ("busy_replicas", "Ready worker replicas that are serving a request.", busy),
            ):
                lines.extend(_header(f"trtmc_server_{name}", "gauge", help_text))
                lines.append(f"trtmc_server_{name} {value}")
            lines.extend(
                _header(
                    "trtmc_server_requests_total",
                    "counter",
                    "Finished and rejected requests; model is empty if no registered model was named.",
                )
            )
            for (model, route, status), count in sorted(self._requests.items()):
                lines.append(
                    f'trtmc_server_requests_total{{model="{model}",route="{route}",status="{status}"}} {count}'
                )
            for key, (name, help_text) in _DURATIONS.items():
                lines.extend(_header(name, "histogram", help_text))
                for model, durations in sorted(self._durations.items()):
                    lines.extend(durations[key].render(name, model))
        return "\n".join(lines) + "\n"

    def _model_durations(self, model: str) -> dict[str, _Histogram]:
        durations = self._durations.get(model)
        if durations is None:
            durations = self._durations[model] = {key: _Histogram() for key in _DURATIONS}
        return durations


def _header(name: str, kind: str, help_text: str) -> list[str]:
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]
