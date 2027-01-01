# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a suite's outputs on TRTMC and on the native model, keeping the output files.

Checks that judge generated media as a whole (``tts_intelligibility``, ``geneval``, ``edit_similarity``,
``replay_parity``) read the files each request wrote under ``scratch/<request id>``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from . import execution
from .aiperf_runner import AiperfRun
from .config import Environment
from .services import serving
from .suites import request_sha

# (request directory, the server's record of the request) per suite sample, in suite order.
Outputs = list[tuple[Path, dict[str, Any]]]


def is_video(request: Mapping[str, Any]) -> bool:
    return request.get("media_type") == "video" or int(request.get("num_frames") or 1) > 1


def generate(environment: Environment, model: dict[str, Any], backend: str, out: Path, suite: Any,
             python: str | None = None, precision: str | None = None, reuse: bool = False, *, mode: str = "eager",
             compile_fallback: str | None = None) -> Outputs:
    """``reuse``: return an earlier generation in ``out`` when it sent exactly these requests and its
    outputs are still there (rechecking finished results). ``mode``: the native model's (eager or compile)."""
    from .runner import _observations
    from . import execution

    if reuse and (earlier := _reusable(out, suite)) is not None:
        return earlier
    execution.attempt(suite.name, "candidate" if backend == "trtmc" else "reference")
    if out.is_dir() and any(out.iterdir()):
        # Keep original exports and request files readable when a recheck regenerates outputs.
        out = out / f"rerun-{time.time_ns()}"
    kwargs = ({"precision": precision, "python": python, "mode": mode, "compile_fallback": compile_fallback}
              if backend != "trtmc" else {})
    with serving(environment, model, backend, out, keep_artifacts=True, **kwargs) as service:
        if backend != "trtmc" and mode == "compile":
            from . import absolute

            absolute._prepare_and_run_compile_probe(
                environment, service, model,
                lambda: absolute.select_suite_compile_probes(model, suite, service),
                out=service.get("out") or out,
            )
        _observations(environment, service, model, suite, out / "aiperf")
    outputs = _answered(out, suite)
    if outputs is None:
        raise RuntimeError(f"{backend} did not answer all {len(suite.samples)} requests")
    return outputs


def _reusable(out: Path, suite: Any) -> Outputs | None:
    """The latest earlier generation in ``out`` (or a recheck's ``rerun-*`` below it) of exactly these requests
    whose outputs and evidence are still there."""
    from . import execution

    for previous in [*sorted(out.glob("rerun-*"), reverse=True), out]:
        if not execution.can_reuse(previous / "aiperf"):
            continue
        try:
            earlier = _earlier(previous, suite)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if earlier is not None:
            return earlier
    return None


def _answered(out: Path, suite: Any) -> Outputs | None:
    # Warmup advances AIPerf's dataset cursor. Join profiling requests to server
    # artifacts, then put them in suite order; arrival order is not label order.
    path = out / "records.jsonl"
    records = [json.loads(line) for line in path.read_text().split("\n") if line.strip()] if path.is_file() else []
    records = [record for record in records if record.get("route", "").startswith("/v1/tasks/")]
    by_id = {record["request_id"]: record for record in records}
    run = AiperfRun(out / "aiperf", 0, [])
    raw, indices = run.raw_records(), run.conversation_indices()
    if len(by_id) != len(records) or len(raw) != len(suite.samples) or len(indices) != len(suite.samples):
        return None
    by_sample = {}
    seen = set()
    for row in raw:
        identifier = row["metadata"].get("x_request_id")
        if identifier not in by_id or identifier in seen or row.get("status") != 200 or row.get("error"):
            return None
        index = indices.get(execution.normalize_sample_id(row["metadata"].get("conversation_id")))
        if index is None or index in by_sample:
            return None
        if request_sha(row["payload"]["request"]) != request_sha(suite.samples[index]["request"]):
            return None
        seen.add(identifier)
        by_sample[index] = by_id[identifier]
    ordered = []
    for index in range(len(suite.samples)):
        if index not in by_sample:
            return None
        record = by_sample[index]
        ordered.append((out / "scratch" / str(record["request_id"]), record))
    return ordered


def _earlier(out: Path, suite: Any) -> Outputs | None:
    inputs = out / "aiperf.inputs.jsonl"
    expected = "".join(json.dumps({"text": json.dumps({"request": sample["request"]})}) + "\n" for sample in suite.samples)
    if not inputs.is_file() or inputs.read_text() != expected:
        return None
    outputs = _answered(out, suite)
    return outputs if outputs is not None and all(workdir.is_dir() for workdir, _ in outputs) else None


def generate_native(environment: Environment, model: dict[str, Any], suite: Any, python: str, out: Path,
                    label: str, skip: tuple[str, str] | None = None,
                    reuse: bool = False) -> tuple[Outputs, str, str, str]:
    """The native model's outputs and the (backend, precision, mode) that produced them: the reference adapter
    at the Perf precisions in order (``skip`` excluded), each in its native modes (torch.compile, else eager in
    its place). ``reuse`` (rechecking finished results) first returns the earlier generation of these requests
    in whichever mode it ran."""
    from .runner import accuracy_precisions, first_native, native_modes

    precisions = [precision for precision in accuracy_precisions(model["reference"]) if ("reference", precision) != skip]
    if not precisions:
        raise RuntimeError("no other native precision")

    def directory(mode: str, precision: str) -> Path:  # eager keeps the directory of earlier, eager-only results
        return out / (f"{label}-native-reference-{precision}" if mode == "eager"
                      else f"{label}-native-reference-{mode}-{precision}")

    if reuse:
        for precision in precisions:
            for mode in native_modes(model["reference"]):
                if (earlier := _reusable(directory(mode, precision), suite)) is not None:
                    return earlier, "reference", precision, mode
    outputs, attempt = first_native(model["reference"], lambda attempt: generate(
        environment, model, "reference", directory(attempt.mode, attempt.precision), suite, python, attempt.precision,
        mode=attempt.mode, compile_fallback=attempt.compile_fallback), precisions=precisions)
    return outputs, "reference", attempt.precision, attempt.mode


def media_source(workdir: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """Where a request's generated frames are: its request directory, plus the frame files the
    observation lists and their frame indices (a server that keeps only sampled frames)."""
    observation = record.get("observation") or {}
    files = [str(path) for path in (observation.get("frame_artifacts") or observation.get("image_artifacts") or [])
             if isinstance(path, str)]
    source: dict[str, Any] = {"dir": str(workdir)}
    if files:
        source.update(files=files, indices=observation.get("artifact_indices"))
    return source
