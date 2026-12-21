# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gemma-owned build command and typed inputs; importing this module is CPU-only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tensorrt_model_connect.build import select_backend
from tensorrt_model_connect.bundle_writer import BundleWriter
from tensorrt_model_connect.graph_transform import graph_transform
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family, resolve_model

from .build_request import BuildRequest

from .edge_llm.cli import execution_inputs
from .edge_llm.config import with_execution


def build_bundle(request: BuildRequest, output: Path) -> None:
    """Build and publish through the owning model, preserving atomic failure."""
    request = replace(request, output_path=output)
    select_backend(request.backend)
    from .model import build as build_model

    writer = BundleWriter(output)
    writer.record_build(request)
    try:
        with graph_transform(request.graph_transform):
            build_model(request, writer)
        writer.finish()
    except BaseException:
        writer.abort()
        raise

def build(
    *, model: str, output: Path, revision: str | None = None,
    task: str | None = None, precision: str | None = None, backend: str = "trt",
    max_sequence_length: int | None = None, tensor_parallel_size: int = 1,
    verbose: bool = False,
    quantization: str | None = None,
    edge_builder_python: Path | None = None,
    execution_variant: str | None = None, companion: list[str] | tuple[str, ...] = (),
    spec_draft_top_k: int | None = None,
) -> int:
    """Run the declared owner command; help never imports this handler."""
    execution = execution_inputs(execution_variant, companion, spec_draft_top_k)
    model_dir = resolve_model(model, revision)
    metadata = load_model_metadata(model_dir)
    resolve_family(metadata, "gemma")
    from .support import describe

    support = describe(metadata)
    task = task or ("text_continuation" if execution is not None else support.default_task)
    if task not in support.tasks:
        raise ValueError(f"Gemma checkpoint does not support task={task!r}")
    if precision is None:
        edge_default = execution is not None or metadata.config.get("model_type") in {
            "gemma4", "gemma4_unified",
        }
        precision = "fp16" if edge_default else "fp32"
    request = BuildRequest(
        model_dir=model_dir, output_path=output, family="gemma",
        task=task, precision=precision, backend=backend,
        max_sequence_length=max_sequence_length, tensor_parallel_size=tensor_parallel_size,
        verbose=verbose, quantization=quantization, edge_builder_python=edge_builder_python,
    )
    if execution is not None:
        request = with_execution(request, execution)
    build_bundle(request, output)
    return 0
