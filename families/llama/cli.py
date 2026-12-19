# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""llama-owned build command and typed inputs; importing this module is CPU-only."""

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
    task: str = "text_generation", precision: str | None = None, backend: str = "trt",
    max_sequence_length: int | None = None, tensor_parallel_size: int = 1,
    verbose: bool = False,
    fp32_layers: list[int] | tuple[int, ...] = (),
    quantization: str | None = None,
    dynamic_kv_cache: bool = False,
    execution_variant: str | None = None, companion: list[str] | tuple[str, ...] = (),
    edge_builder_python: Path | None = None,
) -> int:
    """Run the declared owner command; help never imports this handler."""
    execution = execution_inputs(execution_variant, companion)
    model_dir = resolve_model(model, revision)
    _, support = resolve_family(load_model_metadata(model_dir), "llama")
    if precision is None:
        precision = "fp16" if execution is not None else support.default_precision
    request = BuildRequest(
        model_dir=model_dir, output_path=output, family="llama",
        task=task, precision=precision, backend=backend,
        max_sequence_length=max_sequence_length, tensor_parallel_size=tensor_parallel_size,
        verbose=verbose,
        fp32_layers=tuple(fp32_layers),
        quantization=quantization,
        dynamic_kv_cache=dynamic_kv_cache,
    )
    if execution is not None or edge_builder_python is not None:
        request = with_execution(request, execution, edge_builder_python=edge_builder_python)
    build_bundle(request, output)
    return 0
