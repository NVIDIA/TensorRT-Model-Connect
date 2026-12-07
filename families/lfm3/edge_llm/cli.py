# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LFM3's public build command; the Edge interpreter is an explicit input."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tensorrt_model_connect.build import BuildRequest, build as publish_bundle
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family, resolve_model


@dataclass(frozen=True)
class LFM3BuildRequest(BuildRequest):
    """Keep the optional builder interpreter on the family request."""

    edge_builder_python: Path | None = None
    edge_build_flow: str = "checkpoint-direct"


def build(
    *,
    model: str,
    output: Path,
    revision: str | None = None,
    task: str = "text_generation",
    precision: str = "fp16",
    backend: str = "trt",
    max_sequence_length: int | None = None,
    quantization: str | None = None,
    verbose: bool = False,
    tensor_parallel_size: int = 1,
    edge_builder_python: Path | None = None,
    edge_build_flow: str = "checkpoint-direct",
) -> int:
    """Resolve the checkpoint normally and pass the interpreter only to this owner."""
    if max_sequence_length is not None and max_sequence_length < 1:
        raise ValueError("max_sequence_length must be positive")
    model_dir = resolve_model(model, revision)
    resolve_family(load_model_metadata(model_dir), "lfm3")
    publish_bundle(
        LFM3BuildRequest(
            model_dir=model_dir,
            output_path=output,
            family="lfm3",
            task=task,
            backend=backend,
            precision=precision,
            max_sequence_length=max_sequence_length,
            quantization=quantization,
            verbose=verbose,
            tensor_parallel_size=tensor_parallel_size,
            edge_builder_python=edge_builder_python,
            edge_build_flow=edge_build_flow,
        )
    )
    return 0
