# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LFM2's public build command; the Edge interpreter is an explicit input."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from tensorrt_model_connect.build import build as publish_bundle
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family, resolve_model


@dataclass(frozen=True)
class LFM2BuildRequest:
    """Family-owned native and Edge build inputs."""

    model_dir: Path
    output_path: Path
    task: str
    backend: str
    precision: str
    max_sequence_length: int | None
    quantization: str | None
    verbose: bool
    tensor_parallel_size: int
    edge_builder_python: Path | None
    edge_build_flow: str
    native_only: bool = False

    family: ClassVar[str] = "lfm2"
    mtp_seq_len: ClassVar[None] = None
    max_prefill_tokens: ClassVar[None] = None
    dynamic_kv_cache: ClassVar[bool] = False
    image_height: ClassVar[None] = None
    image_width: ClassVar[None] = None
    video_num_frames: ClassVar[None] = None
    graph_transform: ClassVar[None] = None
    max_batch_size: ClassVar[int] = 1
    context_parallel_size: ClassVar[int] = 1
    fp32_layers: ClassVar[tuple[int, ...]] = ()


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
    native_only: bool = False,
) -> int:
    """Resolve the checkpoint normally and pass the interpreter only to this owner."""
    if max_sequence_length is not None and max_sequence_length < 1:
        raise ValueError("max_sequence_length must be positive")
    if native_only and (edge_builder_python is not None or edge_build_flow != "checkpoint-direct"):
        raise ValueError("--native-only cannot be combined with Edge builder options")
    model_dir = resolve_model(model, revision)
    resolve_family(load_model_metadata(model_dir), "lfm2")
    publish_bundle(
        LFM2BuildRequest(
            model_dir=model_dir,
            output_path=output,
            task=task,
            backend=backend,
            precision=precision,
            max_sequence_length=max_sequence_length,
            quantization=quantization,
            verbose=verbose,
            tensor_parallel_size=tensor_parallel_size,
            edge_builder_python=edge_builder_python,
            edge_build_flow=edge_build_flow,
            native_only=native_only,
        )
    )
    return 0
