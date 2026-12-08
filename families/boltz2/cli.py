# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boltz-2 owns its build and request-preparation command contracts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from tensorrt_model_connect.build import select_backend
from tensorrt_model_connect.bundle_writer import BundleWriter
from tensorrt_model_connect.graph_transform import GraphTransform, graph_transform
from tensorrt_model_connect.model_support import resolve_model


DIFFUSION_TOKEN_PRECISIONS = frozenset({"fp16", "bf16", "fp32"})


@dataclass(frozen=True)
class BuildRequest:
    model_dir: Path
    task: str = "structure_prediction"
    precision: str = "bf16"
    backend: str = "trt"
    max_sequence_length: int | None = 117
    verbose: bool = False
    # Compute dtype of the diffusion token-transformer projections. Upstream
    # Boltz-2 runs the whole score model in fp32; "fp16" (default) and "bf16"
    # cast only these matmuls (state, norms and attention stay fp32).
    diffusion_token_precision: str = "fp16"

    def __post_init__(self) -> None:
        if self.backend != "trt":
            raise NotImplementedError("boltz2 supports only the TensorRT backend")
        if self.task != "structure_prediction":
            raise ValueError("boltz2 supports only task=structure_prediction")
        if self.precision != "bf16":
            raise ValueError("boltz2 supports only bf16 precision")
        if self.max_sequence_length not in {None, 117}:
            raise NotImplementedError("boltz2 max_sequence_length must match the 117-token profile")
        if self.diffusion_token_precision not in DIFFUSION_TOKEN_PRECISIONS:
            raise ValueError(
                "boltz2 diffusion_token_precision must be one of "
                f"{sorted(DIFFUSION_TOKEN_PRECISIONS)}"
            )


def coerce_request(request: object) -> BuildRequest:
    """Reject legacy options that cannot affect the bounded Boltz-2 build."""
    if isinstance(request, BuildRequest):
        return request
    for name, default in (("max_batch_size", 1), ("tensor_parallel_size", 1),
                          ("context_parallel_size", 1), ("dynamic_kv_cache", False),
                          ("image_height", None), ("image_width", None), ("video_num_frames", None),
                          ("mtp_seq_len", None), ("max_prefill_tokens", None)):
        if getattr(request, name, default) != default:
            raise NotImplementedError(f"boltz2 does not support {name}")
    if getattr(request, "quantization", None) not in {None, "none"} or getattr(request, "fp32_layers", ()):
        raise NotImplementedError("boltz2 does not support quantization or fp32 layer overrides")
    fields = BuildRequest.__dataclass_fields__
    legacy = {"family", "output_path", "graph_transform", "max_batch_size", "tensor_parallel_size",
              "context_parallel_size", "dynamic_kv_cache", "image_height", "image_width",
              "video_num_frames", "quantization", "fp32_layers", "mtp_seq_len",
              "max_prefill_tokens"}
    if unknown := set(vars(request)) - set(fields) - legacy:
        raise ValueError(f"unknown Boltz-2 build inputs: {sorted(unknown)}")
    return BuildRequest(**{name: getattr(request, name) for name in fields if hasattr(request, name)})


def build_bundle(request: BuildRequest, output: Path, *, transform: GraphTransform | None = None) -> None:
    select_backend(request.backend)
    from .model import build as build_model

    writer = BundleWriter(output)
    writer.record_build(request)
    try:
        with graph_transform(transform):
            build_model(request, writer)
        writer.finish()
    except BaseException:
        writer.abort()
        raise


def build(*, model: str, output: Path, revision: str | None = None,
          task: str = "structure_prediction", precision: str = "bf16", backend: str = "trt",
          max_sequence_length: int | None = 117, verbose: bool = False,
          diffusion_token_precision: str = "fp16") -> int:
    request = BuildRequest(resolve_model(model, revision), task, precision, backend,
                           max_sequence_length, verbose, diffusion_token_precision)
    build_bundle(request, output)
    return 0


def prepare_structure(*, model: str, input: Path, output: Path,
                      revision: str | None = None, cache_dir: Path | None = None,
                      sampling_steps: int = 200, diffusion_samples: int = 1,
                      seed: int = 42, affinity_sampling_steps: int = 200,
                      affinity_diffusion_samples: int = 5) -> int:
    from .request_preparation import prepare_structure_request

    result = prepare_structure_request(
        resolve_model(model, revision), input, output, cache_dir=cache_dir,
        sampling_steps=sampling_steps, diffusion_samples=diffusion_samples, seed=seed,
        affinity_sampling_steps=affinity_sampling_steps,
        affinity_diffusion_samples=affinity_diffusion_samples,
    )
    print(json.dumps(result, sort_keys=True))
    return 0
