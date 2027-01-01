# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d1 owns its build arguments and its decision command."""

from dataclasses import dataclass
from pathlib import Path

# The quantization choices; the vocabulary lives in quantization.py (TensorRT-free here).
QUANTIZATIONS = ("none", "fp8")
MIN_SEQUENCE_LENGTH = 256
DEFAULT_SEQUENCE_LENGTH = 8192
# The checkpoint's context length.
MAX_SEQUENCE_LENGTH = 32768

_UNSUPPORTED_SHARED_DEFAULTS = (
    ("image_height", None),
    ("image_width", None),
    ("video_num_frames", None),
    ("max_batch_size", 1),
    ("tensor_parallel_size", 1),
    ("context_parallel_size", 1),
    ("fp32_layers", ()),
    ("dynamic_kv_cache", False),
    ("mtp_seq_len", None),
)


@dataclass(frozen=True)
class BuildRequest:
    model_dir: Path
    task: str = "structured_decision"
    precision: str = "bf16"
    backend: str = "trt"
    max_sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    quantization: str = "none"
    verbose: bool = False

    def __post_init__(self):
        if self.task != "structured_decision" or self.precision != "bf16" or self.backend != "trt":
            raise ValueError("d1 requires structured_decision, bf16 and the trt backend")
        if (
            type(self.max_sequence_length) is not int
            or not MIN_SEQUENCE_LENGTH <= self.max_sequence_length <= MAX_SEQUENCE_LENGTH
        ):
            raise ValueError(
                f"max_sequence_length must be an integer from {MIN_SEQUENCE_LENGTH} "
                f"to {MAX_SEQUENCE_LENGTH}"
            )
        if self.quantization not in QUANTIZATIONS:
            raise ValueError(f"quantization must be one of {', '.join(QUANTIZATIONS)}")
        if type(self.verbose) is not bool:
            raise ValueError("verbose must be a boolean")


def normalize_build_request(request) -> BuildRequest:
    if isinstance(request, BuildRequest):
        return request
    fields = BuildRequest.__dataclass_fields__
    if not hasattr(request, "__dict__") or not all(hasattr(request, name) for name in fields):
        raise TypeError("d1 requires a BuildRequest")
    family = getattr(request, "family", "d1")
    if family != "d1":
        raise ValueError(f"d1 builder cannot build family {family!r}")
    for name, default in _UNSUPPORTED_SHARED_DEFAULTS:
        value = getattr(request, name, default)
        if value != default:
            raise ValueError(f"d1 does not support {name}={value!r}")
    ignored = {"family", "output_path", "graph_transform", *(name for name, _ in _UNSUPPORTED_SHARED_DEFAULTS)}
    if unknown := vars(request).keys() - fields.keys() - ignored:
        raise ValueError(f"unknown d1 build inputs: {sorted(unknown)}")
    max_sequence_length = (
        DEFAULT_SEQUENCE_LENGTH
        if request.max_sequence_length is None
        else request.max_sequence_length
    )
    quantization = getattr(request, "quantization", None)
    return BuildRequest(
        model_dir=request.model_dir,
        task=request.task,
        precision=request.precision,
        backend=request.backend,
        max_sequence_length=max_sequence_length,
        quantization="none" if quantization is None else quantization,
        verbose=request.verbose,
    )


def build_bundle(request: BuildRequest, output: Path, *, transform=None):
    from tensorrt_model_connect.build import select_backend
    from tensorrt_model_connect.bundle_writer import BundleWriter
    from tensorrt_model_connect.graph_transform import graph_transform
    from .model import build as build_model

    request_transform = getattr(request, "graph_transform", None)
    if request_transform is not None and transform is not None:
        raise ValueError("specify graph_transform on the request or as transform=, not both")
    active_transform = transform if transform is not None else request_transform
    if active_transform is not None and not callable(active_transform):
        raise ValueError("graph_transform must be callable when provided")
    normalized = normalize_build_request(request)
    select_backend(normalized.backend)
    writer = BundleWriter(output)
    writer.record_build(normalized)
    try:
        with graph_transform(active_transform):
            build_model(normalized, writer)
        writer.finish()
    except BaseException:
        writer.abort()
        raise


def build(
    *,
    model: str,
    output: Path,
    revision: str | None = None,
    max_sequence_length: int = 8192,
    quantization: str = "none",
    verbose: bool = False,
):
    from tensorrt_model_connect.model_support import resolve_model

    build_bundle(
        BuildRequest(
            resolve_model(model, revision),
            max_sequence_length=max_sequence_length,
            quantization=quantization,
            verbose=verbose,
        ),
        output,
    )
    return 0
