# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Music Flamingo build command and typed family inputs."""

from dataclasses import dataclass
from pathlib import Path

from tensorrt_model_connect.build import select_backend
from tensorrt_model_connect.bundle_writer import BundleWriter
from tensorrt_model_connect.model_support import resolve_model

# ``fp8`` quantizes the language decoder while it is built (see ``quantization.py``).
QUANTIZATIONS = ("none", "fp8")


@dataclass(frozen=True)
class BuildRequest:
    model_dir: Path
    max_sequence_length: int | None = None
    verbose: bool = False
    task: str = "audio_text_to_text"
    backend: str = "trt"
    precision: str = "bf16"
    quantization: str = "none"

    def __post_init__(self) -> None:
        if self.task != "audio_text_to_text" or self.backend != "trt" or self.precision != "bf16":
            raise ValueError("Music Flamingo requires the audio_text_to_text task, TensorRT, and BF16")
        if self.quantization not in QUANTIZATIONS:
            raise ValueError(f"Music Flamingo quantization must be one of {QUANTIZATIONS}, not {self.quantization!r}")
        if self.max_sequence_length is not None and (
            type(self.max_sequence_length) is not int or self.max_sequence_length < 1
        ):
            raise ValueError("max_sequence_length must be a positive integer")
        if type(self.verbose) is not bool:
            raise ValueError("verbose must be a boolean")


def coerce_request(request: object) -> BuildRequest:
    if isinstance(request, BuildRequest):
        return request
    unsupported = {
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "fp32_layers": (),
        "dynamic_kv_cache": False,
        "graph_transform": None,
        "mtp_seq_len": None,
    }
    rejected = {name for name, default in unsupported.items() if getattr(request, name, default) != default}
    fields = BuildRequest.__dataclass_fields__
    compatibility_fields = {*unsupported, "family", "output_path"}
    rejected |= set(vars(request)) - fields.keys() - compatibility_fields
    if rejected:
        raise NotImplementedError(f"Music Flamingo does not support: {', '.join(sorted(rejected))}")
    values = {name: getattr(request, name) for name in fields if hasattr(request, name)}
    if values.get("quantization") is None:
        values["quantization"] = "none"
    return BuildRequest(**values)


def build(
    *, model: str, output: Path, revision: str | None = None, max_sequence_length: int | None = None,
    quantization: str | None = None,
) -> int:
    from .model import build as build_model

    request = BuildRequest(resolve_model(model, revision), max_sequence_length,
                           quantization=quantization or "none")
    select_backend(request.backend)
    writer = BundleWriter(output)
    writer.record_build(request)
    try:
        build_model(request, writer)
        writer.finish()
    except BaseException:
        writer.abort()
        raise
    return 0
