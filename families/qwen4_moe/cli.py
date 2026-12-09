# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned Qwen4 command and optional isolated Edge builder interpreter."""

from dataclasses import dataclass
from pathlib import Path

from tensorrt_model_connect.build import select_backend
from tensorrt_model_connect.bundle_writer import BundleWriter
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family, resolve_model


@dataclass(frozen=True)
class Qwen4BuildRequest:
    """Only the controls exposed by the Qwen4 family CLI."""

    model_dir: Path
    output_path: Path
    family: str
    task: str
    precision: str
    backend: str
    quantization: str | None
    max_sequence_length: int | None
    mtp_seq_len: int | None
    verbose: bool
    edge_builder: str = "checkpoint"
    edge_builder_python: Path | None = None
    draft_dir: Path | None = None
    spec_draft_top_k: int | None = None
    spec_verify_tokens: int | None = None


def build_model(request: Qwen4BuildRequest) -> None:
    select_backend(request.backend)
    from .model import build as write_model

    writer = BundleWriter(request.output_path)
    try:
        writer.record_build(request)
        write_model(request, writer)
        writer.finish()
    except BaseException:
        writer.abort()
        raise


def build(
    *,
    model,
    output,
    task="images_text_to_text",
    precision="bf16",
    backend="trt",
    quantization=None,
    revision=None,
    max_sequence_length=None,
    verbose=False,
    edge_builder="checkpoint",
    edge_builder_python=None,
    mtp_seq_len=None,
    execution_variant=None,
    companion=(),
    spec_draft_top_k=None,
    spec_verify_tokens=None,
):
    draft = None
    if execution_variant is not None or companion:
        if (
            execution_variant != "dflash"
            or mtp_seq_len is not None
            or len(companion) != 1
            or not companion[0].startswith("draft=")
            or not companion[0][6:]
        ):
            raise ValueError(
                "Qwen4-MoE DFlash2 requires --execution-variant dflash and one --companion draft=LOCAL_DIR"
            )
        draft = Path(companion[0][6:]).expanduser().resolve(strict=True)
        if not draft.is_dir():
            raise ValueError("Qwen4-MoE draft checkpoint must be a directory")
    local = resolve_model(model, revision)
    resolve_family(load_model_metadata(local), "qwen4_moe")
    build_model(
        Qwen4BuildRequest(
            model_dir=local,
            output_path=output,
            family="qwen4_moe",
            task=task,
            precision=precision,
            backend=backend,
            quantization=quantization,
            max_sequence_length=max_sequence_length,
            mtp_seq_len=mtp_seq_len,
            draft_dir=draft,
            spec_draft_top_k=spec_draft_top_k,
            spec_verify_tokens=spec_verify_tokens,
            verbose=verbose,
            edge_builder=edge_builder,
            edge_builder_python=edge_builder_python,
        )
    )
    return 0
