# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain build(request, writer) entrypoint for the Kandinsky ImageSR 2.0 family."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from .checkpoint import (
    MAX_DIT_CHUNKS,
    PipelineConfig,
    SafetensorsStore,
    expected_transformer_tensors,
    expected_vae_tensors,
    parse_pipeline_config,
)
from .graph import Graph
from .transformer_builder import DEFAULT_BLOCKS_PER_CHUNK, dit_chunk_ranges, populate_dit_chunk
from .vae_builder import populate_vae_decoder, populate_vae_encoder

SUPPORTED_TASK = "images_text_to_image_edit"
# "none" builds the BF16 checkpoint as stored; "fp8" quantizes the DiT projections at build
# time (quantization.py). The VAE stays BF16 in every build.
QUANTIZATIONS = ("none", "fp8")
MAX_SINGLE_PLAN_BYTES = 4 * (1 << 30)
MAX_TOTAL_SECTION_BYTES = 16 * (1 << 30)
PROVENANCE_RESERVE_BYTES = 1 << 20
MAX_FAMILY_SECTION_BYTES = MAX_TOTAL_SECTION_BYTES - PROVENANCE_RESERVE_BYTES


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _account_section_bytes(section_name: str, plan_bytes: int, total_bytes: int) -> int:
    if plan_bytes <= 0 or plan_bytes > MAX_SINGLE_PLAN_BYTES:
        raise RuntimeError(
            f"Serialized plan {section_name} size ({plan_bytes} bytes) exceeds 4 GiB limit"
        )
    new_total = total_bytes + plan_bytes
    if new_total > MAX_FAMILY_SECTION_BYTES:
        raise RuntimeError(
            f"Cumulative family section bytes ({new_total}) exceed "
            f"{MAX_FAMILY_SECTION_BYTES} byte limit (16 GiB minus 1 MiB provenance reserve)"
        )
    return new_total


class _BoundedSectionStream:
    def __init__(self, inner: Any, section_name: str, total_bytes: int) -> None:
        self._inner = inner
        self._section_name = section_name
        self._total_bytes = total_bytes
        self.written = 0

    def write(self, data: Any) -> int:
        chunk = memoryview(data)
        if chunk.nbytes == 0:
            return 0
        next_plan_bytes = self.written + chunk.nbytes
        _account_section_bytes(self._section_name, next_plan_bytes, self._total_bytes)
        written = self._inner.write(data)
        if written != chunk.nbytes:
            raise RuntimeError(
                f"Short write for section {self._section_name}: wrote {written} of {chunk.nbytes} bytes"
            )
        self.written = next_plan_bytes
        return chunk.nbytes


def build_runtime_config(cfg: PipelineConfig, num_dit_chunks: int) -> dict[str, Any]:
    default_factor = 4 if 4 in cfg.upscale_factors else max(cfg.upscale_factors)
    return {
        "tile_size": cfg.tile_size,
        "latent_size": cfg.transformer.baked_latent_size,
        "latent_channels": cfg.vae.latent_channels,
        "seq_len": cfg.transformer.seq_len,
        "model_dim": cfg.transformer.model_dim,
        "num_dit_chunks": num_dit_chunks,
        "default_overlap": cfg.overlap,
        "upscale_factors": list(cfg.upscale_factors),
        "default_upscale_factor": default_factor,
        "one_step_t_by_factor": {
            str(factor): float(t_val) for factor, t_val in sorted(cfg.one_step_t_by_factor.items())
        },
        "baked_timesteps": [float(t_val) for t_val in cfg.transformer.baked_timesteps],
    }


def build(request: Any, writer: Any) -> None:
    if request.backend != "trt":
        raise ValueError(f"kandinsky_imagesr supports only backend='trt', got {request.backend!r}")
    if request.task != SUPPORTED_TASK:
        raise ValueError(
            f"kandinsky_imagesr supports only task={SUPPORTED_TASK!r}, got {request.task!r}"
        )
    if request.precision != "bf16":
        raise NotImplementedError(
            f"kandinsky_imagesr supports only precision='bf16', got {request.precision!r}"
        )
    quantization = request.quantization or "none"
    if quantization not in QUANTIZATIONS:
        raise NotImplementedError(
            f"kandinsky_imagesr supports quantization none or fp8, not {quantization!r}"
        )
    if (
        not _is_strict_int(request.tensor_parallel_size)
        or request.tensor_parallel_size != 1
        or not _is_strict_int(request.context_parallel_size)
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("kandinsky_imagesr supports single-GPU builds only (TP=1, CP=1)")
    if not _is_strict_int(request.max_batch_size) or request.max_batch_size != 1:
        raise NotImplementedError(
            f"kandinsky_imagesr requires max_batch_size=1, got {request.max_batch_size!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky_imagesr does not support dynamic_kv_cache")
    if request.fp32_layers:
        raise NotImplementedError(
            "kandinsky_imagesr uses fixed architectural FP32 boundaries and rejects fp32_layers"
        )
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or (
            request.max_sequence_length is not None
            and (
                not _is_strict_int(request.max_sequence_length) or request.max_sequence_length != 1
            )
        )
    ):
        raise ValueError("kandinsky_imagesr does not support the requested non-image build options")

    model_dir = Path(request.model_dir)
    cfg = parse_pipeline_config(model_dir)

    for dim_name, dim_val in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
    ):
        if dim_val is not None:
            if not _is_strict_int(dim_val):
                raise ValueError(f"kandinsky_imagesr requires integer {dim_name}; got {dim_val!r}")
            if dim_val != cfg.tile_size:
                raise ValueError(
                    f"kandinsky_imagesr uses a fixed baked tile size of {cfg.tile_size}; "
                    f"got {dim_name}={dim_val}"
                )

    chunks = dit_chunk_ranges(cfg.transformer.num_visual_blocks, DEFAULT_BLOCKS_PER_CHUNK)
    if len(chunks) > MAX_DIT_CHUNKS:
        raise ValueError(f"DiT chunk count {len(chunks)} exceeds runtime limit {MAX_DIT_CHUNKS}")

    import tensorrt as trt

    vae_store = SafetensorsStore(model_dir / "vae", expected_vae_tensors(cfg.vae))
    dit_store = SafetensorsStore(
        model_dir / "transformer", expected_transformer_tensors(cfg.transformer)
    )
    quantized = None
    if quantization != "none":
        from .quantization import quantized_projections

        # Refuses a quantized checkpoint and checkpoints without packaged scales before any build.
        quantized = quantized_projections(quantization, cfg.transformer, dit_store)
    runtime_doc = build_runtime_config(cfg, len(chunks))
    runtime_bytes = json.dumps(runtime_doc, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )

    writer.set_header(family="kandinsky_imagesr", task=request.task, backend=request.backend)
    writer.add_bytes("runtime.json", runtime_bytes)

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    total_bytes = len(runtime_bytes)

    def emit_plan(section_name: str, store: SafetensorsStore, populate_fn, quantized=None) -> None:
        nonlocal total_bytes
        t0 = time.monotonic()
        graph = Graph(store, logger, workspace_bytes=4 << 30, opt_level=3, quantized=quantized)
        populate_fn(graph)
        t_pop = time.monotonic()
        with writer.open_section(section_name) as stream:
            bounded = _BoundedSectionStream(stream, section_name, total_bytes)
            plan_bytes = graph.save(bounded)
        t_save = time.monotonic()
        total_bytes = _account_section_bytes(section_name, plan_bytes, total_bytes)
        print(
            f"[kandinsky_imagesr] built {section_name}: "
            f"populate={t_pop - t0:.1f}s build+write={t_save - t_pop:.1f}s "
            f"size={plan_bytes / (1 << 20):.1f}MiB",
            flush=True,
        )
        del graph
        gc.collect()

    emit_plan("vae_encoder.plan", vae_store, lambda g: populate_vae_encoder(g, cfg))
    for idx, (start_block, end_block) in enumerate(chunks):
        is_first = idx == 0
        is_last = idx == len(chunks) - 1
        emit_plan(
            f"dit_chunk_{idx}.plan",
            dit_store,
            lambda g, s=start_block, e=end_block, first=is_first, last=is_last: populate_dit_chunk(
                g, cfg, start_block=s, end_block=e, is_first=first, is_last=last
            ),
            quantized,
        )
    emit_plan("vae_decoder.plan", vae_store, lambda g: populate_vae_decoder(g, cfg))
