# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain build(request, writer) entrypoint for the Kandinsky ImageSR 2.0 family."""

from __future__ import annotations

import gc
import json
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
MAX_SINGLE_PLAN_BYTES = 4 * (1 << 30)
MAX_TOTAL_SECTION_BYTES = 16 * (1 << 30)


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
    if request.precision.lower() != "bf16":
        raise NotImplementedError(
            f"kandinsky_imagesr supports only precision='bf16', got {request.precision!r}"
        )
    if request.quantization not in (None, "none"):
        raise NotImplementedError(
            f"kandinsky_imagesr does not support quantization={request.quantization!r}"
        )
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError("kandinsky_imagesr supports single-GPU builds only (TP=1, CP=1)")
    if request.max_batch_size != 1:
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
        or request.max_sequence_length not in (None, 1)
    ):
        raise ValueError("kandinsky_imagesr does not support the requested non-image build options")

    model_dir = Path(request.model_dir)
    cfg = parse_pipeline_config(model_dir)

    if request.image_height is not None and request.image_height != cfg.tile_size:
        raise ValueError(
            f"kandinsky_imagesr uses a fixed baked tile size of {cfg.tile_size}; "
            f"got image_height={request.image_height}"
        )
    if request.image_width is not None and request.image_width != cfg.tile_size:
        raise ValueError(
            f"kandinsky_imagesr uses a fixed baked tile size of {cfg.tile_size}; "
            f"got image_width={request.image_width}"
        )

    chunks = dit_chunk_ranges(cfg.transformer.num_visual_blocks, DEFAULT_BLOCKS_PER_CHUNK)
    if len(chunks) > MAX_DIT_CHUNKS:
        raise ValueError(f"DiT chunk count {len(chunks)} exceeds runtime limit {MAX_DIT_CHUNKS}")

    import tensorrt as trt

    vae_store = SafetensorsStore(model_dir / "vae", expected_vae_tensors(cfg.vae))
    dit_store = SafetensorsStore(
        model_dir / "transformer", expected_transformer_tensors(cfg.transformer)
    )
    runtime_doc = build_runtime_config(cfg, len(chunks))
    runtime_bytes = json.dumps(runtime_doc, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )

    writer.set_header(family="kandinsky_imagesr", task=request.task, backend=request.backend)
    writer.add_bytes("runtime.json", runtime_bytes)

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    total_bytes = len(runtime_bytes)

    def emit_plan(section_name: str, store: SafetensorsStore, populate_fn) -> None:
        nonlocal total_bytes
        graph = Graph(store, logger, workspace_bytes=4 << 30, opt_level=3)
        populate_fn(graph)
        with writer.open_section(section_name) as stream:
            plan_bytes = graph.save(stream)
        if plan_bytes <= 0 or plan_bytes > MAX_SINGLE_PLAN_BYTES:
            raise RuntimeError(
                f"Serialized plan {section_name} size ({plan_bytes} bytes) exceeds 4 GiB limit"
            )
        total_bytes += plan_bytes
        if total_bytes > MAX_TOTAL_SECTION_BYTES:
            raise RuntimeError(
                f"Cumulative bundle bytes ({total_bytes}) exceed 16 GiB runtime limit"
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
        )
    emit_plan("vae_decoder.plan", vae_store, lambda g: populate_vae_decoder(g, cfg))
