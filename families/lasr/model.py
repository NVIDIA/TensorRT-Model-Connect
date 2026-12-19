# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one LASR CTC bundle: encoder engine, runtime geometry and CTC vocabulary."""

from __future__ import annotations

import sys
from pathlib import Path

import tensorrt as trt

from . import config as config_module
from .checkpoint import Checkpoint
from .encoder import build_network
from .graph import Graph
from .vocabulary import read_pieces, read_vocabulary

_SUPPORTED_TASKS = ("speech_transcription",)
_PRECISIONS = {"fp32": trt.float32, "bf16": trt.bfloat16}


def build_engine(ckpt: Checkpoint, cfg: config_module.LasrConfig, limits: dict[str, int],
                 precision: str, verbose: bool = False) -> bytes:
    """Build and serialize one strongly typed LASR encoder engine."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, _PRECISIONS[precision])
    build_network(graph, ckpt, cfg, limits["max_samples"], limits["max_output_frames"])
    profile = builder.create_optimization_profile()
    profile.set_shape("waveform", (limits["min_samples"],), (limits["opt_samples"],), (limits["max_samples"],))
    builder_config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, builder_config)
    del graph
    if plan is None:
        raise RuntimeError("lasr encoder engine build failed")
    return plan


def build(request, writer) -> None:
    """Build one LASR CTC bundle for ``speech_transcription``."""
    if request.task not in _SUPPORTED_TASKS:
        raise ValueError("lasr supports only task=" + ", ".join(_SUPPORTED_TASKS))
    if request.backend != "trt":
        raise ValueError("lasr supports only backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lasr does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lasr does not support max_prefill_tokens")
    if request.max_batch_size != 1:
        raise NotImplementedError("lasr transcribes one clip per request (max_batch_size=1)")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("lasr does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("lasr does not support context parallelism")
    if request.video_num_frames is not None:
        raise NotImplementedError("lasr does not support video_num_frames")
    if request.image_height is not None or request.image_width is not None:
        raise NotImplementedError("lasr takes audio, not image dimensions")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("lasr does not support quantization")
    if request.fp32_layers:
        raise NotImplementedError("lasr does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("lasr does not support MTP speculative decoding")
    precision = str(request.precision).lower()
    if precision not in _PRECISIONS:
        raise NotImplementedError(f"lasr builds {' or '.join(_PRECISIONS)}, not {precision}")

    model_dir = Path(request.model_dir)
    pieces = read_pieces(model_dir)
    cfg = config_module.resolve(model_dir, pieces)
    limits = config_module.sample_limits(cfg, request.max_sequence_length)
    vocabulary = read_vocabulary(model_dir, cfg.vocab_size, cfg.blank_id)
    verbose = bool(request.verbose)

    writer.set_header(family="lasr", task=request.task, backend=request.backend)
    with Checkpoint(model_dir, cfg) as ckpt:
        if verbose:
            print(f"[lasr] building the {precision} encoder engine", file=sys.stderr)
        plan = build_engine(ckpt, cfg, limits, precision, verbose)
    with writer.open_section("encoder.plan") as section:
        section.write(memoryview(plan))
    del plan
    fe = cfg.front_end
    enc = cfg.encoder
    writer.add_json("runtime.json", {
        "precision": precision,
        "sample_rate": fe.sample_rate,
        "win_length": fe.win_length,
        "hop_length": fe.hop_length,
        "subsampling_conv_kernel_size": enc.subsampling_conv_kernel_size,
        "subsampling_conv_stride": enc.subsampling_conv_stride,
        "min_samples": limits["min_samples"],
        "max_samples": limits["max_samples"],
        "vocab_size": cfg.vocab_size,
    })
    writer.add_json("vocabulary.json", vocabulary.to_json())
