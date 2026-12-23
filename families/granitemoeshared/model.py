# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the isolated GraniteMoEShared TensorRT text-continuation bundle."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import tensorrt as trt

from .checkpoint import STORAGE, GraniteMoeSharedWeights, quantized_tensors
from .config import GraniteMoeSharedConfig, load_config, read_object
from .graph import add_profiles, define_network
from .tokenizer_contract import validate_tokenizer


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


DEFAULT_MAX_SEQUENCE_LENGTH = 4096


def _log(message: str) -> None:
    print(f"[trtmc build] granitemoeshared: {message}", file=sys.stderr, flush=True)


def _build_plan(
    cfg: GraniteMoeSharedConfig,
    weights: GraniteMoeSharedWeights,
    max_cache: int,
    verbose: bool,
    quant=None,
) -> tuple[trt.IHostMemory, int]:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)
    graph = define_network(network, cfg, weights, max_cache, quant)
    chunk = add_profiles(builder, config, max_cache)
    plan = builder.build_serialized_network(network, config)
    del graph, network, config, builder
    if plan is None:
        raise RuntimeError("TensorRT failed to build the GraniteMoeShared engine")
    return plan, chunk


def _eos_token_ids(model_dir: Path, cfg: GraniteMoeSharedConfig) -> list[int]:
    path = model_dir / "generation_config.json"
    if not path.is_file():
        return [cfg.eos_token_id]
    generation = read_object(path)
    value = generation.get("eos_token_id", [cfg.eos_token_id])
    values = value if isinstance(value, list) else [value]
    if not values or any(type(v) is not int or not 0 <= v < cfg.vocab_size for v in values):
        raise ValueError(f"generation_config.json has an invalid eos_token_id: {value!r}")
    if len(set(values)) != len(values):
        raise ValueError("generation_config.json repeats an EOS token id")
    return values


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one GraniteMoeShared text-continuation bundle."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("granitemoeshared does not support dynamic_kv_cache")
    if request.image_height is not None or request.image_width is not None:
        raise NotImplementedError(
            "granitemoeshared is a text-only family; image sizes do not apply"
        )
    if request.video_num_frames is not None:
        raise NotImplementedError("granitemoeshared does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("granitemoeshared supports only max_batch_size=1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError(
            "granitemoeshared builds one single-GPU engine (tensor_parallel_size=1)"
        )
    if request.context_parallel_size != 1:
        raise ValueError("granitemoeshared does not support context parallelism")
    if request.task != "text_continuation":
        raise ValueError("granitemoeshared supports only task=text_continuation")
    if request.backend != "trt":
        raise ValueError("granitemoeshared supports only the trt backend")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"granitemoeshared quantization must be none or fp8, not {quantization!r}")
    if request.fp32_layers:
        raise NotImplementedError(
            "granitemoeshared does not expose mixed-precision layer selection"
        )
    if request.mtp_seq_len is not None:
        raise NotImplementedError("granitemoeshared does not support MTP speculative decoding")
    precision = str(request.precision).lower()
    if precision not in STORAGE:
        raise ValueError("granitemoeshared precision must be bf16 (default) or fp32")
    if quantization != "none" and precision != "bf16":
        raise ValueError("granitemoeshared FP8 quantization requires bf16 precision")
    if request.graph_transform is not None:
        raise ValueError("granitemoeshared does not support graph transforms")

    model_dir = Path(request.model_dir)
    cfg = load_config(model_dir)
    max_cache = request.max_sequence_length
    if max_cache is None:
        max_cache = min(cfg.max_position_embeddings, DEFAULT_MAX_SEQUENCE_LENGTH)
    if type(max_cache) is not int or not 1 <= max_cache <= cfg.max_position_embeddings:
        raise ValueError(
            "granitemoeshared max_sequence_length exceeds the checkpoint's context capacity"
        )
    tokenizer = validate_tokenizer(model_dir / "tokenizer.json", cfg.vocab_size)
    eos_token_ids = _eos_token_ids(model_dir, cfg)

    if quantization != "none":
        quantized = quantized_tensors(model_dir)
        if quantized:
            raise ValueError(
                "granitemoeshared checkpoint is already quantized; FP8 self-quantization needs "
                f"the original checkpoint (found {quantized[0]})"
            )
    started = time.monotonic()
    weights = GraniteMoeSharedWeights(model_dir, cfg, STORAGE[precision])
    _log(
        f"loaded {weights.nbytes() / 2**30:.2f} GiB of {precision} weights "
        f"in {time.monotonic() - started:.0f} s"
    )
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(cfg, weights.tensors["final_norm"], quantization)
    started = time.monotonic()
    plan, chunk = _build_plan(cfg, weights, max_cache, bool(request.verbose), quant)
    weights.release()
    _log(f"built a {plan.nbytes / 2**30:.2f} GiB engine in {time.monotonic() - started:.0f} s")

    writer.set_header(family="granitemoeshared", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        section.write(plan)
    del plan
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": cfg.vocab_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "eos_token_ids": eos_token_ids,
            "max_cache_length": max_cache,
            "prefill_chunk_rows": chunk,
            "precision": precision,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
