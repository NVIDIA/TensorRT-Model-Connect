# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Granite 4.0 Hybrid TensorRT text-continuation bundle."""

from pathlib import Path
from typing import TYPE_CHECKING

import tensorrt as trt

from .checkpoint import load_weights
from .config import HybridConfig, load_config, read_object
from .graph import define_network
from .tokenizer_contract import load_tokenizer


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _stop_ids(model_dir: Path, cfg: HybridConfig) -> list[int]:
    file = model_dir / "generation_config.json"
    default = cfg.eos_token_id
    value = read_object(file).get("eos_token_id", default) if file.is_file() else default
    values = value if isinstance(value, list) else [value]
    if not values or any(type(v) is not int or not 0 <= v < cfg.vocab_size for v in values):
        raise ValueError("generation_config.json requires valid EOS token IDs")
    if len(set(values)) != len(values):
        raise ValueError("generation_config.json repeats an EOS token ID")
    return values


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Granite 4.0 Hybrid requires text_continuation and the trt backend")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Granite 4.0 Hybrid supports batch one on a single GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("granitemoehybrid does not support dynamic_kv_cache")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Granite 4.0 Hybrid does not support the requested build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("granitemoehybrid does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if precision not in ("bf16", "fp32"):
        raise ValueError("Granite 4.0 Hybrid supports only bf16 and fp32")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(
            f"Granite 4.0 Hybrid quantization must be none or fp8, not {quantization!r}"
        )
    if quantization == "fp8" and precision != "bf16":
        raise ValueError("Granite 4.0 Hybrid FP8 quantization requires precision bf16")

    model_dir = Path(request.model_dir)
    cfg = load_config(model_dir)
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(cfg.max_position_embeddings, 4096)
    if type(capacity) is not int or not 2 <= capacity <= cfg.max_position_embeddings:
        raise ValueError("max_sequence_length is outside the checkpoint's supported context")
    stop_ids = _stop_ids(model_dir, cfg)
    tokenizer = load_tokenizer(model_dir / "tokenizer.json", cfg)
    weights = load_weights(model_dir, cfg)
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import decoder_quantization

        quant_ctx = decoder_quantization(cfg, weights["model.norm.weight"], quantization)

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure(options)
    graph = define_network(network, cfg, weights, capacity, precision, quant_ctx)
    plan = builder.build_serialized_network(network, options)
    del graph
    if plan is None:
        raise RuntimeError("TensorRT failed to build the Granite 4.0 Hybrid engine")

    writer.set_header(family="granitemoehybrid", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        section.write(plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "precision": precision,
            "max_sequence_length": capacity,
            "vocab_size": cfg.vocab_size,
            "eos_token_ids": stop_ids,
            "kv_width": cfg.kv_width,
            "conv_width": cfg.conv_width,
            "conv_taps": cfg.mamba_d_conv,
            "ssm_shape": [cfg.mamba_n_heads, cfg.mamba_d_head, cfg.mamba_d_state],
            "layer_types": list(cfg.layer_types),
        },
    )
