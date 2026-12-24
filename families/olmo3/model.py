# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU Olmo 3 text continuation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt

from .checkpoint import BF16, load_weights, quantized_tensors
from .config import ModelConfig, read_json
from .graph import add_profiles, define_network
from .tokenizer import validated_tokenizer


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_STORAGE = {"bf16": BF16, "fp32": np.dtype(np.float32)}
_DEFAULT_CONTEXT = 4096
_CHAT_FRAMING = (
    "You are a helpful function-calling AI assistant.",
    "You do not currently have access to any functions. <functions></functions><|im_end|>",
    "'<|im_start|>system\n' + message['content']",
    "'<|im_start|>user\n' + message['content'] + '<|im_end|>\n'",
    "loop.last and add_generation_prompt",
    "'<|im_start|>assistant\n'",
)


def _chat_template(directory: Path) -> str | None:
    path = directory / "chat_template.jinja"
    if not path.is_file():
        return None
    template = path.read_text(encoding="utf-8")
    return "olmo3" if all(fragment in template for fragment in _CHAT_FRAMING) else None


def _eos_ids(directory: Path, cfg: ModelConfig) -> list[int]:
    path = directory / "generation_config.json"
    settings = read_json(path) if path.is_file() else {}
    value = settings.get("eos_token_id", cfg.eos_token_id)
    ids = value if isinstance(value, list) else [value]
    if not ids or any(type(token) is not int or not 0 <= token < cfg.vocab_size for token in ids):
        raise ValueError("Olmo 3 generation_config.json has invalid EOS token IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Olmo 3 generation_config.json repeats an EOS token ID")
    return ids


def _build_plan(
    cfg: ModelConfig, weights: dict[str, np.ndarray], max_cache: int, verbose: bool, quant=None
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)
    graph = define_network(network, cfg, weights, max_cache, quant)
    chunk = add_profiles(builder, config, max_cache)
    plan = builder.build_serialized_network(network, config)
    del graph
    if plan is None:
        raise RuntimeError("TensorRT failed to build the Olmo 3 engine")
    return plan, chunk


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Olmo 3 requires text_continuation with the trt backend")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Olmo 3 supports batch size one and single-GPU execution")
    if request.precision not in _STORAGE:
        raise ValueError("Olmo 3 precision must be bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("olmo3 does not support dynamic_kv_cache")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise ValueError("Olmo 3 does not support FP32 layer selection or MTP")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("olmo3 does not support max_prefill_tokens")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"Olmo 3 quantization must be none or fp8, not {quantization!r}")
    if quantization != "none" and request.precision != "bf16":
        raise ValueError("Olmo 3 FP8 quantization requires bf16 precision")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames)):
        raise ValueError("Olmo 3 accepts text only")
    directory = Path(request.model_dir)
    cfg = ModelConfig.from_dict(read_json(directory / "config.json"))
    max_cache = request.max_sequence_length
    if max_cache is None:
        max_cache = min(cfg.max_position_embeddings, _DEFAULT_CONTEXT)
    if type(max_cache) is not int or not 1 <= max_cache <= cfg.max_position_embeddings:
        raise ValueError("Olmo 3 max_sequence_length exceeds the checkpoint's context capacity")
    tokenizer_bytes = validated_tokenizer(directory / "tokenizer.json", cfg.vocab_size)
    eos_ids = _eos_ids(directory, cfg)
    quant = None
    if quantization != "none":
        quantized = quantized_tensors(directory)
        if quantized:
            raise ValueError(
                "Olmo 3 checkpoint is already quantized; FP8 self-quantization needs the "
                f"original BF16 checkpoint (found {quantized[0]})"
            )
    weights = load_weights(directory, cfg, _STORAGE[request.precision])
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(cfg, weights["model.norm.weight"], quantization)
    plan, chunk = _build_plan(cfg, weights, max_cache, request.verbose, quant)
    del weights

    writer.set_header(family="olmo3", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        section.write(plan)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": cfg.vocab_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "kv_width": cfg.kv_width,
            "eos_token_ids": eos_ids,
            "max_cache_length": max_cache,
            "prefill_chunk_rows": chunk,
            "precision": request.precision,
            "chat_template": _chat_template(directory),
        },
    )
