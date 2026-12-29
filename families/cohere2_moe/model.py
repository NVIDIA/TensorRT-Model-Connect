# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a standalone TensorRT text-continuation bundle."""

from pathlib import Path

from .config import MAX_PLAN_BYTES, MAX_SEQUENCE_LENGTH, parse_config, read_object


PRECISIONS = ("bf16", "fp32")


def _serialize(cfg, weights, length, precision, verbose, section):
    import tensorrt as trt

    from .graph import define_network
    from .plan_stream import PlanWriter

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    graph = define_network(network, cfg, weights, length, precision)
    if not builder.build_serialized_network_to_stream(graph.net, options, PlanWriter(section)):
        raise RuntimeError("TensorRT failed to build Cohere2 MoE")


def build(request, writer):
    if request.family != "cohere2_moe" or request.task != "text_continuation":
        raise ValueError("Cohere2 MoE supports only text_continuation")
    if request.backend != "trt" or request.precision not in PRECISIONS:
        raise ValueError("Cohere2 MoE requires the TensorRT backend and bf16 or fp32 precision")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("Cohere2 MoE supports a single GPU and batch size one")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cohere2_moe does not support dynamic_kv_cache")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            v is not None
            for v in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
            )
        )
    ):
        raise ValueError("unsupported Cohere2 MoE build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cohere2_moe does not support max_prefill_tokens")
    from .checkpoint import Checkpoint
    from .tokenizer_contract import load_tokenizer

    directory = Path(request.model_dir)
    cfg = parse_config(read_object(directory / "config.json"))
    maximum = min(MAX_SEQUENCE_LENGTH, cfg.max_position_embeddings)
    length = request.max_sequence_length
    if length is None:
        length = min(2048, maximum)
    if type(length) is not int or not 2 <= length <= maximum:
        raise ValueError(f"Cohere2 MoE max_sequence_length must be in [2, {maximum}]")
    generation = read_object(directory / "generation_config.json")
    eos = generation.get("eos_token_id")
    if type(eos) is not int or eos != cfg.eos_token_id:
        raise ValueError("generation_config.json must agree with the model EOS token")
    tokenizer = load_tokenizer(directory / "tokenizer.json", cfg)
    weights = Checkpoint(directory, cfg)

    writer.set_header(family="cohere2_moe", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        _serialize(cfg, weights, length, request.precision, request.verbose, section)
        if section.tell() > MAX_PLAN_BYTES:
            raise ValueError("TensorRT engine exceeds the native plan limit")
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "length": length,
            "layers": len(cfg.layer_types),
            "kv_width": cfg.kv_width,
            "vocab": cfg.vocab_size,
            "bos": cfg.bos_token_id,
            "eos": eos,
        },
    )
