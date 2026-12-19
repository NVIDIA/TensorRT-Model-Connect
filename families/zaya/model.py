# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a standalone TensorRT text-continuation bundle for Zaya."""

from pathlib import Path

from .config import MAX_PLAN_BYTES, MAX_SEQUENCE_LENGTH, parse_config, read_object


def _validate_network_io(network, cfg, length: int) -> None:
    import tensorrt as trt

    expected_inputs = {
        "token_id": ((1,), trt.int32),
        "position_id": ((1,), trt.int32),
    }
    expected_outputs = {
        "logits": ((1, cfg.vocab_size), trt.float32),
    }
    half_kv = cfg.kv_width // 2
    for layer in range(cfg.num_hidden_layers):
        for kind in ("k", "v"):
            expected_inputs[f"cache_{kind}_{layer}"] = ((length, cfg.kv_width), trt.float32)
            expected_outputs[f"present_{kind}_{layer}"] = ((1, cfg.kv_width), trt.float32)
        if cfg.conv_kernel_size > 0:
            cshape = (cfg.conv_channels, cfg.conv_kernel_size)
            expected_inputs[f"cache_conv_{layer}"] = (cshape, trt.float32)
            expected_outputs[f"present_conv_{layer}"] = (cshape, trt.float32)
        expected_inputs[f"cache_vdel_{layer}"] = ((1, half_kv), trt.float32)
        expected_outputs[f"present_vdel_{layer}"] = ((1, half_kv), trt.float32)

    actual_inputs = {
        network.get_input(i).name: (
            tuple(network.get_input(i).shape),
            network.get_input(i).dtype,
        )
        for i in range(network.num_inputs)
    }
    actual_outputs = {
        network.get_output(i).name: (
            tuple(network.get_output(i).shape),
            network.get_output(i).dtype,
        )
        for i in range(network.num_outputs)
    }
    if actual_inputs != expected_inputs:
        raise RuntimeError("Zaya network inputs do not match runtime contract")
    if actual_outputs != expected_outputs:
        raise RuntimeError("Zaya network outputs do not match runtime contract")


def _serialize(cfg, weights, length: int, verbose: bool, section) -> None:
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
    graph = define_network(network, cfg, weights, length)
    _validate_network_io(graph.net, cfg, length)
    if not builder.build_serialized_network_to_stream(graph.net, options, PlanWriter(section)):
        raise RuntimeError("TensorRT failed to build Zaya engine")


def build(request, writer):
    if request.family != "zaya" or request.task != "text_continuation":
        raise ValueError("Zaya supports only text_continuation")
    if request.backend != "trt" or request.precision != "bf16":
        raise ValueError("Zaya requires the TensorRT backend and BF16 weights")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("Zaya supports a single GPU and batch size one")
    if request.dynamic_kv_cache:
        raise NotImplementedError("zaya does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("zaya does not support max_prefill_tokens")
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
        raise ValueError("unsupported Zaya build option")

    from .checkpoint import Checkpoint
    from .tokenizer_contract import load_tokenizer

    directory = Path(request.model_dir)
    cfg = parse_config(read_object(directory / "config.json"))
    maximum = min(MAX_SEQUENCE_LENGTH, cfg.max_position_embeddings)
    length = request.max_sequence_length
    if length is None:
        length = min(2048, maximum)
    if type(length) is not int or not 2 <= length <= maximum:
        raise ValueError(f"Zaya max_sequence_length must be in [2, {maximum}]")

    generation = read_object(directory / "generation_config.json")
    eos = generation.get("eos_token_id")
    if type(eos) is not int or eos != cfg.eos_token_id:
        raise ValueError("generation_config.json must agree with the model EOS token")
    if "bos_token_id" in generation and (
        type(generation["bos_token_id"]) is not int
        or generation["bos_token_id"] != cfg.bos_token_id
    ):
        raise ValueError("generation_config.json must agree with the model BOS token")
    tok_cfg_path = directory / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = read_object(tok_cfg_path)
        if ("add_bos_token" in tok_cfg and tok_cfg["add_bos_token"] is not True) or (
            "add_eos_token" in tok_cfg and tok_cfg["add_eos_token"] is not False
        ):
            raise ValueError("Zaya requires boolean add_bos_token=True and add_eos_token=False")

    tokenizer = load_tokenizer(directory / "tokenizer.json", cfg)
    weights = Checkpoint(directory, cfg)

    writer.set_header(family="zaya", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        _serialize(cfg, weights, length, request.verbose, section)
        if section.tell() > MAX_PLAN_BYTES:
            raise ValueError("TensorRT engine exceeds the native plan limit")
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "length": length,
            "layers": cfg.num_hidden_layers,
            "kv_width": cfg.kv_width,
            "conv_channels": cfg.conv_channels,
            "conv_kernel_size": cfg.conv_kernel_size,
            "vocab": cfg.vocab_size,
            "bos": cfg.bos_token_id,
            "eos": eos,
        },
    )
