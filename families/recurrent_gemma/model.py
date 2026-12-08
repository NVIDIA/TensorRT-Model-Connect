# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a BF16 batch-one RecurrentGemma bundle with fixed per-layer state."""

from pathlib import Path

from .config import GemmaConfig, MAX_SEQUENCE_LENGTH, read_object
from .weights import read_weights


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_continuation", "trt", "bf16"):
        raise ValueError(
            "recurrent_gemma requires text_continuation with the BF16 TensorRT backend"
        )
    for key, expected in (
        ("max_batch_size", 1),
        ("tensor_parallel_size", 1),
        ("context_parallel_size", 1),
        ("dynamic_kv_cache", False),
        ("image_height", None),
        ("image_width", None),
        ("video_num_frames", None),
        ("mtp_seq_len", None),
        ("fp32_layers", ()),
    ):
        if getattr(request, key) != expected:
            raise ValueError(f"recurrent_gemma does not support overriding {key}")
    if request.quantization not in (None, "none"):
        raise ValueError("recurrent_gemma does not support quantization")
    if request.graph_transform is not None:
        raise ValueError("recurrent_gemma does not support graph transforms")

    root = Path(request.model_dir)
    model = GemmaConfig.parse(read_object(root / "config.json"))
    capacity = (
        request.max_sequence_length if request.max_sequence_length is not None else model.window
    )
    if type(capacity) is not int or not 2 <= capacity <= MAX_SEQUENCE_LENGTH:
        raise ValueError(f"max_sequence_length must be an integer in [2, {MAX_SEQUENCE_LENGTH}]")
    tokenizer = (root / "tokenizer.model").read_bytes()
    if not tokenizer or len(tokenizer) > 16 * 1024**2:
        raise ValueError("tokenizer.model is empty or larger than 16 MiB")
    generation = read_object(root / "generation_config.json")
    for kind, expected in (("bos", model.bos), ("eos", model.eos), ("pad", model.pad)):
        key = f"{kind}_token_id"
        value = generation.get(key, expected)
        if type(value) is not int or value != expected:
            raise ValueError(f"generation configuration has an inconsistent {key}")
    weights = read_weights(root, model)

    import tensorrt as trt

    from .graph import StepGraph

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = StepGraph(network, model, weights, capacity)
    graph.build()
    serialized = builder.build_serialized_network(network, options)
    if serialized is None:
        raise RuntimeError("failed to serialize the RecurrentGemma step engine")
    writer.set_header(family="recurrent_gemma", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(serialized))
    writer.add_bytes("tokenizer.model", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "version": 1,
            "max_sequence_length": capacity,
            "vocab": model.vocab,
            "hidden": model.hidden,
            "window": min(capacity, model.window),
            "kv_heads": model.kv_heads,
            "head_dim": model.head_dim,
            "conv_width": model.conv_width,
            "layers": len(model.blocks),
            "bos": model.bos,
            "eos": model.eos,
            "pad": model.pad,
        },
    )
