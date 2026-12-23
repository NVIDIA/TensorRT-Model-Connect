# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a BF16 batch-one RecurrentGemma bundle with fixed per-layer state (FP8 optional)."""

from pathlib import Path

from .config import GemmaConfig, MAX_SEQUENCE_LENGTH, read_object
from .weights import read_weights


def _read_tokenizer(path, config):
    import sentencepiece

    limit = 16 * 1024**2
    with path.open("rb") as source:
        tokenizer = source.read(limit + 1)
    if not tokenizer or len(tokenizer) > limit:
        raise ValueError("tokenizer.model is empty or larger than 16 MiB")
    try:
        processor = sentencepiece.SentencePieceProcessor(model_proto=tokenizer)
    except RuntimeError as error:
        raise ValueError("tokenizer.model does not contain a SentencePiece model") from error
    if (
        processor.get_piece_size(),
        processor.bos_id(),
        processor.eos_id(),
        processor.pad_id(),
    ) != (config.vocab, config.bos, config.eos, config.pad):
        raise ValueError("tokenizer IDs disagree with the RecurrentGemma configuration")
    unknown = processor.unk_id()
    start = processor.piece_to_id("<start_of_turn>")
    end = processor.piece_to_id("<end_of_turn>")
    if unknown < 0 or len({unknown, start, end}) != 3:
        raise ValueError("tokenizer lacks required RecurrentGemma turn delimiters")
    return tokenizer


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_continuation", "trt", "bf16"):
        raise ValueError(
            "recurrent_gemma requires text_continuation with the BF16 TensorRT backend"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("recurrent_gemma does not support dynamic_kv_cache")
    for key, actual, expected in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if actual != expected:
            raise ValueError(f"recurrent_gemma does not support overriding {key}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"recurrent_gemma quantization must be none or fp8, not {quantization!r}")
    if request.graph_transform is not None:
        raise ValueError("recurrent_gemma does not support graph transforms")

    root = Path(request.model_dir)
    model = GemmaConfig.parse(read_object(root / "config.json"))
    capacity = (
        request.max_sequence_length if request.max_sequence_length is not None else model.window
    )
    if type(capacity) is not int or not 2 <= capacity <= MAX_SEQUENCE_LENGTH:
        raise ValueError(f"max_sequence_length must be an integer in [2, {MAX_SEQUENCE_LENGTH}]")
    tokenizer = _read_tokenizer(root / "tokenizer.model", model)
    generation = read_object(root / "generation_config.json")
    for kind, expected in (("bos", model.bos), ("eos", model.eos), ("pad", model.pad)):
        key = f"{kind}_token_id"
        value = generation.get(key, expected)
        if type(value) is not int or value != expected:
            raise ValueError(f"generation configuration has an inconsistent {key}")
    weights = read_weights(root, model)
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(
            model, weights["model.final_norm.weight"].float(), quantization
        )

    import tensorrt as trt

    from .graph import StepGraph

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = StepGraph(network, model, weights, capacity, quant)
    graph.build()
    serialized = builder.build_serialized_network(network, options)
    del graph, quant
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
