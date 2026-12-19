# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Nyströmformer masked-token score bundle."""

from pathlib import Path

from .config import Config, load_config
from .tokenizer import export_tokenizer

TASK = "masked_text_to_token_scores"


def _load_weights(directory):
    import torch

    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    for name, source in (
        ("cls.predictions.decoder.weight", "nystromformer.embeddings.word_embeddings.weight"),
        ("cls.predictions.decoder.bias", "cls.predictions.bias"),
    ):
        tied = state.pop(name, None)
        if tied is not None and not torch.equal(tied, state[source]):
            raise ValueError(f"nystromformer checkpoint has an untied {name}")
    for name in ("position_ids", "token_type_ids"):
        state.pop(f"nystromformer.embeddings.{name}", None)
    weights = {}
    for key, tensor in state.items():
        if not tensor.is_floating_point():
            raise ValueError(f"nystromformer weight {key} is not floating point")
        weights[key] = tensor.detach().to(dtype=torch.float32).contiguous().numpy()
    return weights


def _build_engine(model, weights, *, verbose):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    profile = builder.create_optimization_profile()
    token_ids = network.add_input("input_ids", trt.int32, (-1,))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    for tensor in (token_ids, positions):
        profile.set_shape(tensor.name, (1,), (min(64, model.max_length),), (model.max_length,))
    config.add_optimization_profile(profile)
    graph = Graph(network, weights, model)
    scores = graph.scores(token_ids, positions)
    unused = weights.keys() - graph.used
    if unused:
        raise ValueError(f"nystromformer has unexpected tensors: {', '.join(sorted(unused))}")
    scores.name = "logits"
    network.mark_output(scores)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("nystromformer engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != TASK or request.backend != "trt":
        raise ValueError(f"nystromformer requires task={TASK} and backend=trt")
    if (
        request.precision.lower() != "fp32"
        or request.quantization not in (None, "none")
        or request.fp32_layers
    ):
        raise ValueError("nystromformer supports unquantized FP32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("nystromformer supports one sequence on one device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nystromformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("nystromformer does not support max_prefill_tokens")
    if request.mtp_seq_len is not None:
        raise ValueError("nystromformer does not support speculative decoding")
    if any(
        v is not None for v in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("nystromformer takes text inputs")

    directory = Path(request.model_dir)
    metadata = load_config(directory / "config.json")
    model = Config.parse(metadata, request.max_sequence_length)
    tokenizer = export_tokenizer(directory, model.vocabulary)
    engine = _build_engine(model, _load_weights(directory), verbose=request.verbose)
    writer.set_header(family="nystromformer", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", engine)
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json", {"max_length": model.max_length, "vocabulary": model.vocabulary}
    )
