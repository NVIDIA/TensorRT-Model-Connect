# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native ALIGN relevance bundle from the original PyTorch archive."""

import json
import math

from .config import blocks, validate_preprocessor

_IMAGE_SIZE = 289
_TEXT_LENGTH = 64


def _json(directory, file):
    return json.loads((directory / file).read_text(encoding="utf-8"))


def _validate_config(config):
    vision = config["vision_config"]
    text = config["text_config"]
    projection = config["projection_dim"]
    if (
        config["model_type"] != "align"
        or projection != 640
        or vision["image_size"] != _IMAGE_SIZE
        or vision["num_channels"] != 3
        or vision["pooling_type"] != "mean"
        or vision["hidden_act"] != "swish"
        or blocks(vision)[-1].outputs != projection
        or text["vocab_size"] != 30522
        or text["hidden_act"] != "gelu"
        or text["position_embedding_type"] != "absolute"
        or text["max_position_embeddings"] < _TEXT_LENGTH
        or text["hidden_size"] % text["num_attention_heads"] != 0
    ):
        raise ValueError("Unsupported ALIGN checkpoint topology")


def _engine(weights, config, tower, verbose):
    import tensorrt as trt

    from . import graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    g = graph.Graph(network, weights)
    projection = config["projection_dim"]
    if tower == "vision":
        pixels = network.add_input("pixel_values", trt.float32, (1, 3, _IMAGE_SIZE, _IMAGE_SIZE))
        output = graph.vision(g, pixels, config["vision_config"], projection)
    else:
        ids = network.add_input("input_ids", trt.int32, (_TEXT_LENGTH,))
        mask = network.add_input("attention_bias", trt.float32, (1, 1, _TEXT_LENGTH))
        output = graph.text(g, ids, mask, config["text_config"], _TEXT_LENGTH, projection)
    output.name = "features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"Failed to build the ALIGN {tower} tower")
    return bytes(plan)


def build(request, writer):
    """Build the family-owned engines and package the checkpoint's vocabulary."""
    if request.task != "text_image_to_relevance" or request.backend != "trt":
        raise ValueError("ALIGN requires the TensorRT text_image_to_relevance task")
    if request.precision != "fp32" or request.quantization not in {None, "none"}:
        raise ValueError("ALIGN supports unquantized fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("ALIGN requires batch size and parallelism of one")
    if request.dynamic_kv_cache:
        raise NotImplementedError("align does not support dynamic_kv_cache")
    if (
        request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("ALIGN does not support the requested optional build setting")
    if request.max_sequence_length not in {None, _TEXT_LENGTH}:
        raise ValueError("ALIGN requires a 64-token text window")
    if request.image_height not in {None, _IMAGE_SIZE} or request.image_width not in {
        None,
        _IMAGE_SIZE,
    }:
        raise ValueError("ALIGN requires a 289 by 289 image crop")

    import torch

    directory = request.model_dir
    config = _json(directory, "config.json")
    _validate_config(config)
    validate_preprocessor(_json(directory, "preprocessor_config.json"), _IMAGE_SIZE)
    tokenizer = _json(directory, "tokenizer_config.json")
    if (
        tokenizer.get("do_lower_case") is not True
        or tokenizer.get("do_basic_tokenize") is not True
        or tokenizer.get("tokenize_chinese_chars") is not True
        or tokenizer.get("strip_accents") is False
        or tokenizer.get("model_max_length") != _TEXT_LENGTH
        or tokenizer.get("never_split")
    ):
        raise ValueError("Unsupported ALIGN WordPiece settings")

    for setting in ("padding_side", "truncation_side"):
        if tokenizer.get(setting, "right") != "right":
            raise ValueError(f"ALIGN requires right {setting}")

    entries = (directory / "vocab.txt").read_text(encoding="utf-8").removesuffix("\n").split("\n")
    if (
        len(entries) != config["text_config"]["vocab_size"]
        or len(set(entries)) != len(entries)
        or "" in entries
    ):
        raise ValueError("ALIGN vocabulary does not match the text encoder")

    archive = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    temperature = float(archive["temperature"].item())
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("ALIGN temperature must be finite and positive")
    weights = {
        name: value.numpy() for name, value in archive.items() if value.dtype == torch.float32
    }
    writer.set_header(family="align", task=request.task, backend=request.backend)
    writer.add_bytes("vision.plan", _engine(weights, config, "vision", request.verbose))
    writer.add_bytes("text.plan", _engine(weights, config, "text", request.verbose))
    writer.add_bytes("vocab.txt", ("\n".join(entries) + "\n").encode("utf-8"))
    writer.add_json(
        "runtime.json", {"projection_dim": config["projection_dim"], "temperature": temperature}
    )
