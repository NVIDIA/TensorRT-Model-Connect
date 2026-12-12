# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native ALIGN relevance bundle from the original PyTorch archive."""

import json
import math

from .config import blocks, validate_preprocessor

_IMAGE_SIZE = 289
_TEXT_LENGTH = 64
_SPECIAL_TOKENS = {
    "pad_token": "[PAD]",
    "unk_token": "[UNK]",
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
    "mask_token": "[MASK]",
}


def _json(directory, file):
    return json.loads((directory / file).read_text(encoding="utf-8"))


def _positive_integers(config, *keys):
    for key in keys:
        value = config.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"ALIGN checkpoint requires a positive integer {key}")


def _validate_config(config):
    for key in ("vision_config", "text_config"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"ALIGN checkpoint requires {key}")
    vision = config["vision_config"]
    text = config["text_config"]
    _positive_integers(config, "projection_dim")
    _positive_integers(vision, "image_size", "num_channels")
    _positive_integers(
        text, "vocab_size", "max_position_embeddings", "hidden_size", "num_attention_heads"
    )
    projection = config["projection_dim"]
    if (
        config.get("model_type") != "align"
        or projection != 640
        or vision["image_size"] != _IMAGE_SIZE
        or vision["num_channels"] != 3
        or vision.get("pooling_type") != "mean"
        or vision.get("hidden_act") != "swish"
        or blocks(vision)[-1].outputs != projection
        or text["vocab_size"] != 30522
        or text.get("hidden_act") != "gelu"
        or text.get("position_embedding_type") != "absolute"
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
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("align does not support max_prefill_tokens")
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
        or type(tokenizer.get("model_max_length")) is not int
        or tokenizer["model_max_length"] != _TEXT_LENGTH
        or tokenizer.get("never_split")
    ):
        raise ValueError("Unsupported ALIGN WordPiece settings")

    for setting in ("padding_side", "truncation_side"):
        if tokenizer.get(setting, "right") != "right":
            raise ValueError(f"ALIGN requires right {setting}")

    special_map = (
        _json(directory, "special_tokens_map.json")
        if (directory / "special_tokens_map.json").is_file()
        else {}
    )
    for key in (
        "additional_special_tokens",
        "extra_special_tokens",
        "model_specific_special_tokens",
        "added_tokens_decoder",
    ):
        if tokenizer.get(key) or special_map.get(key):
            raise ValueError(f"ALIGN WordPiece does not support {key}")
    if (directory / "added_tokens.json").is_file() and _json(directory, "added_tokens.json"):
        raise ValueError("ALIGN WordPiece does not support tokens from added_tokens.json")
    if (directory / "tokenizer.json").is_file() and _json(directory, "tokenizer.json").get(
        "added_tokens"
    ):
        raise ValueError("ALIGN WordPiece does not support added tokens from tokenizer.json")

    for key, token in _SPECIAL_TOKENS.items():
        if tokenizer.get(key, token) != token or special_map.get(key, token) != token:
            raise ValueError(f"ALIGN WordPiece requires {key}={token}")

    entries = (directory / "vocab.txt").read_text(encoding="utf-8").removesuffix("\n").split("\n")
    if (
        len(entries) != config["text_config"]["vocab_size"]
        or len(set(entries)) != len(entries)
        or "" in entries
        or not set(_SPECIAL_TOKENS.values()).issubset(entries)
    ):
        raise ValueError("ALIGN vocabulary does not match the text encoder")

    archive = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    scale = archive.get("temperature")
    if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
        raise ValueError("ALIGN temperature must be a single float32 value")
    temperature = float(scale.item())
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("ALIGN temperature must be finite and positive")
    weights = {}
    for name, value in archive.items():
        if torch.is_floating_point(value):
            if value.dtype != torch.float32:
                raise ValueError(f"ALIGN checkpoint tensor {name} requires float32")
            weights[name] = value.numpy()
    writer.set_header(family="align", task=request.task, backend=request.backend)
    writer.add_bytes("vision.plan", _engine(weights, config, "vision", request.verbose))
    writer.add_bytes("text.plan", _engine(weights, config, "text", request.verbose))
    writer.add_bytes("vocab.txt", ("\n".join(entries) + "\n").encode("utf-8"))
    writer.add_json(
        "runtime.json", {"projection_dim": config["projection_dim"], "temperature": temperature}
    )
