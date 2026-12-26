# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native PEGASUS-X conditional text generation bundle."""

import base64
import binascii
import json
import math
import struct
from pathlib import Path

from .config import Config


def parse_object(source):
    def unique_keys(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"Duplicate PEGASUS-X JSON key: {name}")
            result[name] = value
        return result

    data = json.loads(source, object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError("PEGASUS-X checkpoint metadata must be a JSON object")
    return data


def expected_parameters(config: Config):
    width = config.width
    embedding = (config.vocab_size, width)
    shapes = {
        "lm_head.weight": embedding,
        "model.encoder.embed_global.weight": (config.global_tokens, width),
    }
    for side, layers, ffn in (
        ("encoder", config.encoder_layers, config.encoder_ffn),
        ("decoder", config.decoder_layers, config.decoder_ffn),
    ):
        prefix = f"model.{side}"
        shapes[f"{prefix}.embed_tokens.weight"] = embedding
        for kind in ("weight", "bias"):
            shapes[f"{prefix}.layer_norm.{kind}"] = (width,)
        for index in range(layers):
            layer = f"{prefix}.layers.{index}"
            norms = (
                "self_attn_layer_norm",
                "final_layer_norm",
                "global_self_attn_layer_norm" if side == "encoder" else "encoder_attn_layer_norm",
            )
            for norm in norms:
                for kind in ("weight", "bias"):
                    shapes[f"{layer}.{norm}.{kind}"] = (width,)
            attentions = ("self_attn",) if side == "encoder" else ("self_attn", "encoder_attn")
            for attention in attentions:
                for projection in ("q", "k", "v", "out"):
                    shapes[f"{layer}.{attention}.{projection}_proj.weight"] = (width, width)
            shapes.update(
                {
                    f"{layer}.fc1.weight": (ffn, width),
                    f"{layer}.fc1.bias": (ffn,),
                    f"{layer}.fc2.weight": (width, ffn),
                    f"{layer}.fc2.bias": (width,),
                }
            )
    return shapes


def validate_parameters(weights, config: Config):
    shapes = expected_parameters(config)
    missing = sorted(shapes.keys() - weights.keys())
    unexpected = sorted(weights.keys() - shapes.keys() - {"model.shared.weight"})
    if missing or unexpected:
        raise ValueError(
            f"Invalid PEGASUS-X tensor set: missing={missing}, unexpected={unexpected}"
        )
    for name, shape in shapes.items():
        if weights[name].shape != shape:
            raise ValueError(f"Invalid PEGASUS-X tensor shape for {name}: expected {shape}")


def load_weights(root: Path, config: Config):
    import torch
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError(
            "PEGASUS-X requires torch>=2.10.0 for its weights-only checkpoint loader"
        )
    state = torch.load(root / "pytorch_model.bin", weights_only=True, map_location="cpu", mmap=True)
    if not isinstance(state, dict):
        raise ValueError("PEGASUS-X requires a state dictionary")
    weights = {}
    for name, value in state.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.layout != torch.strided
        ):
            raise ValueError(f"Invalid FP32 PEGASUS-X weight: {name}")
        weights[name] = value.detach().numpy()
    complete_embeddings(weights, config.tied_embeddings)
    validate_parameters(weights, config)
    return weights


def complete_embeddings(weights, tied):
    import numpy as np

    shared = weights.get("model.shared.weight")
    for name in (
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "lm_head.weight",
    ):
        if name not in weights:
            if not tied or shared is None:
                raise ValueError(f"Missing PEGASUS-X checkpoint tensor: {name}")
            weights[name] = shared
        elif tied and shared is not None and not np.array_equal(weights[name], shared):
            raise ValueError(f"Inconsistent tied PEGASUS-X checkpoint tensor: {name}")


def metaspace(spec):
    return (
        spec["type"] == "Metaspace"
        and spec["replacement"] == "▁"
        and spec.get("prepend_scheme", "always") == "always"
        and spec.get("add_prefix_space", True) is True
        and spec.get("split", True) is True
    )


def validate_charsmap(encoded):
    message = "Invalid PEGASUS-X precompiled charsmap"
    if not isinstance(encoded, str):
        raise ValueError(message)
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(message) from error
    if len(decoded) <= 4 or base64.b64encode(decoded).decode("ascii") != encoded:
        raise ValueError(message)
    trie_size = int.from_bytes(decoded[:4], "little")
    if trie_size < 1024 or trie_size % 1024 or trie_size >= len(decoded) - 4:
        raise ValueError(message)
    units = struct.unpack_from(f"<{trie_size // 4}I", decoded, 4)
    pool_size = len(decoded) - 4 - trie_size

    def offset(unit):
        return (unit >> 10) << ((unit & 512) >> 6)

    if decoded[-1] != 0 or units[0] & 0x800001FF or not offset(units[0]):
        raise ValueError(message)
    for index, unit in enumerate(units):
        if unit & 0x80000000:
            if (unit & 0x7FFFFFFF) >= pool_size:
                raise ValueError(message)
            continue
        child = index ^ offset(unit)
        if (child | 255) >= len(units) or (unit & 256 and not units[child] & 0x80000000):
            raise ValueError(message)


def validate_tokenizer(data, config: Config):
    model = data["model"]
    vocab = model["vocab"]
    unk = model["unk_id"]
    if (
        model["type"] != "Unigram"
        or model.get("byte_fallback", False) is not False
        or not isinstance(vocab, list)
        or len(vocab) != config.vocab_size
        or type(unk) is not int
        or not 0 <= unk < config.vocab_size
    ):
        raise ValueError("PEGASUS-X tokenizer requires a matching Unigram vocabulary and unk_id")
    for entry in vocab:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or type(entry[1]) not in (int, float)
            or not math.isfinite(entry[1])
        ):
            raise ValueError("Invalid PEGASUS-X tokenizer vocabulary entry")

    normalizer = data["normalizer"]
    pre = data["pre_tokenizer"]
    processor = data["post_processor"]
    norm_steps = normalizer["normalizers"]
    pre_steps = pre["pretokenizers"]
    if (
        normalizer["type"] != "Sequence"
        or len(norm_steps) != 2
        or norm_steps[0]["type"] != "Precompiled"
        or norm_steps[1] != {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
        or pre["type"] != "Sequence"
        or len(pre_steps) != 2
        or pre_steps[0]["type"] != "WhitespaceSplit"
        or not metaspace(pre_steps[1])
        or not metaspace(data["decoder"])
        or processor["type"] != "TemplateProcessing"
        or processor["single"]
        != [
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "</s>", "type_id": 0}},
        ]
    ):
        raise ValueError("Unsupported PEGASUS-X tokenizer stages")
    validate_charsmap(norm_steps[0]["precompiled_charsmap"])

    last_piece_id = {piece: index for index, (piece, _) in enumerate(vocab)}
    added = {}
    for token in data["added_tokens"]:
        index = token["id"]
        content = token["content"]
        if (
            type(index) is not int
            or not 0 <= index < len(vocab)
            or index in added
            or not isinstance(content, str)
            or not content.startswith("<")
            or last_piece_id.get(content) != index
            or token.get("special") is not True
            or token.get("normalized") is not False
            or any(
                token.get(flag, False) is not False for flag in ("single_word", "lstrip", "rstrip")
            )
        ):
            raise ValueError("Unsupported PEGASUS-X added token")
        added[index] = content
    if (
        added.get(config.pad_id) != "<pad>"
        or added.get(config.eos_id) != "</s>"
        or processor["special_tokens"]["</s>"]["ids"] != [config.eos_id]
    ):
        raise ValueError("PEGASUS-X tokenizer PAD or EOS disagrees with configuration")


def load_tokenizer(path: Path, config: Config):
    with path.open("rb") as stream:
        payload = stream.read((16 << 20) + 1)
    if not payload or len(payload) > (16 << 20):
        raise ValueError("PEGASUS-X tokenizer must fit the bundle tokenizer section")
    try:
        validate_tokenizer(parse_object(payload), config)
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as error:
        raise ValueError("Malformed PEGASUS-X tokenizer metadata") from error
    return payload


def compile_engine(config, weights, *, decoder, verbose, precision="fp32"):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    graph = Graph(network, config, weights, precision)
    (graph.decoder if decoder else graph.encoder)()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        side = "decoder" if decoder else "encoder"
        raise RuntimeError(f"PEGASUS-X {side} engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.family != "pegasus_x" or request.task != "conditional_text_generation":
        raise ValueError("Expected a PEGASUS-X conditional_text_generation request")
    if request.backend != "trt" or request.precision not in ("fp16", "fp32"):
        raise ValueError("PEGASUS-X requires the TensorRT backend with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pegasus_x does not support dynamic_kv_cache")
    unsupported = {
        "max_batch_size": request.max_batch_size != 1,
        "tensor_parallel_size": request.tensor_parallel_size != 1,
        "context_parallel_size": request.context_parallel_size != 1,
        "image_height": request.image_height is not None,
        "image_width": request.image_width is not None,
        "video_num_frames": request.video_num_frames is not None,
        "mtp_seq_len": request.mtp_seq_len is not None,
        "fp32_layers": bool(request.fp32_layers),
        "graph_transform": request.graph_transform is not None,
        "quantization": request.quantization not in (None, "none"),
    }
    for name, used in unsupported.items():
        if used:
            raise ValueError(f"PEGASUS-X does not support {name}")

    root = Path(request.model_dir)
    generation_path = root / "generation_config.json"
    try:
        generation = parse_object(generation_path.read_text())
    except FileNotFoundError:
        generation = {}
    config = Config.parse(
        parse_object((root / "config.json").read_text()), request.max_sequence_length, generation
    )
    tokenizer = load_tokenizer(root / "tokenizer.json", config)
    weights = load_weights(root, config)
    writer.set_header(family="pegasus_x", task=request.task, backend=request.backend)
    for decoder, name in ((False, "encoder.plan"), (True, "engine.plan")):
        writer.add_bytes(
            name,
            compile_engine(
                config,
                weights,
                decoder=decoder,
                verbose=request.verbose,
                precision=request.precision,
            ),
        )

    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "width": config.width,
            "vocab_size": config.vocab_size,
            "source_limit": config.source_limit,
            "source_rows": config.source_rows,
            "decoder_limit": config.decoder_limit,
            "decoder_layers": config.decoder_layers,
            "start_id": config.start_id,
            "pad_id": config.pad_id,
            "eos_id": config.eos_id,
            "forced_eos_id": config.forced_eos_id,
        },
    )
