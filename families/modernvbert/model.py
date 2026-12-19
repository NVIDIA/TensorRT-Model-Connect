# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the V-SPLADE vision and document plans and native query lookup."""

import json
from pathlib import Path

import numpy as np

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe
from .weights import bf16_weights

VOCABULARY = 50368
TOTAL_VOCABULARY = 50408
IMAGE_TOKEN = 50407
MIN_IMAGE_SEQUENCE_LENGTH = 1200
MAX_LENGTH = 7999


def _read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _check_fields(obj, expected, name):
    for key, value in expected.items():
        actual = obj.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"V-SPLADE requires {name}.{key}={value!r}")


def _configure(directory):
    config = _read_json(directory / "config.json")
    support = describe(ModelMetadata(config, {}))
    if support is None:
        raise ValueError("Checkpoint does not declare a V-SPLADE ModernVBERT document head")
    _check_fields(
        config,
        {"image_token_id": IMAGE_TOKEN, "pixel_shuffle_factor": 4, "additional_vocab_size": 40},
        "model",
    )
    vision, text = config["vision_config"], config["text_config"]
    _check_fields(
        vision,
        {
            "model_type": "siglip_vision_model",
            "hidden_size": 768,
            "image_size": 512,
            "patch_size": 16,
            "num_channels": 3,
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": 3072,
            "layer_norm_eps": 1e-6,
        },
        "vision",
    )
    _check_fields(
        text,
        {
            "model_type": "modernbert",
            "hidden_size": 768,
            "vocab_size": TOTAL_VOCABULARY,
            "max_position_embeddings": MAX_LENGTH,
            "num_attention_heads": 12,
            "num_hidden_layers": 22,
            "norm_eps": 1e-5,
            "local_attention": 128,
            "norm_bias": False,
            "attention_bias": False,
            "mlp_bias": False,
            "hidden_activation": "gelu",
            "intermediate_size": 1152,
            "is_causal": False,
        },
        "text",
    )
    expected_layers = [
        "full_attention" if index % 3 == 0 else "sliding_attention"
        for index in range(text["num_hidden_layers"])
    ]
    if text["layer_types"] != expected_layers:
        raise ValueError("Unsupported V-SPLADE attention layer schedule")
    for layer_type in set(expected_layers):
        _check_fields(
            text["rope_parameters"][layer_type],
            {"rope_type": "default", "rope_theta": 160000.0},
            layer_type,
        )
    _check_fields(
        _read_json(directory / "processor_config.json"),
        {"image_seq_len": 64, "processor_class": "Idefics3Processor"},
        "processor",
    )
    preprocessing = _read_json(directory / "preprocessor_config.json")
    _check_fields(
        preprocessing,
        {
            "do_convert_rgb": True,
            "do_image_splitting": True,
            "do_normalize": True,
            "do_pad": True,
            "do_rescale": True,
            "do_resize": True,
            "resample": 1,
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
            "rescale_factor": 1 / 255,
            "size": {"longest_edge": 2048},
            "max_image_size": {"longest_edge": 512},
        },
        "preprocessor",
    )
    return (
        support,
        {**vision, "pixel_shuffle_factor": 4},
        {
            **text,
            "image_token_id": IMAGE_TOKEN,
            "base_vocabulary": VOCABULARY,
        },
    )


def _query_weights(directory):
    from safetensors import safe_open

    section = directory / "query_0_VSPLADEStaticEmbedding" / "model.safetensors"
    with safe_open(section, framework="numpy") as source:
        if "weight" not in source.keys() or source.get_slice("weight").get_dtype() != "F32":
            raise ValueError("V-SPLADE query lookup requires float32 weights")
        if tuple(source.get_slice("weight").get_shape()) != (VOCABULARY,):
            raise ValueError("Invalid V-SPLADE query lookup shape")
        values = source.get_tensor("weight")
    if (
        values.dtype != np.float32
        or values.shape != (VOCABULARY,)
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Invalid V-SPLADE query lookup table")
    return values.astype("<f4", copy=False).tobytes()


def _serialize(builder, network, profiles=None):
    import tensorrt as trt

    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if profiles:
        profile = builder.create_optimization_profile()
        for name, bounds in profiles.items():
            profile.set_shape(name, *bounds)
            if tuple(tuple(shape) for shape in profile.get_shape(name)) != bounds:
                raise RuntimeError(f"Unable to configure V-SPLADE profile for {name}")
        if options.add_optimization_profile(profile) < 0:
            raise RuntimeError("Unable to add the V-SPLADE sequence profile")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("V-SPLADE TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    directory = Path(request.model_dir)
    support, vision, text = _configure(directory)
    if request.dynamic_kv_cache:
        raise NotImplementedError("modernvbert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("modernvbert does not support max_prefill_tokens")
    if request.task not in support.tasks or request.backend != "trt" or request.precision != "bf16":
        raise ValueError("V-SPLADE requires a declared embedding Task with backend=trt and bf16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization is not None
        or request.fp32_layers
        or request.graph_transform is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("V-SPLADE requires batch 1 and the checkpoint's default image tiling")
    length = 1536 if request.max_sequence_length is None else request.max_sequence_length
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or not MIN_IMAGE_SEQUENCE_LENGTH <= length <= MAX_LENGTH
    ):
        raise ValueError(
            f"V-SPLADE max sequence length must be in [{MIN_IMAGE_SEQUENCE_LENGTH}, {MAX_LENGTH}]"
        )
    tokenizer = (directory / "tokenizer.json").read_bytes()
    lookup_tokenizer = (
        directory / "query_0_VSPLADEStaticEmbedding" / "tokenizer.json"
    ).read_bytes()
    if tokenizer != lookup_tokenizer:
        raise ValueError(
            "V-SPLADE document and query tokenizers must share the same vocabulary and rules"
        )
    query_lookup = _query_weights(directory)
    weights = bf16_weights(directory, vision, text)

    import tensorrt as trt

    from .graph import Graph, document_graph, vision_graph

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    writer.set_header(family="modernvbert", task=request.task, backend=request.backend)
    graph = Graph(builder.create_network(flags), weights)
    vision_graph(graph, vision)
    writer.add_bytes("vision.plan", _serialize(builder, graph.network))
    del graph
    graph = Graph(builder.create_network(flags), weights)
    document_graph(graph, text, length)
    width = text["hidden_size"]
    middle = min(1152, length)
    profiles = {
        "input_ids": ((2,), (middle,), (length,)),
        "positions": ((2,), (middle,), (length,)),
        "image_mask": ((2, 1), (middle, 1), (length, 1)),
        "image_rows": ((2, width), (middle, width), (length, width)),
    }
    writer.add_bytes("document.plan", _serialize(builder, graph.network, profiles))
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_bytes("query_lookup.bin", query_lookup)
    writer.add_json(
        "image_input_limits.json",
        {"max_decoded_pixels": 32 * 1024 * 1024, "max_decode_bytes": 512 * 1024 * 1024},
    )
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": length,
        },
    )
