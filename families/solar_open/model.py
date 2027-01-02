# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent per-layer TensorRT plans with checkpoint BF16 storage preserved."""

import json
from pathlib import Path

import tensorrt as trt

from .decoder import decoder, embedding, head
from .graph import Graph
from .quantization import SUPPORTED


def compile_engine(
    weights, c, mode, layer=0, capacity=72, debug=False, verbose=False, quantization=None
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quantization:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, weights, quantization)
    if mode == "embedding":
        embedding(graph, c)
    elif mode == "decoder":
        decoder(graph, c, layer, debug)
    elif mode == "head":
        head(graph, c)
    else:
        raise ValueError("solar_open unknown engine")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        value = network.get_input(i)
        if -1 not in value.shape:
            continue
        profile.set_shape(
            value.name,
            tuple(1 if d == -1 else d for d in value.shape),
            tuple(min(16, capacity) if d == -1 else d for d in value.shape),
            tuple(capacity if d == -1 else d for d in value.shape),
        )
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"solar_open {mode} layer {layer} TensorRT build failed")
    return plan


def weights_for(root, prefixes):
    import ml_dtypes  # noqa: F401 -- register NumPy BF16 storage
    from safetensors import safe_open

    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for name, filename in mapping.items():
        if not name.startswith(prefixes):
            continue
        relative = Path(filename)
        if (
            relative.is_absolute()
            or len(relative.parts) != 1
            or ".." in relative.parts
            or relative.suffix != ".safetensors"
        ):
            raise ValueError("solar_open unsafe checkpoint shard")
        by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError("solar_open missing checkpoint component")
    result = {}
    for filename, names in by_file.items():
        with safe_open(str(root / filename), framework="numpy") as source:
            for name in names:
                result[name] = source.get_tensor(name)
    return result


def build(request, writer):
    from transformers import AutoTokenizer

    if request.dynamic_kv_cache:
        raise NotImplementedError("solar_open does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("solar_open does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision != "bf16" or request.backend != "trt":
        raise ValueError("solar_open requires BF16 text_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("solar_open supports one unsharded request")
    if request.quantization not in (None, "none", *SUPPORTED):
        raise NotImplementedError(
            f"solar_open supports quantization {list(SUPPORTED)} or none; "
            f"got {request.quantization!r}"
        )
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("solar_open does not support layer overrides or MTP")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.max_sequence_length not in (None, 72):
        raise ValueError("solar_open requires its 72-token prefix profile")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("solar_open does not accept image or video profiles")
    root = Path(request.model_dir)
    c = json.loads((root / "config.json").read_text())
    expected = dict(
        model_type="solar_open",
        hidden_size=4096,
        num_hidden_layers=48,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=10240,
        moe_intermediate_size=1280,
        rms_norm_eps=1e-5,
        rope_theta=1000000,
        max_position_embeddings=131072,
        n_routed_experts=128,
        n_shared_experts=1,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        vocab_size=196608,
        partial_rotary_factor=1.0,
        first_k_dense_replace=0,
        tie_word_embeddings=False,
        rope_scaling=dict(type="yarn", factor=2.0, original_max_position_embeddings=65536),
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("solar_open requires the published Solar-Open-100B topology")
    if c.get("n_group", 1) != 1 or c.get("topk_group", 1) != 1 or c.get("attention_bias", False):
        raise ValueError("solar_open requires one expert group and bias-free attention")
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    model = description["model"]
    if (
        model["type"] != "BPE"
        or description["normalizer"] is not None
        or model["unk_token"] is not None
        or model["byte_fallback"]
        or model.get("ignore_merges", False)
    ):
        raise ValueError("solar_open requires its published unnormalized byte BPE")
    stages = description["pre_tokenizer"]["pretokenizers"]
    if (
        len(stages) != 2
        or stages[0]["type"] != "Split"
        or stages[0]["behavior"] != "Isolated"
        or stages[0]["invert"]
        or not stages[0]["pattern"].get("Regex")
        or stages[1]["type"] != "ByteLevel"
        or stages[1]["add_prefix_space"]
        or stages[1]["use_regex"]
    ):
        raise ValueError("solar_open unsupported pre-tokenizer")
    for token in description["added_tokens"]:
        if (
            not token["content"]
            or not 0 <= token["id"] < c["vocab_size"]
            or any(token[key] for key in ("single_word", "normalized", "lstrip", "rstrip"))
        ):
            raise ValueError("solar_open unsupported added token")
    if tokenizer.eos_token_id != 2 or tokenizer.bos_token_id != 1:
        raise ValueError("solar_open invalid special tokens")
    writer.set_header(family="solar_open", task=request.task, backend=request.backend)

    def emit(name, weights, mode, layer=0):
        plan = compile_engine(
            weights, c, mode, layer, verbose=request.verbose, quantization=quantization
        )
        with writer.open_section(name) as section:
            section.write(memoryview(plan))

    emit("embedding.plan", weights_for(root, ("model.embed_tokens.",)), "embedding")
    for layer in range(c["num_hidden_layers"]):
        emit(
            f"decoder_{layer}.plan",
            weights_for(root, (f"model.layers.{layer}.",)),
            "decoder",
            layer,
        )
    emit("head.plan", weights_for(root, ("model.norm.", "lm_head.")), "head")
    writer.add_json("tokenizer.json", description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            layers=48,
            hidden_size=4096,
            capacity=72,
            max_prompt_tokens=64,
            max_new_tokens=8,
            vocab_size=196608,
            eos_ids=[2, 24, 25],
            precision="bf16",
            **({"quantization": quantization} if quantization else {}),
        ),
    )
