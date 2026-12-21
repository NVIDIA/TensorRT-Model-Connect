# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent per-layer TensorRT plans with checkpoint BF16 storage preserved."""

import json
from pathlib import Path

import tensorrt as trt

from .decoder import decoder, embedding, head
from .graph import Graph


def compile_engine(weights, c, mode, layer=0, capacity=72, debug=False, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    workspace_gib = 4
    if mode == "decoder" and c["moe_layer_freq"][layer]:
        # At the 72-token profile, routing and accumulating block FP8 expert
        # projections can require over 10 GiB for a TensorRT tactic.
        workspace_gib = 12
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    graph = Graph(network, weights)
    if mode == "embedding":
        embedding(graph, c)
    elif mode == "decoder":
        decoder(graph, c, layer, debug)
    elif mode == "head":
        head(graph, c)
    else:
        raise ValueError("mimo_v2_flash unknown engine")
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
        raise RuntimeError(f"mimo_v2_flash {mode} layer {layer} TensorRT build failed")
    return plan, graph.parameters


def weights_for(root, prefixes):
    import ml_dtypes
    import torch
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
            raise ValueError("mimo_v2_flash unsafe checkpoint shard")
        by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError("mimo_v2_flash missing checkpoint component")
    result = {}
    for filename, names in by_file.items():
        with safe_open(str(root / filename), framework="pt", device="cpu") as source:
            for name in names:
                value = source.get_tensor(name).contiguous()
                if value.dtype == torch.float8_e4m3fn:
                    result[name] = value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
                elif value.dtype == torch.bfloat16:
                    result[name] = value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
                else:
                    result[name] = value.numpy()
    return result


def build(request, writer):
    from transformers import AutoTokenizer

    if request.dynamic_kv_cache:
        raise NotImplementedError("mimo_v2_flash does not support dynamic_kv_cache")
    if request.task != "text_generation" or request.precision != "bf16" or request.backend != "trt":
        raise ValueError("mimo_v2_flash requires BF16 text_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("mimo_v2_flash supports one unsharded request")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "mimo_v2_flash does not support requantization, layer overrides or MTP"
        )
    if request.max_sequence_length not in (None, 72):
        raise ValueError("mimo_v2_flash requires its 72-token prefix profile")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("mimo_v2_flash does not accept image or video profiles")
    root = Path(request.model_dir)
    c = json.loads((root / "config.json").read_text())
    expected = dict(
        model_type="mimo_v2_flash",
        hidden_size=4096,
        num_hidden_layers=48,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=192,
        v_head_dim=128,
        intermediate_size=16384,
        moe_intermediate_size=2048,
        layernorm_epsilon=1e-5,
        rope_theta=5000000,
        swa_rope_theta=10000,
        partial_rotary_factor=0.334,
        n_routed_experts=256,
        n_shared_experts=None,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        routed_scaling_factor=None,
        vocab_size=152576,
        tie_word_embeddings=False,
        attention_value_scale=0.707,
        sliding_window=128,
        attention_bias=False,
        n_group=1,
        topk_group=1,
        hybrid_layer_pattern=[0 if i == 0 or (i + 1) % 6 == 0 else 1 for i in range(48)],
        moe_layer_freq=[0] + [1] * 47,
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("mimo_v2_flash requires the published MiMo-V2-Flash topology")
    q = c.get("quantization_config", {})
    if any(
        q.get(k) != v
        for k, v in dict(
            quant_method="fp8",
            fmt="e4m3",
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        ).items()
    ):
        raise ValueError("mimo_v2_flash requires the published dynamic block FP8 checkpoint")
    c["rms_norm_eps"] = c["layernorm_epsilon"]
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    if description["model"]["type"] != "BPE" or description["normalizer"] != {"type": "NFC"}:
        raise ValueError("mimo_v2_flash requires its published NFC byte BPE")
    pre_tokenizer = description.get("pre_tokenizer") or {}
    stages = pre_tokenizer.get("pretokenizers", ())
    # The runtime admits only the published split grammar.
    split_pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    if (
        pre_tokenizer.get("type") != "Sequence"
        or len(stages) != 2
        or stages[0].get("type") != "Split"
        or stages[0].get("behavior") != "Isolated"
        or stages[0].get("invert", True)
        or stages[0].get("pattern") != {"Regex": split_pattern}
        or stages[1].get("type") != "ByteLevel"
        or stages[1].get("add_prefix_space", True)
        or stages[1].get("use_regex", True)
    ):
        raise ValueError("mimo_v2_flash unsupported pre-tokenizer")
    if tokenizer.eos_token_id != 151645 or tokenizer.bos_token_id is not None:
        raise ValueError("mimo_v2_flash invalid special tokens")
    embedding_weights = weights_for(root, ("model.embed_tokens.",))
    head_weights = weights_for(root, ("model.norm.", "lm_head."))
    for name, group in (("model.embed_tokens.weight", embedding_weights), ("lm_head.weight", head_weights)):
        if name not in group or tuple(group[name].shape) != (c["vocab_size"], c["hidden_size"]):
            raise ValueError(f"mimo_v2_flash invalid checkpoint shape for {name}")
    writer.set_header(family="mimo_v2_flash", task=request.task, backend=request.backend)

    parameters = {}

    def emit(name, weights, mode, layer=0):
        plan, values = compile_engine(weights, c, mode, layer, verbose=request.verbose)
        parameters[name] = []
        for key, value in values.items():
            section_name = name + "." + key + ".f32"
            with writer.open_section(section_name) as section:
                section.write(value.tobytes())
            parameters[name].append(dict(name=key, section=section_name, shape=list(value.shape)))
        with writer.open_section(name) as section:
            section.write(memoryview(plan))

    emit("embedding.plan", embedding_weights, "embedding")
    emit("head.plan", head_weights, "head")
    del embedding_weights, head_weights
    for layer in range(c["num_hidden_layers"]):
        emit(
            f"decoder_{layer}.plan",
            weights_for(root, (f"model.layers.{layer}.",)),
            "decoder",
            layer,
        )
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
            vocab_size=152576,
            eos_ids=[151645],
            parameters=parameters,
            precision="bf16",
        ),
    )
