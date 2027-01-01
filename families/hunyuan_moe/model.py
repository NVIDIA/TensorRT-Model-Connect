# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent per-layer TensorRT plans with checkpoint BF16 storage preserved."""

import json
from pathlib import Path

import tensorrt as trt

from .decoder import decoder, embedding, head
from .graph import Graph


def compile_engine(weights, c, mode, layer=0, capacity=72, debug=False, verbose=False, fp8=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if fp8:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, weights, fp8)
    if mode == "embedding":
        embedding(graph, c)
    elif mode == "decoder":
        decoder(graph, c, layer, debug)
    elif mode == "head":
        head(graph, c)
    else:
        raise ValueError("hunyuan_moe unknown engine")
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
        raise RuntimeError(f"hunyuan_moe {mode} layer {layer} TensorRT build failed")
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
            raise ValueError("hunyuan_moe unsafe checkpoint shard")
        by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError("hunyuan_moe missing checkpoint component")
    result = {}
    for filename, names in by_file.items():
        with safe_open(str(root / filename), framework="numpy") as source:
            for name in names:
                result[name] = source.get_tensor(name)
    return result


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("hunyuan_moe does not support dynamic_kv_cache")
    if request.task != "text_generation" or request.precision != "bf16" or request.backend != "trt":
        raise ValueError("hunyuan_moe requires BF16 text_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("hunyuan_moe supports one unsharded request")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("hunyuan_moe supports quantization 'none' or 'fp8'")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("hunyuan_moe does not support layer overrides or MTP")
    if request.max_sequence_length not in (None, 72):
        raise ValueError("hunyuan_moe requires its 72-token prefix profile")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("hunyuan_moe does not accept image or video profiles")
    root = Path(request.model_dir)
    c = json.loads((root / "config.json").read_text())
    expected = dict(
        model_type="hunyuan_v1_moe",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        attention_head_dim=128,
        intermediate_size=3072,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        max_position_embeddings=32768,
        num_experts=64,
        moe_intermediate_size=[3072] * 32,
        moe_topk=[8] * 32,
        num_shared_expert=[1] * 32,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        vocab_size=128167,
        tie_word_embeddings=True,
        use_qk_norm=True,
        use_mixed_mlp_moe=True,
        use_cla=False,
        use_mla=False,
        use_rotary_pos_emb=True,
        attention_bias=False,
        mlp_bias=False,
        pretraining_tp=1,
        moe_drop_tokens=False,
        group_limited_greedy=False,
        rope_scaling=dict(
            type="dynamic",
            alpha=1000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=1.0,
        ),
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("hunyuan_moe requires the published Hunyuan-A13B-Instruct topology")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    if (
        description["model"]["type"] != "BPE"
        or description["normalizer"] is not None
        or not description["model"]["ignore_merges"]
    ):
        raise ValueError("hunyuan_moe requires its published unnormalized byte BPE")
    if tokenizer.eos_token_id != 127960 or tokenizer.bos_token_id != 127958:
        raise ValueError("hunyuan_moe invalid special tokens")
    writer.set_header(family="hunyuan_moe", task=request.task, backend=request.backend)

    fp8 = request.quantization == "fp8"

    def emit(name, weights, mode, layer=0):
        plan = compile_engine(weights, c, mode, layer, verbose=request.verbose, fp8=fp8)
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
    final = weights_for(root, ("model.norm.", "model.embed_tokens."))
    final["lm_head.weight"] = final.pop("model.embed_tokens.weight")
    emit("head.plan", final, "head")
    writer.add_json("tokenizer.json", description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            layers=32,
            hidden_size=4096,
            capacity=72,
            max_prompt_tokens=64,
            max_new_tokens=8,
            vocab_size=128167,
            eos_ids=[127960, 127967],
            precision="bf16",
            kv_accumulator="fp32",
            quantization="fp8" if fp8 else "none",
        ),
    )
