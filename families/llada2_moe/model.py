# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT graph construction for block diffusion generation.

``quantization="fp8"`` (bf16 only) runs the routed experts as FP8 GEMMs, see ``quantization.py``.
"""

import tensorrt as trt
from .graph import Graph
from .decoder import decoder, decoder_layer, embedding, head


def compile_engine(weights, c, mode, layer=0, capacity=160, debug=False, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights)
    if mode == "embedding":
        embedding(graph, c)
    elif mode == "decoder":
        decoder(graph, c, layer, debug)
    elif mode == "head":
        head(graph, c)
    else:
        raise ValueError("llada2_moe unknown engine")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        t = network.get_input(i)
        if -1 in t.shape:
            minimum = tuple(8 if d == -1 else d for d in t.shape)
            optimum = tuple(min(64, capacity) if d == -1 else d for d in t.shape)
            maximum = tuple(capacity if d == -1 else d for d in t.shape)
            profile.set_shape(t.name, minimum, optimum, maximum)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"llada2_moe {mode} layer {layer} build failed")
    return bytes(plan)


def compile_full_decoder(c, load_layer, capacity=160, verbose=False, work=trt.float32, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, {}, work, quant)
    x = network.add_input("hidden", trt.float32, (1, -1, c["hidden_size"]))
    positions = network.add_input("positions", trt.int32, (1, -1))
    mask = network.add_input("attention_bias", trt.float32, (1, 1, -1, -1))
    for layer in range(c["num_hidden_layers"]):
        graph.w = load_layer(layer)
        x = decoder_layer(graph, c, layer, x, positions, mask)
    graph.w = {}
    graph.output(x, "next_hidden")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        value = network.get_input(i)
        minimum = tuple(8 if d == -1 else d for d in value.shape)
        optimum = tuple(min(64, capacity) if d == -1 else d for d in value.shape)
        maximum = tuple(capacity if d == -1 else d for d in value.shape)
        profile.set_shape(value.name, minimum, optimum, maximum)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("llada2_moe full decoder build failed")
    # Return the owning host buffer so a large plan can be streamed without copying it.
    return plan


def _open_safetensors(path):
    import ml_dtypes  # noqa: F401 -- register NumPy checkpoint dtypes
    from safetensors import safe_open

    return safe_open(str(path), framework="numpy")


def weights_for(root, prefixes):
    import json
    from pathlib import Path

    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for name, filename in mapping.items():
        if name.startswith(prefixes):
            relative = Path(filename)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or len(relative.parts) != 1
                or relative.suffix != ".safetensors"
            ):
                raise ValueError("llada2_moe unsafe checkpoint shard name")
            by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError("llada2_moe missing checkpoint component")
    weights = {}
    for filename, names in by_file.items():
        with _open_safetensors(root / filename) as source:
            for name in names:
                weights[name] = source.get_tensor(name)
    return weights


def build(request, writer):
    import json
    from pathlib import Path
    from transformers import AutoTokenizer

    if request.dynamic_kv_cache:
        raise NotImplementedError("llada2_moe does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("llada2_moe does not support max_prefill_tokens")
    if (
        request.task not in {"text_continuation", "text_generation"}
        or request.precision not in ("bf16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError("llada2_moe requires bf16 or fp32 text_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("llada2_moe supports one request without parallel sharding")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("llada2_moe does not support precision overrides or MTP")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and (quantization != "fp8" or request.precision != "bf16"):
        raise NotImplementedError("llada2_moe supports quantization fp8 with precision bf16 only")
    if request.max_sequence_length not in (None, 160):
        raise ValueError("llada2_moe requires its 160-token prefix profile")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("llada2_moe does not accept image or video profiles")
    root = Path(request.model_dir)
    c = json.loads((root / "config.json").read_text())
    c["use_qk_norm"] = c.get("use_qk_norm", True)
    c["head_dim"] = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
    expected = dict(
        model_type="llada2_moe",
        hidden_size=2048,
        num_hidden_layers=20,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        partial_rotary_factor=0.5,
        rope_theta=600000,
        num_experts=256,
        num_experts_per_tok=8,
        n_group=8,
        topk_group=4,
        num_shared_experts=1,
        moe_intermediate_size=512,
        intermediate_size=5120,
        first_k_dense_replace=1,
        routed_scaling_factor=2.5,
        hidden_act="silu",
        use_bias=False,
        use_qkv_bias=False,
        use_qk_norm=True,
        vocab_size=157184,
        norm_head=False,
        tie_word_embeddings=False,
        use_sliding_window=False,
        rms_norm_eps=1e-6,
        rope_scaling=None,
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("llada2_moe requires the published LLaDA2.1-mini topology")
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    if description["model"]["type"] != "BPE" or description["normalizer"] != {"type": "NFC"}:
        raise ValueError("llada2_moe requires its published byte BPE tokenizer")
    if tokenizer.convert_tokens_to_ids("<|mask|>") != 156895 or tokenizer.eos_token_id != 156892:
        raise ValueError("llada2_moe invalid mask or EOS token")
    quant = None
    if quantization is not None:
        from .quantization import experts_fp8, refuse_quantized_checkpoint

        refuse_quantized_checkpoint(root, c)
        quant = experts_fp8(c, weights_for(root, ("model.norm.",))["model.norm.weight"])
    writer.set_header(family="llada2_moe", task=request.task, backend=request.backend)
    writer.add_bytes(
        "embedding.plan",
        compile_engine(
            weights_for(root, ("model.word_embeddings.",)), c, "embedding", verbose=request.verbose
        ),
    )

    def load_layer(layer):
        return weights_for(root, (f"model.layers.{layer}.",))

    work = trt.bfloat16 if request.precision == "bf16" else trt.float32
    plan = compile_full_decoder(c, load_layer, verbose=request.verbose, work=work, quant=quant)
    # The FP8 weight bytes in ``quant.keep_alive`` are no longer needed once the plan exists.
    quant = None
    with writer.open_section("decoder.plan") as section:
        section.write(memoryview(plan))
    del plan
    writer.add_bytes(
        "head.plan",
        compile_engine(
            weights_for(root, ("model.norm.", "lm_head.")), c, "head", verbose=request.verbose
        ),
    )
    writer.add_json("tokenizer.json", description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=160,
            hidden_size=2048,
            layers=20,
            vocab_size=157184,
            max_prompt_tokens=32,
            max_new_tokens=128,
            block_length=8,
            eos_id=156892,
            mask_id=156895,
            quality_threshold=0.7,
            editing_threshold=0.5,
            max_post_steps=16,
        ),
    )
