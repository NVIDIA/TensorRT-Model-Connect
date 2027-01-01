# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent BF16 vision, embedding, per-layer decoder and head plans."""

import json
from pathlib import Path
import numpy as np
import tensorrt as trt
from .graph import Graph
from .vision import vision
from .text import decoder, embedding, head, moe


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
            raise ValueError("glm4v_moe unsafe checkpoint shard")
        by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError("glm4v_moe missing checkpoint component")
    result = {}
    for filename, names in by_file.items():
        with safe_open(str(root / filename), framework="numpy") as source:
            for name in names:
                result[name] = source.get_tensor(name)
    return result


def compile_engine(
    weights, config, mode, layer=0, capacity=128, size=224, debug=False, verbose=False, quant=None
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)
    if quant is not None:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, weights, quant if mode in ("decoder", "moe") else None)
    if mode == "vision":
        vision(graph, config, size, debug)
    elif mode == "embedding":
        embedding(graph, config, (size // 28) ** 2)
    elif mode == "decoder":
        decoder(graph, config, layer, debug)
    elif mode == "head":
        head(graph, config)
    elif mode == "moe":
        x = network.add_input("hidden", trt.bfloat16, (1, -1, config["text_config"]["hidden_size"]))
        p = f"model.language_model.layers.{layer}.mlp"
        graph.output(moe(graph, x, p, config["text_config"], debug, layer), "next_hidden")
    else:
        raise ValueError("glm4v_moe unknown engine")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        value = network.get_input(i)
        if -1 in value.shape:
            profile.set_shape(
                value.name,
                tuple(1 if d == -1 else d for d in value.shape),
                tuple(min(32, capacity) if d == -1 else d for d in value.shape),
                tuple(capacity if d == -1 else d for d in value.shape),
            )
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"glm4v_moe {mode} layer {layer} build failed")
    return plan


def runtime_tokenizer(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    for thinking in (True, False):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "example"}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        expected = "[gMASK]<sop><|user|>\n<|begin_of_image|><|image|><|end_of_image|>example"
        if not thinking:
            expected += "/nothink"
        expected += "<|assistant|>\n" + ("" if thinking else "<think></think>\n")
        if rendered != expected:
            raise ValueError("glm4v_moe unsupported chat template")
    if tokenizer.convert_tokens_to_ids("<|image|>") != 151363:
        raise ValueError("glm4v_moe invalid image token")
    return json.loads(tokenizer.backend_tokenizer.to_str())


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("glm4v_moe does not support dynamic_kv_cache")
    if (
        request.task != "vision_language_generation"
        or request.precision != "bf16"
        or request.backend != "trt"
    ):
        raise ValueError("glm4v_moe requires BF16 vision_language_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("glm4v_moe supports one unsharded image request")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("glm4v_moe supports quantization 'none' or 'fp8'")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("glm4v_moe does not support layer overrides or MTP")
    if request.max_sequence_length not in (None, 128):
        raise ValueError("glm4v_moe requires its 128-token prefix profile")
    if (
        request.image_height not in (None, 224)
        or request.image_width not in (None, 224)
        or request.video_num_frames is not None
    ):
        raise ValueError("glm4v_moe requires one 224x224 image")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    if (
        config["model_type"] != "glm4v_moe"
        or config["image_token_id"] != 151363
        or config["tie_word_embeddings"]
    ):
        raise ValueError("glm4v_moe requires the published GLM-4.5V image model")
    c, v = config["text_config"], config["vision_config"]
    expected = dict(
        hidden_size=4096,
        num_hidden_layers=46,
        num_attention_heads=96,
        num_key_value_heads=8,
        head_dim=128,
        attention_bias=True,
        intermediate_size=10944,
        moe_intermediate_size=1408,
        first_k_dense_replace=1,
        n_routed_experts=128,
        n_shared_experts=1,
        num_experts_per_tok=8,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-5,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        vocab_size=151552,
        hidden_act="silu",
        use_qk_norm=False,
        rope_scaling=dict(rope_type="default", mrope_section=[8, 12, 12]),
    )
    visual = dict(
        hidden_size=1536,
        num_heads=12,
        depth=24,
        intermediate_size=10944,
        out_hidden_size=4096,
        image_size=336,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        rms_norm_eps=1e-5,
        attention_bias=False,
        hidden_act="silu",
    )
    if any(c.get(k) != value for k, value in expected.items()) or any(
        v.get(k) != value for k, value in visual.items()
    ):
        raise ValueError("glm4v_moe requires the published GLM-4.5V topology")
    generation = json.loads((root / "generation_config.json").read_text())
    if generation["eos_token_id"] != [151329, 151336, 151338]:
        raise ValueError("glm4v_moe unsupported EOS configuration")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    preprocessing = dict(
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    if any(processor.get(k) != value for k, value in preprocessing.items()) or not all(
        processor.get(k, True) for k in ("do_resize", "do_rescale", "do_normalize")
    ):
        raise ValueError("glm4v_moe unsupported image preprocessing")
    if processor.get("resample", 3) != 3 or processor.get("rescale_factor", 1 / 255) != 1 / 255:
        raise ValueError("glm4v_moe unsupported resize or rescale policy")
    description = runtime_tokenizer(root)
    quant = None
    if request.quantization == "fp8":
        from .quantization import quantize_glm4v_moe_fp8

        norm = weights_for(root, ("model.language_model.norm.",))[
            "model.language_model.norm.weight"
        ]
        quant = quantize_glm4v_moe_fp8(root, c, norm.astype(np.float32))
    writer.set_header(family="glm4v_moe", task=request.task, backend=request.backend)

    def emit(name, weights, mode, layer=0):
        plan = compile_engine(weights, config, mode, layer, verbose=request.verbose, quant=quant)
        with writer.open_section(name) as output:
            output.write(memoryview(plan))

    emit("vision.plan", weights_for(root, ("model.visual.",)), "vision")
    emit("embedding.plan", weights_for(root, ("model.language_model.embed_tokens.",)), "embedding")
    for layer in range(c["num_hidden_layers"]):
        emit(
            f"decoder_{layer}.plan",
            weights_for(root, (f"model.language_model.layers.{layer}.",)),
            "decoder",
            layer,
        )
    emit("head.plan", weights_for(root, ("model.language_model.norm.", "lm_head.")), "head")
    writer.add_json("tokenizer.json", description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            precision="bf16",
            layers=46,
            hidden_size=4096,
            vocab_size=151552,
            image_size=224,
            image_latents=64,
            capacity=128,
            max_new_tokens=8,
            eos_token_ids=[151329, 151336, 151338],
        ),
    )
