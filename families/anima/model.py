# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned BF16 and FP32 TensorRT engine construction for Anima."""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- checkpoint BF16 NumPy registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .text import qwen
from .conditioner import conditioner
from .cosmos import denoiser
from .vae import vae


# The text encoder, conditioner and denoiser run in the requested type; the VAE
# decode (one small call per image) and the Euler step stay FP32.
PRECISIONS = {"bf16": trt.bfloat16, "fp32": trt.float32}


def compile_engine(
    weights,
    config,
    mode,
    capacity=64,
    latent_side=8,
    conditioning_length=512,
    debug=False,
    verbose=False,
    apply_unnormalization=False,
    dtype=trt.float32,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    g = Graph(network, weights, dtype)
    if mode == "text":
        qwen(g, config, capacity, debug)
    elif mode == "conditioner":
        conditioner(g, config, capacity, debug)
    elif mode == "denoiser":
        denoiser(g, config, latent_side, conditioning_length, debug)
    elif mode == "vae":
        vae(g, config, latent_side, debug, apply_unnormalization)
    elif mode == "step":
        shape = (1, 16, 1, latent_side, latent_side)
        latent = network.add_input("latents", trt.float32, shape)
        cond = network.add_input("conditional", trt.float32, shape)
        uncond = network.add_input("unconditional", trt.float32, shape)
        dt = network.add_input("dt", trt.float32, (1, 1, 1, 1, 1))
        guidance = network.add_input("guidance", trt.float32, (1, 1, 1, 1, 1))
        prediction = g.add(uncond, g.mul(guidance, g.sub(cond, uncond)))
        g.output(g.add(latent, g.mul(dt, prediction)), "next_latents")
    else:
        raise ValueError("anima unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"anima {mode} TensorRT build failed")
    return bytes(plan)


def schedules(root):
    from diffusers import FlowMatchEulerDiscreteScheduler

    c = json.loads((root / "scheduler/scheduler_config.json").read_text())
    if (
        c["shift"] != 3
        or c["num_train_timesteps"] != 1000
        or c["use_dynamic_shifting"]
        or c["stochastic_sampling"]
        or c["invert_sigmas"]
        or c["shift_terminal"] is not None
    ):
        raise ValueError("anima requires the published flow-matching scheduler")
    result = {}
    for steps in range(1, 9):
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(c)
        scheduler.set_timesteps(sigmas=np.linspace(1, 1 / steps, steps), device="cpu")
        result[str(steps)] = [
            [
                float(np.float32(t.item()) / np.float32(1000)),
                float(scheduler.sigmas[i + 1] - scheduler.sigmas[i]),
            ]
            for i, t in enumerate(scheduler.timesteps)
        ]
    return result


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("anima does not support dynamic_kv_cache")
    if (
        request.task != "text_to_image"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError("anima requires BF16 or FP32 text_to_image with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("anima supports one image without parallel sharding")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("anima does not support quantization, precision overrides or MTP")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("anima does not support max_prefill_tokens")
    if request.max_sequence_length not in (None, 64):
        raise ValueError("anima requires a 64-token text profile")
    if (
        request.image_height not in (None, 64)
        or request.image_width not in (None, 64)
        or request.video_num_frames is not None
    ):
        raise ValueError("anima requires one 64x64 image")
    root = Path(request.model_dir)
    index = json.loads((root / "modular_model_index.json").read_text())
    if index["_class_name"] != "AnimaModularPipeline":
        raise ValueError("anima requires its published modular pipeline")
    configs = {
        name: json.loads((root / name / "config.json").read_text())
        for name in ("text_encoder", "text_conditioner", "transformer", "vae")
    }
    text = configs["text_encoder"]
    if (
        text["model_type"] != "qwen3"
        or text["hidden_size"] != 1024
        or text["hidden_act"] != "silu"
        or text["attention_bias"]
        or text["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("anima unsupported Qwen3 text encoder")
    cond = configs["text_conditioner"]
    if (
        cond["_class_name"] != "AnimaTextConditioner"
        or cond["source_dim"] != 1024
        or cond["target_dim"] != 1024
        or cond["min_sequence_length"] != 512
        or cond["use_layer_norm"]
        or not cond["use_self_attention"]
    ):
        raise ValueError("anima unsupported text conditioner")
    dit = configs["transformer"]
    if (
        dit["_class_name"] != "CosmosTransformer3DModel"
        or dit["in_channels"] != 16
        or dit["out_channels"] != 16
        or dit["patch_size"] != [1, 2, 2]
        or not dit["concat_padding_mask"]
        or dit["extra_pos_embed_type"] is not None
        or dit["use_crossattn_projection"]
        or dit["img_context_dim_in"] is not None
    ):
        raise ValueError("anima unsupported Cosmos image topology")
    decoder = configs["vae"]
    if (
        decoder["_class_name"] != "AutoencoderKLQwenImage"
        or decoder["z_dim"] != 16
        or len(decoder["dim_mult"]) != 4
        or decoder["input_channels"] != 3
        or decoder["attn_scales"]
    ):
        raise ValueError("anima unsupported VAE image decoder")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root / "tokenizer", trust_remote_code=False, local_files_only=True
    )
    t5 = AutoTokenizer.from_pretrained(
        root / "t5_tokenizer", trust_remote_code=False, local_files_only=True
    )
    qwen_description = json.loads(tokenizer.backend_tokenizer.to_str())
    t5_description = json.loads(t5.backend_tokenizer.to_str())
    if (
        qwen_description["model"]["type"] != "BPE"
        or qwen_description["normalizer"] != dict(type="NFC")
        or t5_description["model"]["type"] != "Unigram"
        or t5_description["model"]["unk_id"] != 2
        or t5_description["model"]["byte_fallback"]
        or len(t5_description["model"]["vocab"]) != 32100
        or t5_description["normalizer"]["type"] != "Precompiled"
    ):
        raise ValueError("anima requires its published Qwen and T5 tokenizers")
    step_profiles = schedules(root)
    writer.set_header(family="anima", task=request.task, backend=request.backend)
    for component, mode, name in (
        ("text_encoder", "text", "model.safetensors"),
        ("text_conditioner", "conditioner", "diffusion_pytorch_model.safetensors"),
        ("transformer", "denoiser", "diffusion_pytorch_model.safetensors"),
        ("vae", "vae", "diffusion_pytorch_model.safetensors"),
    ):
        weights = load_file(str(root / component / name))
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights,
                configs[component],
                mode,
                verbose=request.verbose,
                apply_unnormalization=mode == "vae",
                dtype=trt.float32 if mode == "vae" else PRECISIONS[request.precision],
            ),
        )
    writer.add_bytes("step.plan", compile_engine({}, {}, "step", verbose=request.verbose))
    writer.add_json("qwen-tokenizer.json", qwen_description)
    writer.add_json("t5-tokenizer.json", t5_description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            text_capacity=64,
            text_hidden_size=1024,
            conditioning_length=512,
            conditioning_hidden_size=1024,
            latent_channels=16,
            latent_side=8,
            image_size=64,
            step_profiles=step_profiles,
            default_steps=4,
            default_guidance=4.0,
        ),
    )
