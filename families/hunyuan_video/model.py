# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned TensorRT graph construction for Hunyuan Video."""

import tensorrt as trt
from .graph import Graph
from .vae import vae
from .text import llama, clip
from .transformer import transformer


def compile_engine(
    weights,
    c,
    mode,
    height=8,
    frames=2,
    debug=False,
    verbose=False,
    capacity=111,
    crop=95,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan show that the FP8 products really run in FP8.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # bf16 builds run the linear layers and convolutions of the text encoders, the
    # transformer and the VAE in bf16; norms, attention, positional math and the
    # flow step stay fp32.
    bf16 = precision == "bf16" and mode in ("llama", "clip", "transformer", "vae")
    g = Graph(network, weights, trt.bfloat16 if bf16 else trt.float32, quant)
    if mode == "vae":
        vae(g, c, height, frames, debug)
    elif mode == "llama":
        llama(g, c, capacity, crop, debug)
    elif mode == "clip":
        clip(g, c, capacity, debug)
    elif mode == "transformer":
        transformer(g, c, height, frames, capacity, debug)
    elif mode == "step":
        shape = (1, c.get("in_channels", 16), frames, height, height)
        latent = network.add_input("latents", trt.float32, shape)
        prediction = network.add_input("prediction", trt.float32, shape)
        dt = network.add_input("dt", trt.float32, (1, 1, 1, 1, 1))
        g.output(g.add(latent, g.mul(dt, prediction)), "next_latents")
    else:
        raise ValueError("hunyuan_video unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"hunyuan_video {mode} build failed")
    return plan


def _open_safetensors(path):
    import ml_dtypes  # noqa: F401 -- NumPy checkpoint dtype registration
    from safetensors import safe_open

    return safe_open(str(path), framework="numpy")


def component_weights(root, name):
    import json
    from pathlib import Path

    folder = root / name
    diffusion = name in ("transformer", "vae")
    filename = "diffusion_pytorch_model.safetensors" if diffusion else "model.safetensors"
    index = folder / (filename + ".index.json")
    result = {}
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        grouped = {}
        for key, shard in mapping.items():
            path = Path(shard)
            if (
                path.is_absolute()
                or len(path.parts) != 1
                or path.suffix != ".safetensors"
                or ".." in path.parts
            ):
                raise ValueError("hunyuan_video unsafe checkpoint shard")
            grouped.setdefault(shard, []).append(key)
        for shard, names in grouped.items():
            with _open_safetensors(folder / shard) as source:
                for key in names:
                    result[key] = source.get_tensor(key)
    else:
        with _open_safetensors(folder / filename) as source:
            result = {key: source.get_tensor(key) for key in source.keys()}
    if not result:
        raise ValueError("hunyuan_video empty checkpoint component")
    return result


def schedules(root):
    import json
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler

    c = json.loads((root / "scheduler/scheduler_config.json").read_text())
    if (
        c["shift"] != 7.0
        or c["num_train_timesteps"] != 1000
        or any(
            c.get(k, False)
            for k in (
                "use_dynamic_shifting",
                "invert_sigmas",
                "use_beta_sigmas",
                "use_karras_sigmas",
                "use_exponential_sigmas",
            )
        )
        or c.get("shift_terminal") is not None
    ):
        raise ValueError("hunyuan_video requires the published flow-matching scheduler")
    result = {}
    for steps in range(1, 9):
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(c)
        scheduler.set_timesteps(sigmas=np.linspace(1, 1 / steps, steps), device="cpu")
        result[str(steps)] = [
            [float(t), float(scheduler.sigmas[i + 1] - scheduler.sigmas[i])]
            for i, t in enumerate(scheduler.timesteps)
        ]
    return result


def build(request, writer):
    import json
    from pathlib import Path
    from .tokenizers import descriptions
    from .transformer import exponent_inputs

    if request.dynamic_kv_cache:
        raise NotImplementedError("hunyuan_video does not support dynamic_kv_cache")
    precision = request.precision.lower()
    if (
        request.task != "image_generation"
        or precision not in ("bf16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError("hunyuan_video requires bf16 or fp32 image_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("hunyuan_video supports one video without parallel sharding")
    quantization = (request.quantization or "none").lower()
    if (
        quantization not in ("none", "fp8")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "hunyuan_video supports quantization none or fp8, and no precision overrides or MTP"
        )
    if quantization == "fp8" and precision != "bf16":
        raise ValueError("hunyuan_video FP8 builds require bf16 precision")
    if request.max_sequence_length not in (None, 16):
        raise ValueError(
            "hunyuan_video requires 16 conditioning positions after the prompt template"
        )
    if (
        request.image_height not in (None, 64)
        or request.image_width not in (None, 64)
        or request.video_num_frames not in (None, 5)
    ):
        raise ValueError("hunyuan_video requires a five-frame 64x64 video profile")
    root = Path(request.model_dir)
    if json.loads((root / "model_index.json").read_text())["_class_name"] != "HunyuanVideoPipeline":
        raise ValueError("hunyuan_video requires its published pipeline")
    configs = {
        n: json.loads((root / n / "config.json").read_text())
        for n in ("text_encoder", "text_encoder_2", "transformer", "vae")
    }
    expected = {
        "text_encoder": dict(
            model_type="llama",
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=14336,
            rms_norm_eps=1e-5,
            rope_theta=500000.0,
            rope_scaling=None,
            hidden_act="silu",
            attention_bias=False,
            mlp_bias=False,
            vocab_size=128320,
        ),
        "text_encoder_2": dict(
            model_type="clip_text_model",
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="quick_gelu",
            layer_norm_eps=1e-5,
            vocab_size=49408,
            max_position_embeddings=77,
            eos_token_id=2,
        ),
        "transformer": dict(
            _class_name="HunyuanVideoTransformer3DModel",
            attention_head_dim=128,
            guidance_embeds=True,
            in_channels=16,
            out_channels=16,
            mlp_ratio=4.0,
            num_attention_heads=24,
            num_layers=20,
            num_refiner_layers=2,
            num_single_layers=40,
            patch_size=2,
            patch_size_t=1,
            pooled_projection_dim=768,
            qk_norm="rms_norm",
            rope_axes_dim=[16, 56, 56],
            rope_theta=256.0,
            text_embed_dim=4096,
        ),
        "vae": dict(
            _class_name="AutoencoderKLHunyuanVideo",
            act_fn="silu",
            block_out_channels=[128, 256, 512, 512],
            in_channels=3,
            out_channels=3,
            latent_channels=16,
            layers_per_block=2,
            mid_block_add_attention=True,
            norm_num_groups=32,
            scaling_factor=0.476986,
            spatial_compression_ratio=8,
            temporal_compression_ratio=4,
        ),
    }
    for name, fields in expected.items():
        if any(configs[name].get(k) != v for k, v in fields.items()):
            raise ValueError("hunyuan_video unsupported " + name + " topology")
    a, b, entities = descriptions(root)
    profiles = schedules(root)
    writer.set_header(family="hunyuan_video", task=request.task, backend=request.backend)
    for name, mode in (
        ("text_encoder", "llama"),
        ("text_encoder_2", "clip"),
        ("transformer", "transformer"),
        ("vae", "vae"),
    ):
        weights = component_weights(root, name)
        capacity = 111 if mode == "llama" else 77 if mode == "clip" else 16
        quant = None
        if quantization == "fp8" and mode == "transformer":
            from .quantization import make_quant_context

            quant = make_quant_context(weights, configs[name])
        plan = compile_engine(
            weights,
            configs[name],
            mode,
            capacity=capacity,
            verbose=request.verbose,
            precision=precision,
            quant=quant,
        )
        with writer.open_section(mode + ".plan") as section:
            section.write(memoryview(plan))
        del plan, weights
    plan = compile_engine({}, {}, "step", verbose=request.verbose)
    with writer.open_section("step.plan") as section:
        section.write(memoryview(plan))
    writer.add_json("llama-tokenizer.json", a)
    writer.add_json("clip-tokenizer.json", b)
    writer.add_json("html-entities.json", entities)
    time, rope = exponent_inputs(configs["transformer"])
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            llama_capacity=111,
            crop_start=95,
            text_capacity=16,
            clip_capacity=77,
            text_hidden_size=4096,
            pooled_hidden_size=768,
            latent_channels=16,
            latent_frames=2,
            latent_side=8,
            image_size=64,
            num_frames=5,
            default_steps=2,
            default_guidance=6.0,
            time_exponents=time.reshape(-1).tolist(),
            rope_exponents=rope.reshape(-1).tolist(),
            step_profiles=profiles,
        ),
    )
