# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AudioLDM2 family-owned TensorRT engine construction in fp16 (default) or FP32."""

import math
import numpy as np
import tensorrt as trt
from .graph import Graph
from .text import clap, t5, projection, gpt2
from .audio import unet, vae, vocoder, ddim
from .support import PRECISIONS


def component_precision(mode, precision):
    """Engine precision of one pipeline component for the requested build precision.

    The fp16 build keeps the DDIM update in FP32 and runs the T5 encoder in bf16, because
    FP16 overflows in its feed-forward layers. Every engine keeps FP32 inputs and outputs.
    """
    if precision == "fp32" or mode == "step":
        return "fp32"
    return "bf16" if mode == "t5" else "fp16"


def compile_engine(
    weights,
    c,
    mode,
    capacity=64,
    batch=2,
    verbose=False,
    debug=False,
    height=64,
    width=16,
    frames=256,
    precision="fp32",
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    g = Graph(
        network, weights, dict(fp32=trt.float32, fp16=trt.float16, bf16=trt.bfloat16)[precision]
    )
    if mode == "clap":
        clap(g, c, capacity, batch, debug)
    elif mode == "t5":
        t5(g, c, capacity, batch, debug)
    elif mode == "projection":
        projection(g, c, capacity, batch)
    elif mode == "language":
        gpt2(g, c, capacity, batch, debug)
    elif mode == "unet":
        unet(g, c, height, width, capacity, batch, debug)
    elif mode == "vae":
        vae(g, c, height, width, debug)
    elif mode == "vocoder":
        vocoder(g, c, frames, debug)
    elif mode == "step":
        ddim(g, height, width, c.get("in_channels", 8))
    else:
        raise ValueError("audioldm2 unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"audioldm2 {mode} TensorRT build failed")
    return bytes(plan)


def time_exponents(channels, shift=0):
    # Preserve the upstream FP32 multiply/divide before the device exponential.
    half = channels // 2
    return (
        np.arange(half, dtype=np.float32)
        * np.float32(-math.log(10000.0))
        / np.float32(half - shift)
    ).reshape(1, half)


def schedules(root):
    import json
    from diffusers import DDIMScheduler

    c = json.loads((root / "scheduler/scheduler_config.json").read_text())
    expected = dict(
        beta_start=0.0015,
        beta_end=0.0195,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        prediction_type="epsilon",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
        thresholding=False,
        timestep_spacing="leading",
        rescale_betas_zero_snr=False,
        trained_betas=None,
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("audioldm2 requires the published deterministic DDIM scheduler")
    result = {}
    for count in range(1, 9):
        scheduler = DDIMScheduler.from_config(c)
        scheduler.set_timesteps(count, device="cpu")
        entries = []
        for timestep in scheduler.timesteps:
            previous = int(timestep) - 1000 // count
            alpha = scheduler.alphas_cumprod[timestep]
            prior = (
                scheduler.alphas_cumprod[previous]
                if previous >= 0
                else scheduler.final_alpha_cumprod
            )
            entries.append([float(timestep), float(alpha), float(prior)])
        result[str(count)] = entries
    return result


def build(request, writer):
    import json
    from pathlib import Path
    import ml_dtypes  # noqa: F401 -- safetensors NumPy dtype registration
    from safetensors.numpy import load_file
    from transformers import AutoTokenizer, ClapConfig
    from .tokenizers import t5_model

    if request.dynamic_kv_cache:
        raise NotImplementedError("audioldm2 does not support dynamic_kv_cache")
    if (
        request.task != "audio_diffusion_generation"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError(
            "audioldm2 requires fp16 or FP32 audio_diffusion_generation with backend=trt"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("audioldm2 supports one waveform without parallel sharding")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "audioldm2 does not support quantization, precision overrides or MTP"
        )
    if request.max_sequence_length not in (None, 64):
        raise ValueError("audioldm2 requires a 64-token text profile")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("audioldm2 does not accept image or video profiles")
    root = Path(request.model_dir)
    index = json.loads((root / "model_index.json").read_text())
    if index["_class_name"] != "AudioLDM2Pipeline":
        raise ValueError("audioldm2 requires its published pipeline")
    configs = {
        n: json.loads((root / n / "config.json").read_text())
        for n in ("text_encoder_2", "projection_model", "language_model", "unet", "vae", "vocoder")
    }
    text = ClapConfig.from_pretrained(
        root / "text_encoder", local_files_only=True
    ).text_config.to_dict()
    if any(
        text[k] != v
        for k, v in dict(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            projection_dim=512,
            hidden_act="gelu",
            projection_hidden_act="relu",
            max_position_embeddings=514,
        ).items()
    ):
        raise ValueError("audioldm2 unsupported CLAP text encoder")
    t5 = configs["text_encoder_2"]
    if any(
        t5[k] != v
        for k, v in dict(
            d_model=1024,
            d_ff=2816,
            num_layers=24,
            num_heads=16,
            d_kv=64,
            feed_forward_proj="gated-gelu",
        ).items()
    ):
        raise ValueError("audioldm2 unsupported T5 encoder")
    lm = configs["language_model"]
    if any(
        lm[k] != v
        for k, v in dict(
            n_embd=768,
            n_layer=12,
            n_head=12,
            activation_function="gelu_new",
            scale_attn_weights=True,
            scale_attn_by_inverse_layer_idx=False,
            reorder_and_upcast_attn=False,
        ).items()
    ):
        raise ValueError("audioldm2 unsupported continuous GPT-2 decoder")
    u = configs["unet"]
    if (
        u["block_out_channels"] != [128, 256, 384, 640]
        or u["in_channels"] != 8
        or u["out_channels"] != 8
        or u["cross_attention_dim"] != [[None, 768, 1024]] * 4
        or u["layers_per_block"] != 2
        or u["attention_head_dim"] != 8
        or u["num_attention_heads"] is not None
        or u["down_block_types"] != ["DownBlock2D"] + ["CrossAttnDownBlock2D"] * 3
        or u["up_block_types"] != ["CrossAttnUpBlock2D"] * 3 + ["UpBlock2D"]
        or u["resnet_time_scale_shift"] != "default"
        or u["only_cross_attention"]
        or not u["flip_sin_to_cos"]
        or u["freq_shift"] != 0
        or u["use_linear_projection"]
        or u["transformer_layers_per_block"] != 1
        or u["norm_num_groups"] != 32
        or u["norm_eps"] != 1e-5
        or u["class_embed_type"] is not None
    ):
        raise ValueError("audioldm2 unsupported three-context diffusion UNet")
    v = configs["vae"]
    if (
        v["block_out_channels"] != [128, 256, 512]
        or v["layers_per_block"] != 2
        or v["latent_channels"] != 8
        or v["out_channels"] != 1
        or v["norm_num_groups"] != 32
        or v["scaling_factor"] != 0.4110932946205139
    ):
        raise ValueError("audioldm2 unsupported spectrogram VAE")
    voc = configs["vocoder"]
    if (
        voc["normalize_before"]
        or voc["sampling_rate"] != 16000
        or voc["model_in_dim"] != 64
        or voc["upsample_rates"] != [5, 4, 2, 2, 2]
        or voc["upsample_kernel_sizes"] != [16, 16, 8, 4, 4]
        or voc["resblock_kernel_sizes"] != [3, 7, 11]
        or voc["resblock_dilation_sizes"] != [[1, 3, 5]] * 3
        or voc["upsample_initial_channel"] != 1024
        or voc["leaky_relu_slope"] != 0.1
    ):
        raise ValueError("audioldm2 unsupported HiFi-GAN vocoder")
    projection = configs["projection_model"]
    if (
        projection["text_encoder_dim"] != 512
        or projection["text_encoder_1_dim"] != 1024
        or projection["langauge_model_dim"] != 768
    ):
        raise ValueError("audioldm2 unsupported dual text projection")
    tokenizers = [
        AutoTokenizer.from_pretrained(root / n, local_files_only=True, trust_remote_code=False)
        for n in ("tokenizer", "tokenizer_2")
    ]
    descriptions = [json.loads(t.backend_tokenizer.to_str()) for t in tokenizers]
    writer.set_header(family="audioldm2", task=request.task, backend=request.backend)
    for component, mode, config in (
        ("text_encoder", "clap", text),
        ("text_encoder_2", "t5", t5),
        ("projection_model", "projection", projection),
        ("language_model", "language", lm),
        ("unet", "unet", u),
        ("vae", "vae", v),
        ("vocoder", "vocoder", voc),
    ):
        filename = (
            "diffusion_pytorch_model.safetensors"
            if component in ("projection_model", "unet", "vae")
            else "model.safetensors"
        )
        weights = load_file(str(root / component / filename))
        if mode == "clap":
            weights = {
                k: v
                for k, v in weights.items()
                if k.startswith(("text_model.", "text_projection."))
            }
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights,
                config,
                mode,
                capacity=80 if mode == "language" else 64,
                verbose=request.verbose,
                precision=component_precision(mode, request.precision),
            ),
        )
    writer.add_bytes("step.plan", compile_engine({}, {}, "step", verbose=request.verbose))
    writer.add_json("clap-tokenizer.json", descriptions[0])
    writer.add_json("t5-tokenizer.json", descriptions[1])
    writer.add_bytes("t5.model", t5_model(descriptions[1]))
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            text_capacity=64,
            language_capacity=80,
            generated_tokens=8,
            latent_channels=8,
            latent_height=64,
            latent_width=16,
            sample_rate=16000,
            num_samples=40960,
            default_steps=2,
            default_guidance=3.5,
            duration_seconds=2.56,
            time_exponents=time_exponents(u["block_out_channels"][0], u["freq_shift"])
            .reshape(-1)
            .tolist(),
            step_profiles=schedules(root),
        ),
    )
