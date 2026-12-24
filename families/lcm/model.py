# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the CLIP encoder, guidance-conditioned LCM UNet, and VAE decoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from . import config as config_module
from . import quantization as quantization_module
from . import text_encoder_builder, unet_builder, vae_builder


def _load_component(model_dir: Path, component: str, filename: str) -> dict:
    path = Path(model_dir) / component / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing {component} weights: {path}")
    weights: dict = {}
    with safe_open(str(path), framework="numpy") as reader:
        for key in reader.keys():
            weights[key] = reader.get_tensor(key)
    return weights


def _compile(populate, *, precision: str, verbose: bool, configure=None) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    work_np = np.float16 if precision == "fp16" else np.float32
    work_trt = trt.float16 if precision == "fp16" else trt.float32
    if configure is not None:
        configure(builder_config)
    populate(network, work_np, work_trt)
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("Stable Diffusion TensorRT engine build failed")
    return bytes(plan)


def build_text_encoder_engine(
    weights, cfg, *, precision, verbose=False, penultimate=False, pooled=False
) -> bytes:
    def populate(network, work_np, work_trt):
        ids = network.add_input("input_ids", trt.int32, (1, cfg["max_position_embeddings"]))
        eos = network.add_input("eos_index", trt.int32, (1, 1)) if pooled else None
        out, pool = text_encoder_builder.build_text_encoder(
            network, ids, weights, cfg, work_np, penultimate=penultimate, eos_index=eos
        )
        if out.dtype != trt.float32:
            out = network.add_cast(out, trt.float32).get_output(0)
        out.name = "last_hidden_state"
        network.mark_output(out)
        if pool is not None:
            if pool.dtype != trt.float32:
                pool = network.add_cast(pool, trt.float32).get_output(0)
            pool.name = "pooled_output"
            network.mark_output(pool)

    return _compile(populate, precision=precision, verbose=verbose)


def build_unet_engine(weights, cfg, *, precision, verbose=False, quant=None) -> bytes:
    if quant is not None and precision != "fp16":
        raise NotImplementedError("lcm fp8 quantization requires precision=fp16")
    return _compile(
        lambda network, work_np, work_trt: unet_builder.build_unet(
            network, weights, cfg, work_np, work_trt, quant=quant
        ),
        precision=precision,
        verbose=verbose,
        configure=quantization_module.configure_build if quant is not None else None,
    )


def build_vae_engine(weights, cfg, latent_size, *, precision, verbose=False) -> bytes:
    def populate(network, work_np, work_trt):
        latents = network.add_input(
            "latents", trt.float32, (1, cfg["latent_channels"], latent_size, latent_size)
        )
        source = latents
        if source.dtype != work_trt:
            source = network.add_cast(source, work_trt).get_output(0)
        out = vae_builder.build_decoder(network, source, weights, cfg, work_np)
        if tuple(out.shape) != (1, 3, latent_size * 8, latent_size * 8):
            raise ValueError("LCM VAE output must match the advertised image dimensions")
        if out.dtype != trt.float32:
            out = network.add_cast(out, trt.float32).get_output(0)
        out.name = "image"
        network.mark_output(out)

    return _compile(populate, precision=precision, verbose=verbose)


def _tokenizer_bytes(model_dir: Path, component: str = "tokenizer") -> bytes:
    """The runtime reads a fast-tokenizer JSON; SD 1.5 ships the legacy pair.

    Checkpoints that already carry ``tokenizer.json`` are used as-is. The older
    ``vocab.json`` plus ``merges.txt`` layout is converted here rather than in
    the runtime, so the bundle always holds one format.
    """
    directory = Path(model_dir) / component
    path = directory / "tokenizer.json"
    if path.is_file():
        return path.read_bytes()
    if not (directory / "vocab.json").is_file() or not (directory / "merges.txt").is_file():
        raise FileNotFoundError(
            f"{directory} has neither tokenizer.json nor a vocab.json/merges.txt pair"
        )
    from transformers import CLIPTokenizerFast

    return CLIPTokenizerFast.from_pretrained(str(directory)).backend_tokenizer.to_str().encode()


def build(request, writer):
    if request.task != "image_generation" or request.backend != "trt":
        raise ValueError("LCM requires image_generation with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lcm does not support dynamic_kv_cache")
    quantization = request.quantization or "none"
    if quantization not in ("none", *quantization_module.SUPPORTED_QUANTIZATIONS):
        raise NotImplementedError(f"lcm supports quantization none or fp8, got {quantization!r}")
    precision = str(request.precision).lower()
    if (
        precision not in ("fp16", "fp32")
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("LCM supports one fp16 or fp32 text-to-image request")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lcm does not support max_prefill_tokens")
    if quantization != "none" and precision != "fp16":
        raise NotImplementedError(f"lcm {quantization} quantization requires precision=fp16")
    height = request.image_height or 512
    width = request.image_width or 512
    if height != width or height < 64 or height % 64:
        raise ValueError("LCM builds square images with an edge divisible by 64")
    directory = Path(request.model_dir)
    cfg = config_module.resolve(directory, latent_size=height // 8)
    if cfg["text_encoder_2"] is not None or cfg["unet"]["time_cond_proj_dim"] < 4:
        raise ValueError("Expected LCM single-CLIP UNet with guidance conditioning")
    if len(cfg["vae"]["block_out_channels"]) != 4:
        raise ValueError("LCM requires an 8x VAE decoder")
    if cfg["text_encoder"]["hidden_act"] not in ("gelu", "quick_gelu"):
        raise ValueError("Unsupported LCM CLIP activation")
    if quantization != "none":
        # Refuse an uncalibrated model or size before any weight is read.
        quantization_module.load_activation_scales(quantization_module.scale_key(cfg))
    from diffusers import LCMScheduler

    scheduler = LCMScheduler.from_pretrained(directory / "scheduler")
    if (
        scheduler.config.prediction_type != "epsilon"
        or scheduler.config.thresholding
        or scheduler.config.clip_sample
    ):
        raise NotImplementedError("LCM requires unclipped epsilon prediction")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        timestep_scaling = float(np.float32(scheduler.config.timestep_scaling))
    alphas = np.asarray(scheduler.alphas_cumprod)
    if (
        alphas.ndim != 1
        or len(alphas) != scheduler.config.num_train_timesteps
        or not np.isfinite(alphas).all()
        or not ((alphas > 0) & (alphas <= 1)).all()
        or not 0 < scheduler.config.original_inference_steps <= len(alphas)
        or not np.isfinite(timestep_scaling)
        or timestep_scaling <= 0
    ):
        raise ValueError("LCM scheduler state does not match the native schedule contract")
    largest = (
        len(alphas) // scheduler.config.original_inference_steps
    ) * scheduler.config.original_inference_steps - 1
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.float32(largest) * np.float32(timestep_scaling)
        denominator = scaled * scaled + np.float32(0.25)
    if not np.isfinite(denominator):
        raise ValueError("LCM scheduler coefficient calculation overflows FP32")
    tokenizer = _tokenizer_bytes(directory)
    writer.set_header(family="lcm", task=request.task, backend=request.backend)
    writer.add_bytes(
        "text_encoder.plan",
        build_text_encoder_engine(
            _load_component(directory, "text_encoder", "model.safetensors"),
            cfg["text_encoder"],
            precision=precision,
            verbose=request.verbose,
        ),
    )
    unet_weights = _load_component(directory, "unet", "diffusion_pytorch_model.safetensors")
    quant = None
    if quantization != "none":
        quant = quantization_module.unet_quant_context(unet_weights, cfg, quantization=quantization)
    writer.add_bytes(
        "unet.plan",
        build_unet_engine(
            unet_weights,
            cfg["unet"],
            precision=precision,
            verbose=request.verbose,
            quant=quant,
        ),
    )
    del unet_weights, quant
    writer.add_bytes(
        "vae.plan",
        build_vae_engine(
            _load_component(directory, "vae", "diffusion_pytorch_model.safetensors"),
            cfg["vae"],
            height // 8,
            precision=precision,
            verbose=request.verbose,
        ),
    )
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        dict(
            latent_size=height // 8,
            latent_channels=cfg["vae"]["latent_channels"],
            image_size=height,
            context_length=cfg["text_encoder"]["max_position_embeddings"],
            context_width=cfg["unet"]["cross_attention_dim"],
            scaling_factor=cfg["scaling_factor"],
            guidance_width=cfg["unet"]["time_cond_proj_dim"],
            original_inference_steps=scheduler.config.original_inference_steps,
            timestep_scaling=timestep_scaling,
            alphas_cumprod=scheduler.alphas_cumprod.tolist(),
        ),
    )
