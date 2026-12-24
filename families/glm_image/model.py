# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GLM-Image family bundle builder (``text_to_image``).

Checkpoint layout (diffusers ``GlmImagePipeline``):
  vision_language_encoder: GlmImageForConditionalGeneration (AR prior token generator)
  text_encoder:            ByT5 T5EncoderModel (quoted glyph encoder, FP32)
  transformer:             GlmImageTransformer2DModel (30-layer DiT denoiser)
  vae:                     AutoencoderKL (16-channel decoder, FP32)
  scheduler:               FlowMatchEulerDiscreteScheduler (linear dynamic shift)
  processor / tokenizer:   GLM BPE tokenizer (ignore_merges) + ByT5 byte tokenizer
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    DEFAULT_CFG_SCALE,
    DEFAULT_NUM_STEPS,
    load_json_object,
    parse_ar_generation_config,
    parse_ar_text_config,
    parse_byt5_config,
    parse_dit_config,
    parse_json_object_bytes,
    parse_prompt_tokens_config,
    parse_scheduler_config,
    parse_vae_config,
    resolve_geometry,
    validate_ar_tokenizer_json,
    validate_byt5_tokenizer_dir,
    validate_model_index,
)

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one GLM-Image text-to-image bundle."""
    if request.task != "text_to_image":
        raise ValueError("glm_image supports only task=text_to_image")
    if request.backend != "trt":
        raise ValueError("glm_image supports only backend=trt")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError(f"glm_image supports precision bf16 or fp32, got {request.precision!r}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("glm_image does not support dynamic_kv_cache")
    if request.video_num_frames is not None:
        raise NotImplementedError("glm_image does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("glm_image supports only max_batch_size=1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("glm_image does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("glm_image does not support context parallelism")
    quantization = "none" if request.quantization is None else str(request.quantization)
    if quantization not in ("none", "fp8"):
        raise NotImplementedError(
            f"glm_image supports quantization fp8 or none, got {request.quantization!r}"
        )
    if quantization == "fp8" and request.precision != "bf16":
        raise ValueError("glm_image quantization=fp8 needs precision=bf16")
    if request.fp32_layers:
        raise NotImplementedError("glm_image does not support fp32_layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("glm_image does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("glm_image does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    precision = str(request.precision)
    verbose = bool(request.verbose)

    validate_model_index(load_json_object(model_dir / "model_index.json"))
    ar_config = parse_ar_text_config(
        load_json_object(model_dir / "vision_language_encoder" / "config.json")
    )
    ar_gen = parse_ar_generation_config(
        model_dir / "vision_language_encoder" / "generation_config.json", ar_config
    )
    byt5_config = parse_byt5_config(load_json_object(model_dir / "text_encoder" / "config.json"))
    dit_config = parse_dit_config(load_json_object(model_dir / "transformer" / "config.json"))
    vae_config = parse_vae_config(load_json_object(model_dir / "vae" / "config.json"))
    sched_config = parse_scheduler_config(
        load_json_object(model_dir / "scheduler" / "scheduler_config.json")
    )

    # Cross-component contract checks
    if dit_config.text_embed_dim != byt5_config.d_model:
        raise ValueError(
            f"transformer.text_embed_dim ({dit_config.text_embed_dim}) != text_encoder.d_model ({byt5_config.d_model})"
        )
    if (
        dit_config.in_channels != vae_config.latent_channels
        or dit_config.out_channels != vae_config.latent_channels
    ):
        raise ValueError("transformer latent channels must match VAE latent_channels")
    if dit_config.prior_vq_quantizer_codebook_size > ar_config.vision_vocab_size:
        raise ValueError("transformer codebook size cannot exceed AR vision_vocab_size")

    tokenizer_path = model_dir / "processor" / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"GLM-Image checkpoint is missing {tokenizer_path}")
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer_raw = parse_json_object_bytes(tokenizer_bytes, str(tokenizer_path))
    token_to_id = validate_ar_tokenizer_json(tokenizer_raw, ar_config.vocab_size)
    prompt_tokens = parse_prompt_tokens_config(model_dir / "processor", token_to_id, ar_config)
    del tokenizer_raw, token_to_id
    validate_byt5_tokenizer_dir(model_dir / "tokenizer", byt5_config)

    geometry = resolve_geometry(
        request.image_height,
        request.image_width,
        request.max_sequence_length,
        vae_scale=vae_config.spatial_scale,
        patch_size=dit_config.patch_size,
        max_image_seq_len=sched_config.max_image_seq_len,
        ar_max_pos=ar_config.max_position_embeddings,
    )

    import numpy as np

    from .ar_builder import build_ar_decoder_plan, load_ar_weights
    from .byt5_builder import build_byt5_plan, load_byt5_weights
    from .dit_builder import build_dit_plan, load_dit_weights
    from .trt_ops import bf16_array
    from .vae_builder import build_vae_decoder_plan, load_vae_decoder_weights
    from .weights import take

    writer.set_header(family="glm_image", task=request.task, backend=request.backend)

    # 1. AR language model (unified prefill + decode engine) + host embedding table
    ar_weights = load_ar_weights(model_dir / "vision_language_encoder", ar_config)
    embed_weight = take(
        ar_weights,
        "model.language_model.embed_tokens.weight",
        (ar_config.vocab_size, ar_config.hidden_size),
    )
    embed_array = (
        bf16_array(embed_weight)
        if precision == "bf16"
        else np.ascontiguousarray(embed_weight, dtype=np.float32)
    )
    with writer.open_section("ar_embeddings.bin") as section:
        section.write(memoryview(embed_array.view(np.uint8)))
    del embed_weight, embed_array

    with writer.open_section("ar_decoder.plan") as section:
        build_ar_decoder_plan(
            ar_config,
            ar_weights,
            section,
            precision=precision,
            max_seq_len=geometry.max_ar_seq_len,
            verbose=verbose,
        )
    del ar_weights

    # 2. ByT5 glyph text encoder (FP32)
    byt5_weights = load_byt5_weights(model_dir / "text_encoder", byt5_config)
    with writer.open_section("text_encoder.plan") as section:
        build_byt5_plan(
            byt5_config,
            byt5_weights,
            section,
            max_seq_len=geometry.max_glyph_seq_len,
            verbose=verbose,
        )
    del byt5_weights

    # 3. DiT denoiser (FP8 block projections when quantization="fp8")
    fp8_scales: dict[str, float] = {}
    if quantization == "fp8":
        from .quantization import recipe

        fp8_scales = recipe(dit_config.num_layers, dit_config.inner_dim)
    dit_weights = load_dit_weights(model_dir / "transformer", dit_config)
    with writer.open_section("denoiser.plan") as section:
        build_dit_plan(
            dit_config,
            dit_weights,
            section,
            precision=precision,
            latent_height=geometry.latent_height,
            latent_width=geometry.latent_width,
            max_glyph_seq_len=geometry.max_glyph_seq_len,
            verbose=verbose,
            fp8_scales=fp8_scales,
        )
    del dit_weights

    # 4. VAE decoder (FP32)
    vae_weights = load_vae_decoder_weights(model_dir / "vae", vae_config)
    with writer.open_section("vae_decoder.plan") as section:
        build_vae_decoder_plan(
            vae_config,
            vae_weights,
            section,
            latent_height=geometry.latent_height,
            latent_width=geometry.latent_width,
            verbose=verbose,
        )
    del vae_weights

    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_json(
        "runtime.json",
        {
            "format": 1,
            "tensor_parallel_size": 1,
            "precision": precision,
            "image_height": geometry.image_height,
            "image_width": geometry.image_width,
            "image_channels": vae_config.out_channels,
            "latent_channels": vae_config.latent_channels,
            "latent_height": geometry.latent_height,
            "latent_width": geometry.latent_width,
            "patch_size": dit_config.patch_size,
            "vae_scale_factor": vae_config.spatial_scale,
            "token_h": geometry.token_h,
            "token_w": geometry.token_w,
            "prev_token_h": geometry.prev_token_h,
            "prev_token_w": geometry.prev_token_w,
            "max_ar_seq_len": geometry.max_ar_seq_len,
            "max_glyph_seq_len": geometry.max_glyph_seq_len,
            "ar": {
                "vocab_size": ar_config.vocab_size,
                "vision_vocab_size": ar_config.vision_vocab_size,
                "codebook_size": dit_config.prior_vq_quantizer_codebook_size,
                "hidden_size": ar_config.hidden_size,
                "num_layers": ar_config.num_hidden_layers,
                "num_key_value_heads": ar_config.num_key_value_heads,
                "head_dim": ar_config.head_dim,
                "rotary_dim": ar_config.rotary_dim,
                "rope_theta": ar_config.rope_theta,
                "mrope_section": list(ar_config.mrope_section),
                "embed_dtype": precision,
                "bos_token": prompt_tokens.bos_token,
                "eos_token": prompt_tokens.eos_token,
                "grid_bos_token": prompt_tokens.grid_bos_token,
                "grid_eos_token": prompt_tokens.grid_eos_token,
                "bos_token_id": prompt_tokens.bos_token_id,
                "eos_token_id": prompt_tokens.eos_token_id,
                "grid_bos_token_id": prompt_tokens.grid_bos_token_id,
                "grid_eos_token_id": prompt_tokens.grid_eos_token_id,
                "default_do_sample": ar_gen.do_sample,
                "default_temperature": ar_gen.temperature,
                "default_top_p": ar_gen.top_p,
                "default_top_k": ar_gen.top_k,
            },
            "byt5": {
                "vocab_size": byt5_config.vocab_size,
                "d_model": byt5_config.d_model,
                "pad_token_id": byt5_config.pad_token_id,
                "eos_token_id": byt5_config.eos_token_id,
                "relative_attention_num_buckets": byt5_config.relative_attention_num_buckets,
                "relative_attention_max_distance": byt5_config.relative_attention_max_distance,
            },
            "scheduler": {
                "num_train_timesteps": sched_config.num_train_timesteps,
                "base_image_seq_len": sched_config.base_image_seq_len,
                "max_image_seq_len": sched_config.max_image_seq_len,
                "base_shift": sched_config.base_shift,
                "max_shift": sched_config.max_shift,
                "default_num_steps": min(DEFAULT_NUM_STEPS, sched_config.num_train_timesteps - 1),
                "default_cfg_scale": DEFAULT_CFG_SCALE,
            },
        },
    )
