# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CogView4 family bundle builder (``text_to_image``).

Checkpoint layout (diffusers ``CogView4Pipeline``):
  text_encoder:  GlmModel (40-layer causal GQA encoder; pipeline consumes hidden_states[-2])
  tokenizer:     PreTrainedTokenizerFast (GLM ByteLevel BPE + [gMASK] <sop> TemplateProcessing)
  transformer:   CogView4Transformer2DModel (28-layer joint DiT denoiser)
  vae:           AutoencoderKL (16-channel decoder, FP32)
  scheduler:     FlowMatchEulerDiscreteScheduler (linear dynamic time shift)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    DEFAULT_CFG_SCALE,
    DEFAULT_NUM_STEPS,
    PROMPT_PAD_MULTIPLE,
    compute_t2i_schedule,
    load_json_object,
    parse_dit_config,
    parse_scheduler_config,
    parse_text_encoder_config,
    parse_vae_config,
    resolve_geometry,
    validate_model_index,
    validate_tokenizer_dir,
)

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one CogView4 text-to-image bundle."""
    if request.task != "text_to_image":
        raise ValueError("cogview4 supports only task=text_to_image")
    if request.backend != "trt":
        raise ValueError("cogview4 supports only backend=trt")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError(f"cogview4 supports precision bf16 or fp32, got {request.precision!r}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cogview4 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cogview4 does not support max_prefill_tokens")
    if request.video_num_frames is not None:
        raise NotImplementedError("cogview4 does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("cogview4 supports only max_batch_size=1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("cogview4 does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("cogview4 does not support context parallelism")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("cogview4 does not support quantization")
    if request.fp32_layers:
        raise NotImplementedError("cogview4 does not support fp32_layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("cogview4 does not support MTP speculative decoding")

    model_dir = Path(request.model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"CogView4 checkpoint directory not found: {model_dir}")
    precision = str(request.precision)
    verbose = bool(request.verbose)

    validate_model_index(load_json_object(model_dir / "model_index.json", root_dir=model_dir))
    text_config = parse_text_encoder_config(
        load_json_object(model_dir / "text_encoder" / "config.json", root_dir=model_dir)
    )
    elem_bytes = 2 if precision == "bf16" else 4
    expected_embed_bytes = text_config.vocab_size * text_config.hidden_size * elem_bytes
    if expected_embed_bytes > (16 << 30):
        raise ValueError(
            f"cogview4 text_embeddings.bin ({expected_embed_bytes} bytes) exceeds 16 GiB runtime limit"
        )
    dit_config = parse_dit_config(
        load_json_object(model_dir / "transformer" / "config.json", root_dir=model_dir)
    )
    vae_config = parse_vae_config(
        load_json_object(model_dir / "vae" / "config.json", root_dir=model_dir)
    )
    sched_config = parse_scheduler_config(
        load_json_object(model_dir / "scheduler" / "scheduler_config.json", root_dir=model_dir)
    )

    if dit_config.text_embed_dim != text_config.hidden_size:
        raise ValueError(
            f"transformer.text_embed_dim ({dit_config.text_embed_dim}) != "
            f"text_encoder.hidden_size ({text_config.hidden_size})"
        )
    if (
        dit_config.in_channels != vae_config.latent_channels
        or dit_config.out_channels != vae_config.latent_channels
    ):
        raise ValueError("transformer latent channels must match VAE latent_channels")

    tokenizer_bytes, tok_contract = validate_tokenizer_dir(
        model_dir / "tokenizer", text_config, root_dir=model_dir
    )
    template_fixed_tokens = len(tok_contract.prefix_token_ids) + len(tok_contract.suffix_token_ids)
    geometry = resolve_geometry(
        request.image_height,
        request.image_width,
        request.max_sequence_length,
        dit_config=dit_config,
        vae_scale=vae_config.spatial_scale,
        text_max_pos=text_config.max_position_embeddings,
        template_fixed_tokens=template_fixed_tokens,
    )
    default_steps = min(DEFAULT_NUM_STEPS, sched_config.num_train_timesteps)
    compute_t2i_schedule(default_steps, geometry.image_seq_len, sched_config)

    import numpy as np

    from .dit_builder import build_dit_plan, load_dit_weights
    from .text_encoder_builder import build_text_encoder_plan, load_text_encoder_weights
    from .vae_builder import build_vae_decoder_plan, load_vae_decoder_weights
    from .weights import take, to_bf16_checked

    writer.set_header(family="cogview4", task=request.task, backend=request.backend)

    # 1. GlmModel text encoder (hidden_states[-2]) + host token embedding table
    text_weights = load_text_encoder_weights(
        model_dir / "text_encoder", text_config, root_dir=model_dir
    )
    embed_weight = take(
        text_weights, "embed_tokens.weight", (text_config.vocab_size, text_config.hidden_size)
    )
    if precision == "bf16":
        embed_array = to_bf16_checked(embed_weight)
    else:
        embed_array = np.ascontiguousarray(embed_weight, dtype=np.float32)
        if not np.all(np.isfinite(embed_array)):
            raise ValueError("cogview4 embed_tokens.weight contains NaN or Inf in FP32")
    if embed_array.nbytes > (16 << 30):
        raise ValueError(
            f"cogview4 text_embeddings.bin ({embed_array.nbytes} bytes) exceeds 16 GiB runtime limit"
        )
    with writer.open_section("text_embeddings.bin") as section:
        section.write(memoryview(embed_array.view(np.uint8)))
    del embed_weight, embed_array

    with writer.open_section("text_encoder.plan") as section:
        build_text_encoder_plan(
            text_config,
            text_weights,
            section,
            precision=precision,
            max_seq_len=geometry.max_padded_seq_len,
            verbose=verbose,
        )
    del text_weights

    # 2. CogView4Transformer2DModel DiT denoiser
    dit_weights = load_dit_weights(model_dir / "transformer", dit_config, root_dir=model_dir)
    with writer.open_section("denoiser.plan") as section:
        build_dit_plan(
            dit_config,
            dit_weights,
            section,
            precision=precision,
            latent_height=geometry.latent_height,
            latent_width=geometry.latent_width,
            max_text_seq_len=geometry.max_padded_seq_len,
            verbose=verbose,
        )
    del dit_weights

    # 3. AutoencoderKL VAE decoder (FP32)
    vae_weights = load_vae_decoder_weights(model_dir / "vae", vae_config, root_dir=model_dir)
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
            "max_sequence_length": geometry.max_sequence_length,
            "max_padded_seq_len": geometry.max_padded_seq_len,
            "prompt_pad_multiple": PROMPT_PAD_MULTIPLE,
            "text_encoder": {
                "vocab_size": text_config.vocab_size,
                "hidden_size": text_config.hidden_size,
                "embed_dtype": precision,
                "pad_token_id": text_config.pad_token_id,
                "prefix_token_ids": list(tok_contract.prefix_token_ids),
                "suffix_token_ids": list(tok_contract.suffix_token_ids),
            },
            "scheduler": {
                "num_train_timesteps": sched_config.num_train_timesteps,
                "base_image_seq_len": sched_config.base_image_seq_len,
                "max_image_seq_len": sched_config.max_image_seq_len,
                "base_shift": sched_config.base_shift,
                "max_shift": sched_config.max_shift,
                "default_num_steps": default_steps,
                "default_cfg_scale": DEFAULT_CFG_SCALE,
            },
        },
    )
