# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain build(request, writer) entrypoint for the Kandinsky 6 TI2VA family."""

from __future__ import annotations

from contextlib import ExitStack
import dataclasses
import gc
import json
import math
from pathlib import Path

from . import audio_builder, text_builder, transformer_builder, vae_builder
from .checkpoint import (
    DEFAULT_NEGATIVE_PROMPT,
    MAX_PROMPT_TOKENS,
    PROMPT_TEMPLATE,
    QWEN_TEMPLATE_PREFIX_TOKENS,
    load_and_validate_checkpoint,
)
from .graph import Graph

SUPPORTED_TASKS = frozenset({"text_to_audio_video", "initial_image_text_to_audio_video"})
DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 864
DEFAULT_NUM_FRAMES = 121
DEFAULT_MAX_SEQ_LEN = 128
DEFAULT_FPS = 24.0


def build(request, writer) -> None:
    if request.backend != "trt":
        raise ValueError(f"kandinsky6 supports only backend='trt', got {request.backend!r}")
    if request.task not in SUPPORTED_TASKS:
        raise ValueError(
            f"kandinsky6 does not support task={request.task!r}; supported: {sorted(SUPPORTED_TASKS)}"
        )
    if request.precision != "bf16":
        raise NotImplementedError(
            f"kandinsky6 supports only precision='bf16', got {request.precision!r}"
        )
    if request.quantization not in (None, "none"):
        raise NotImplementedError(
            f"kandinsky6 does not support quantization={request.quantization!r}"
        )
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError("kandinsky6 supports single-GPU builds only (TP=1, CP=1)")
    if request.max_batch_size != 1:
        raise NotImplementedError(
            f"kandinsky6 requires max_batch_size=1, got {request.max_batch_size!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky6 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("kandinsky6 does not support max_prefill_tokens")
    if request.fp32_layers:
        raise NotImplementedError(
            "kandinsky6 uses fixed architectural FP32 boundaries and rejects fp32_layers"
        )
    if request.mtp_seq_len is not None:
        raise NotImplementedError("kandinsky6 does not support mtp_seq_len")
    if getattr(request, "graph_transform", None) is not None:
        raise NotImplementedError("kandinsky6 does not support graph_transform")

    model_dir = Path(request.model_dir)
    ckpt, stores, qwen_tok_bytes, clip_tok_bytes = load_and_validate_checkpoint(model_dir)

    height = DEFAULT_HEIGHT if request.image_height is None else request.image_height
    width = DEFAULT_WIDTH if request.image_width is None else request.image_width
    num_frames = (
        DEFAULT_NUM_FRAMES if request.video_num_frames is None else request.video_num_frames
    )
    max_seq_len = (
        DEFAULT_MAX_SEQ_LEN if request.max_sequence_length is None else request.max_sequence_length
    )

    if (
        type(height) is not int
        or type(width) is not int
        or type(num_frames) is not int
        or type(max_seq_len) is not int
    ):
        raise ValueError(
            "image_height, image_width, video_num_frames, and max_sequence_length must be integers"
        )
    spatial_multiple = ckpt.vae.spatial_compression_ratio * max(
        ckpt.transformer.patch_size[1], ckpt.transformer.patch_size[2]
    )
    height_multiple = math.lcm(
        spatial_multiple, ckpt.vae.spatial_compression_ratio * ckpt.transformer.patch_size[1]
    )
    width_multiple = math.lcm(
        spatial_multiple, ckpt.vae.spatial_compression_ratio * ckpt.transformer.patch_size[2]
    )
    min_spatial = max(16, 2 * ckpt.vae.spatial_compression_ratio)
    if (
        height < max(height_multiple, min_spatial)
        or width < max(width_multiple, min_spatial)
        or height % height_multiple != 0
        or width % width_multiple != 0
    ):
        raise ValueError(
            f"image_height ({height}) must be a positive multiple of {height_multiple} and image_width ({width}) of {width_multiple}"
        )
    if height > 1024 or width > 1024:
        raise ValueError(
            f"image_height ({height}) and image_width ({width}) exceed maximum supported 1024"
        )
    latent_hw = (height // ckpt.vae.spatial_compression_ratio) * (
        width // ckpt.vae.spatial_compression_ratio
    )
    if latent_hw > 8192:
        raise ValueError(
            f"Latent spatial grid ({latent_hw} tokens) exceeds maximum supported 8192 for 3D VAE mid-block attention"
        )
    if (
        num_frames < 1
        or (num_frames - 1) % ckpt.vae.temporal_compression_ratio != 0
        or num_frames > 241
    ):
        raise ValueError(
            f"video_num_frames ({num_frames}) must satisfy (num_frames - 1) % {ckpt.vae.temporal_compression_ratio} == 0 in [1, 241]"
        )
    if not (1 <= max_seq_len <= MAX_PROMPT_TOKENS):
        raise ValueError(f"max_sequence_length ({max_seq_len}) must be in [1, {MAX_PROMPT_TOKENS}]")

    num_latent_frames = (num_frames - 1) // ckpt.vae.temporal_compression_ratio + 1
    latent_height = height // ckpt.vae.spatial_compression_ratio
    latent_width = width // ckpt.vae.spatial_compression_ratio
    if not (1 <= latent_height <= 256 and 1 <= latent_width <= 256):
        raise ValueError(
            f"Latent spatial dimensions ({latent_height}x{latent_width}) must each be in [1, 256]"
        )
    pt, ph, pw = ckpt.transformer.patch_size
    hp = latent_height // ph
    wp = latent_width // pw
    # Kandinsky 6 RoPE3D defines max_pos = (128, 128, 128) on patchified axes (including +1 tail frame).
    if num_latent_frames + 1 > 128 or hp > 128 or wp > 128:
        raise ValueError("Patchified grid exceeds Kandinsky6RoPE3D max_pos (128, 128, 128)")

    audio_latent_len = math.ceil(
        num_frames / DEFAULT_FPS * ckpt.audio_vae.sample_rate / ckpt.audio_vae.latent_hop_length
    )
    if audio_latent_len < 1 or audio_latent_len > 2048:
        raise ValueError(
            f"Derived audio_latent_len={audio_latent_len} exceeds Kandinsky6RoPE1D max_pos=2048"
        )
    if max_seq_len > 2048:
        raise ValueError("max_sequence_length exceeds Kandinsky6RoPE1D max_pos=2048")

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    writer.set_header(family="kandinsky6", task=request.task, backend=request.backend)
    if hasattr(writer, "record_build"):
        writer.record_build(request)

    qwen_full_seq = max_seq_len + QWEN_TEMPLATE_PREFIX_TOKENS
    qwen_chunks = text_builder.qwen_chunk_ranges(ckpt.qwen.num_hidden_layers)
    dit_chunks = transformer_builder.dit_chunk_ranges(ckpt.transformer.num_visual_blocks)
    min_vis_tokens = num_latent_frames * hp * wp
    max_vis_tokens = (num_latent_frames + 1) * hp * wp
    if max_vis_tokens * max(ckpt.transformer.model_dim, ckpt.transformer.ff_dim) > (1 << 29):
        raise ValueError(
            f"Derived max visual token activation volume ({max_vis_tokens} tokens x {ckpt.transformer.ff_dim}) exceeds 512M-element single-GPU bound"
        )
    vae_tile_lengths = vae_builder.required_decoder_tile_lengths(
        num_latent_frames, ckpt.vae.temporal_compression_ratio
    )
    cur_audio_samples = audio_latent_len * 2
    for up_r in ckpt.vocoder.upsample_rates:
        cur_audio_samples *= up_r
    runtime_doc = {
        "version": 1,
        "family": "kandinsky6",
        "task": request.task,
        "precision": "bf16",
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "num_latent_frames": num_latent_frames,
        "latent_height": latent_height,
        "latent_width": latent_width,
        "audio_latent_length": audio_latent_len,
        "audio_samples": cur_audio_samples,
        "default_fps": DEFAULT_FPS,
        "default_steps": ckpt.scheduler.n_grid,
        "default_guidance_scale": 1.0,
        "max_sequence_length": max_seq_len,
        "qwen_template_prefix_tokens": QWEN_TEMPLATE_PREFIX_TOKENS,
        "prompt_template": PROMPT_TEMPLATE,
        "default_negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "qwen_chunks": len(qwen_chunks),
        "dit_chunks": len(dit_chunks),
        "vae_decoder_tile_lengths": vae_tile_lengths,
        "vocoder_stages": len(ckpt.vocoder.upsample_rates),
        "vocoder_initial_channel": ckpt.vocoder.upsample_initial_channel,
        "vocoder_upsample_rates": list(ckpt.vocoder.upsample_rates),
        "qwen": dataclasses.asdict(ckpt.qwen),
        "clip": dataclasses.asdict(ckpt.clip),
        "transformer": dataclasses.asdict(ckpt.transformer),
        "vae": dataclasses.asdict(ckpt.vae),
        "audio_vae": dataclasses.asdict(ckpt.audio_vae),
        "scheduler": dataclasses.asdict(ckpt.scheduler),
    }
    runtime_json_bytes = json.dumps(runtime_doc, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    # Include tokenizer, runtime metadata, and the runtime's 1 MiB `kMaxRuntimeJsonBytes`
    # provenance cap in the 40 GiB cumulative section budget checked by `trtmc_create_family`.
    provenance_cap_bytes = 1 * (1 << 20)
    max_single_plan_bytes = 8 * (1 << 30)
    max_total_section_bytes = 40 * (1 << 30)
    total_section_bytes = (
        len(qwen_tok_bytes) + len(clip_tok_bytes) + len(runtime_json_bytes) + provenance_cap_bytes
    )
    if total_section_bytes > max_total_section_bytes:
        raise RuntimeError(
            f"Metadata and reserved provenance sections ({total_section_bytes} bytes) exceed 40 GiB bundle limit"
        )

    def emit_plan(section_name: str, store_name: str, populate_fn, *, opt_level: int = 2) -> None:
        nonlocal total_section_bytes
        graph = Graph(stores[store_name], logger, opt_level=opt_level)
        populate_fn(graph)
        with writer.open_section(section_name) as stream:
            plan_bytes = graph.save(stream)
        if plan_bytes <= 0 or plan_bytes > max_single_plan_bytes:
            raise RuntimeError(
                f"Serialized plan {section_name} size ({plan_bytes} bytes) exceeds 8 GiB runtime limit"
            )
        total_section_bytes += plan_bytes
        if total_section_bytes > max_total_section_bytes:
            raise RuntimeError(
                f"Cumulative bundle section bytes ({total_section_bytes}) exceed 40 GiB runtime limit"
            )
        del graph
        gc.collect()

    with ExitStack() as stack:
        for store in stores.values():
            store.open_readers(stack)

        # 1. Qwen2.5-VL text encoder
        emit_plan(
            "qwen.embed.plan",
            "text_encoder",
            lambda g: text_builder.populate_qwen_embed(g, ckpt.qwen, qwen_full_seq),
        )
        for idx, (l_start, l_end) in enumerate(qwen_chunks):
            is_last = idx == len(qwen_chunks) - 1
            emit_plan(
                f"qwen.chunk.{idx}.plan",
                "text_encoder",
                lambda g, s=l_start, e=l_end, last=is_last: text_builder.populate_qwen_chunk(
                    g, ckpt.qwen, qwen_full_seq, s, e, apply_final_norm=last
                ),
            )

        # 2. CLIP pooled text encoder
        emit_plan(
            "clip.plan",
            "text_encoder_2",
            lambda g: text_builder.populate_clip_encoder(g, ckpt.clip, stores["text_encoder_2"]),
        )

        # 3. Kandinsky 6 multimodal DiT
        emit_plan(
            "dit.text.plan",
            "transformer",
            lambda g: transformer_builder.populate_dit_text(g, ckpt.transformer, max_seq_len),
            opt_level=3,
        )
        emit_plan(
            "dit.in.plan",
            "transformer",
            lambda g: transformer_builder.populate_dit_input(
                g,
                ckpt.transformer,
                num_latent_frames,
                num_latent_frames + 1,
                latent_height,
                latent_width,
                audio_latent_len,
            ),
            opt_level=3,
        )
        for idx, (b_start, b_end) in enumerate(dit_chunks):
            emit_plan(
                f"dit.block.{idx}.plan",
                "transformer",
                lambda g, s=b_start, e=b_end: transformer_builder.populate_dit_block_chunk(
                    g,
                    ckpt.transformer,
                    s,
                    e,
                    min_vis_tokens,
                    max_vis_tokens,
                    audio_latent_len,
                    max_seq_len,
                ),
                opt_level=3,
            )
        emit_plan(
            "dit.out.plan",
            "transformer",
            lambda g: transformer_builder.populate_dit_output(
                g, ckpt.transformer, min_vis_tokens, max_vis_tokens, audio_latent_len
            ),
            opt_level=3,
        )

        # 4. HunyuanVideo 3D VAE encoder (initial image) + temporal-tiled decoder
        emit_plan(
            "vae.encoder.plan",
            "vae",
            lambda g: vae_builder.populate_vae_image_encoder(g, ckpt.vae, height, width),
        )
        for tile_len in vae_tile_lengths:
            emit_plan(
                f"vae.decoder.{tile_len}.plan",
                "vae",
                lambda g, tl=tile_len: vae_builder.populate_vae_decoder_tile(
                    g, ckpt.vae, tl, latent_height, latent_width
                ),
            )

        # 5. MMAudioVAE mel decoder + BigVGAN vocoder stages
        emit_plan(
            "audio_vae.decoder.plan",
            "audio_vae",
            lambda g: audio_builder.populate_audio_vae_decoder(g, ckpt.audio_vae, audio_latent_len),
        )
        cur_frames = audio_latent_len * 2
        n_voc_stages = len(ckpt.vocoder.upsample_rates)
        for stg in range(n_voc_stages):
            emit_plan(
                f"vocoder.stage.{stg}.plan",
                "vocoder",
                lambda g, s=stg, fr=cur_frames: audio_builder.populate_vocoder_pre_and_stage(
                    g,
                    ckpt.vocoder,
                    s,
                    fr,
                    include_pre=(s == 0),
                    include_post=(s == n_voc_stages - 1),
                ),
            )
            cur_frames *= ckpt.vocoder.upsample_rates[stg]

    assert cur_frames == cur_audio_samples
    writer.add_bytes("qwen_tokenizer.json", qwen_tok_bytes)
    writer.add_bytes("clip_tokenizer.json", clip_tok_bytes)
    writer.add_bytes("runtime.json", runtime_json_bytes)
