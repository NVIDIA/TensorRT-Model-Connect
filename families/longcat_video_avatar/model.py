# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain build(request, writer) entrypoint for the LongCat-Video-Avatar 1.6 family."""

from __future__ import annotations

from contextlib import ExitStack
import gc
import json
from pathlib import Path

from . import text_builder, transformer_builder, vae_builder, whisper_builder
from .checkpoint import (
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MIX_ALPHA,
    DEFAULT_MIX_STEPS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_NUM_STEPS,
    DEFAULT_WIDTH,
    MAX_HEIGHT,
    MAX_NUM_FRAMES,
    MAX_WIDTH,
    compute_mel_filterbank_slaney,
    load_and_validate_checkpoint,
)
from .quantization import SUPPORTED_QUANTIZATIONS, make_quant_context

SUPPORTED_TASKS = frozenset({"audio_image_text_to_video"})


def _validate_runtime_config(cfg: dict[str, object]) -> None:
    """Validate emitted runtime.json against the exact C++ runtime_config.cpp contract."""
    int_bounds = {
        "height": (16, 2048),
        "width": (16, 2048),
        "num_frames": (5, 481),
        "num_latent_frames": (2, 121),
        "h_lat": (2, 256),
        "w_lat": (2, 256),
        "default_num_steps": (1, 200),
        "distill_mix_steps": (0, 200),
        "num_train_timesteps": (10, 10000),
        "max_sequence_length": (16, 512),
        "umt5_vocab_size": (16, 1000000),
        "umt5_d_model": (16, 16384),
        "umt5_chunks": (1, 32),
        "whisper_d_model": (16, 8192),
        "whisper_num_mel_bins": (16, 512),
        "whisper_max_source_positions": (16, 4096),
        "whisper_sampling_rate": (8000, 48000),
        "whisper_n_fft": (64, 4096),
        "whisper_hop_length": (16, 2048),
        "whisper_chunk_length_s": (1, 120),
        "audio_window": (1, 17),
        "audio_blocks": (5, 5),
        "audio_channels": (16, 8192),
        "audio_context_tokens": (1, 256),
        "audio_output_dim": (16, 8192),
        "vae_z_dim": (4, 128),
        "vae_base_dim": (8, 256),
        "vae_num_res_blocks": (1, 8),
        "vae_scale_temporal": (2, 16),
        "vae_scale_spatial": (1, 32),
        "vae_decoder_caches": (1, 128),
        "dit_hidden_size": (32, 16384),
        "dit_adaln_tembed_dim": (16, 4096),
        "dit_chunks": (1, 64),
    }
    for key, (lo, hi) in int_bounds.items():
        val = cfg.get(key)
        if type(val) is not int or val < lo or val > hi:
            raise ValueError(f"runtime.json field {key}={val!r} outside loader range [{lo}, {hi}]")

    vocab_size = int(cfg["umt5_vocab_size"])  # type: ignore[arg-type]
    for key in ("umt5_eos_id", "umt5_pad_id"):
        val = cfg.get(key)
        if type(val) is not int or val < 0 or val >= vocab_size:
            raise ValueError(f"runtime.json field {key}={val!r} outside [0, {vocab_size})")

    float_bounds = {
        "fps": (1.0, 120.0),
        "distill_mix_alpha": (0.0, 1.0),
        "flow_shift": (0.01, 100.0),
    }
    for key, (lo, hi) in float_bounds.items():
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"runtime.json field {key}={val!r} must be numeric")
        fval = float(val)
        if not (lo <= fval <= hi):
            raise ValueError(f"runtime.json field {key}={fval!r} outside loader range [{lo}, {hi}]")

    patch = cfg.get("dit_patch_size")
    if (
        not isinstance(patch, list)
        or len(patch) != 3
        or any(type(v) is not int or v < 1 or v > 16 for v in patch)
        or patch[0] != 1
    ):
        raise ValueError(f"runtime.json dit_patch_size={patch!r} invalid for loader")

    dim_mult = cfg.get("vae_dim_mult")
    if (
        not isinstance(dim_mult, list)
        or not (2 <= len(dim_mult) <= 6)
        or any(type(v) is not int or v < 1 or v > 16 for v in dim_mult)
    ):
        raise ValueError(f"runtime.json vae_dim_mult={dim_mult!r} invalid for loader")
    temp_ds = cfg.get("vae_temperal_downsample")
    if (
        not isinstance(temp_ds, list)
        or len(temp_ds) != len(dim_mult) - 1
        or any(type(v) is not bool for v in temp_ds)
    ):
        raise ValueError(f"runtime.json vae_temperal_downsample={temp_ds!r} invalid for loader")
    if int(cfg["vae_base_dim"]) % 2 != 0:  # type: ignore[arg-type]
        raise ValueError("runtime.json vae_base_dim must be even")
    if int(cfg["audio_window"]) % 2 != 1:  # type: ignore[arg-type]
        raise ValueError("runtime.json audio_window must be odd")
    if int(cfg["vae_scale_spatial"]) != (1 << (len(dim_mult) - 1)):  # type: ignore[arg-type]
        raise ValueError("runtime.json vae_scale_spatial disagrees with vae_dim_mult")
    if int(cfg["vae_scale_temporal"]) != (1 << sum(1 for v in temp_ds if v)):  # type: ignore[arg-type]
        raise ValueError("runtime.json vae_scale_temporal disagrees with vae_temperal_downsample")

    # Cross-field constraints matching runtime_config.cpp
    if int(cfg["num_frames"]) != 1 + (int(cfg["num_latent_frames"]) - 1) * int(  # type: ignore[arg-type]
        cfg["vae_scale_temporal"]  # type: ignore[arg-type]
    ):
        raise ValueError(
            "runtime.json num_frames disagrees with num_latent_frames and vae_scale_temporal"
        )
    if int(cfg["height"]) != int(cfg["h_lat"]) * int(cfg["vae_scale_spatial"]) or int(  # type: ignore[arg-type]
        cfg["width"]  # type: ignore[arg-type]
    ) != int(cfg["w_lat"]) * int(cfg["vae_scale_spatial"]):  # type: ignore[arg-type]
        raise ValueError(
            "runtime.json height/width disagree with h_lat/w_lat and vae_scale_spatial"
        )
    if int(cfg["h_lat"]) % patch[1] != 0 or int(cfg["w_lat"]) % patch[2] != 0:  # type: ignore[arg-type]
        raise ValueError("runtime.json h_lat/w_lat must be divisible by dit_patch_size")
    if int(cfg["distill_mix_steps"]) > int(cfg["default_num_steps"]):  # type: ignore[arg-type]
        raise ValueError("runtime.json distill_mix_steps exceeds default_num_steps")
    if int(cfg["whisper_n_fft"]) % 2 != 0:  # type: ignore[arg-type]
        raise ValueError("runtime.json whisper_n_fft must be even")
    if int(cfg["whisper_chunk_length_s"]) * int(cfg["whisper_sampling_rate"]) != int(  # type: ignore[arg-type]
        cfg["whisper_max_source_positions"]  # type: ignore[arg-type]
    ) * 2 * int(cfg["whisper_hop_length"]):  # type: ignore[arg-type]
        raise ValueError(
            "runtime.json Whisper mel chunk/hop/max_source_positions geometry mismatch"
        )
    if int(cfg["audio_channels"]) != int(cfg["whisper_d_model"]):  # type: ignore[arg-type]
        raise ValueError("runtime.json audio_channels must match whisper_d_model")
    mel_bytes = (int(cfg["whisper_n_fft"]) // 2 + 1) * int(cfg["whisper_num_mel_bins"]) * 4  # type: ignore[arg-type]
    if mel_bytes > 4 * 1024 * 1024:
        raise ValueError(
            f"runtime.json Whisper mel filterbank size ({mel_bytes} bytes) exceeds 4 MiB loader limit"
        )

    from .checkpoint import WanVaeConfig

    vae_cfg = WanVaeConfig(
        base_dim=int(cfg["vae_base_dim"]),  # type: ignore[arg-type]
        z_dim=int(cfg["vae_z_dim"]),  # type: ignore[arg-type]
        dim_mult=tuple(dim_mult),
        num_res_blocks=int(cfg["vae_num_res_blocks"]),  # type: ignore[arg-type]
        temperal_downsample=tuple(temp_ds),
        scale_factor_temporal=int(cfg["vae_scale_temporal"]),  # type: ignore[arg-type]
        scale_factor_spatial=int(cfg["vae_scale_spatial"]),  # type: ignore[arg-type]
        latents_mean=(0.0,) * int(cfg["vae_z_dim"]),  # type: ignore[arg-type]
        latents_std=(1.0,) * int(cfg["vae_z_dim"]),  # type: ignore[arg-type]
    )
    cache_shapes = vae_builder.compute_vae_decoder_cache_shapes(
        vae_cfg,
        int(cfg["height"]),
        int(cfg["width"]),  # type: ignore[arg-type]
    )
    if int(cfg["vae_decoder_caches"]) != len(cache_shapes):  # type: ignore[arg-type]
        raise ValueError("runtime.json vae_decoder_caches disagrees with Wan VAE topology")
    max_per_tensor = 256 * 1024 * 1024
    max_total = 3 * 1024 * 1024 * 1024
    total_elems = 0
    for shape in cache_shapes:
        elems = shape[0] * shape[1] * shape[2] * shape[3] * shape[4]
        if elems > max_per_tensor:
            raise ValueError(f"runtime.json VAE cache shape {shape} exceeds per-tensor budget")
        total_elems += elems
    if total_elems > max_total:
        raise ValueError(f"runtime.json total VAE cache elements ({total_elems}) exceeds budget")


def _plan_chunk_ranges(total_layers: int, layers_per_chunk: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < total_layers:
        end = min(total_layers, start + layers_per_chunk)
        ranges.append((start, end))
        start = end
    return ranges


_MAX_BUNDLE_SECTIONS = 64
_MAX_SINGLE_PLAN_BYTES = 8 * 1024 * 1024 * 1024
_MAX_CUMULATIVE_BUNDLE_BYTES = 64 * 1024 * 1024 * 1024
# The writer appends trtmc.provenance.json in finish(); the native loader caps it at 1 MiB.
_PROVENANCE_RESERVE_BYTES = 1024 * 1024


class _BundleByteBudget:
    """Enforce native plugin.cpp per-plan (8 GiB) and cumulative (64 GiB) section limits."""

    def __init__(
        self,
        *,
        max_plan_bytes: int = _MAX_SINGLE_PLAN_BYTES,
        max_total_bytes: int = _MAX_CUMULATIVE_BUNDLE_BYTES - _PROVENANCE_RESERVE_BYTES,
    ) -> None:
        self.max_plan_bytes = max_plan_bytes
        self.max_total_bytes = max_total_bytes
        self.total_bytes = 0

    def record(self, name: str, nbytes: int, *, is_plan: bool = False) -> None:
        if nbytes < 0:
            raise ValueError(f"Bundle section {name!r} reported negative byte count ({nbytes})")
        if is_plan and nbytes > self.max_plan_bytes:
            raise ValueError(
                f"Serialized plan section {name!r} ({nbytes} bytes) exceeds native loader "
                f"limit of {self.max_plan_bytes} bytes"
            )
        if self.total_bytes + nbytes > self.max_total_bytes:
            raise ValueError(
                f"Cumulative bundle size ({self.total_bytes + nbytes} bytes after {name!r}) "
                f"exceeds native loader limit of {self.max_total_bytes} bytes"
            )
        self.total_bytes += nbytes


def build(request, writer) -> None:
    if request.backend != "trt":
        raise ValueError(
            f"longcat_video_avatar supports only backend='trt', got {request.backend!r}"
        )
    if request.task not in SUPPORTED_TASKS:
        raise ValueError(
            f"longcat_video_avatar does not support task={request.task!r}; "
            f"supported: {sorted(SUPPORTED_TASKS)}"
        )
    if request.precision != "bf16":
        raise NotImplementedError(
            f"longcat_video_avatar supports only precision='bf16', got {request.precision!r}"
        )
    quantization = "none" if request.quantization is None else request.quantization
    if quantization not in ("none", *SUPPORTED_QUANTIZATIONS):
        raise NotImplementedError(
            f"longcat_video_avatar does not support quantization={request.quantization!r}; "
            f"supported: none, {', '.join(SUPPORTED_QUANTIZATIONS)}"
        )
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError(
            "longcat_video_avatar supports single-GPU builds only (TP=1, CP=1)"
        )
    if request.max_batch_size != 1:
        raise NotImplementedError(
            f"longcat_video_avatar requires max_batch_size=1, got {request.max_batch_size!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("longcat_video_avatar does not support dynamic_kv_cache")
    if request.fp32_layers:
        raise NotImplementedError(
            "longcat_video_avatar uses fixed architectural FP32 boundaries and rejects fp32_layers"
        )
    if request.mtp_seq_len is not None:
        raise NotImplementedError("longcat_video_avatar does not support mtp_seq_len")
    if getattr(request, "graph_transform", None) is not None:
        raise NotImplementedError("longcat_video_avatar does not support graph_transform")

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
    if height < 16 or height > MAX_HEIGHT:
        raise ValueError(f"image_height ({height}) must lie in [16, {MAX_HEIGHT}]")
    if width < 16 or width > MAX_WIDTH:
        raise ValueError(f"image_width ({width}) must lie in [16, {MAX_WIDTH}]")
    if num_frames < 5 or num_frames > MAX_NUM_FRAMES:
        raise ValueError(f"video_num_frames ({num_frames}) must lie in [5, {MAX_NUM_FRAMES}]")
    if max_seq_len < 16 or max_seq_len > 512:
        raise ValueError(f"max_sequence_length ({max_seq_len}) must be in [16, 512]")

    model_dir = Path(request.model_dir)
    ckpt, stores, tokenizer_bytes = load_and_validate_checkpoint(model_dir)

    with ExitStack() as stack:
        for store in stores.values():
            stack.enter_context(store)

        h_mult = ckpt.vae.scale_factor_spatial * ckpt.dit.patch_size[1]
        w_mult = ckpt.vae.scale_factor_spatial * ckpt.dit.patch_size[2]
        if height < h_mult or width < w_mult or height % h_mult != 0 or width % w_mult != 0:
            raise ValueError(
                f"image_height ({height}) must be a positive multiple of {h_mult} and "
                f"image_width ({width}) must be a positive multiple of {w_mult}"
            )
        t_scale = ckpt.vae.scale_factor_temporal
        if num_frames < 1 + t_scale or (num_frames - 1) % t_scale != 0:
            raise ValueError(
                f"video_num_frames ({num_frames}) must satisfy (num_frames - 1) % {t_scale} == 0 "
                f"and num_frames >= {1 + t_scale}"
            )

        num_latent_frames = 1 + (num_frames - 1) // t_scale
        h_lat = height // ckpt.vae.scale_factor_spatial
        w_lat = width // ckpt.vae.scale_factor_spatial

        umt5_ranges = _plan_chunk_ranges(ckpt.umt5.num_layers, 12)
        dit_ranges = _plan_chunk_ranges(ckpt.dit.depth, 8)
        # 11 fixed family sections (runtime.json, tokenizer.json, whisper_mel_filters.bin,
        # umt5.embed.bf16, whisper.encoder, vae.{encoder,decoder.first,decoder.step},
        # dit.{cond,in,out}) + 1 provenance section written by record_build().
        total_sections = 12 + len(umt5_ranges) + len(dit_ranges)
        if total_sections > 64:
            raise ValueError(
                f"LongCat-Video-Avatar topology requires {total_sections} bundle sections "
                f"(umt5_chunks={len(umt5_ranges)}, dit_chunks={len(dit_ranges)}), "
                "which exceeds the native loader limit of 64 sections"
            )
        vae_cache_count = vae_builder.count_vae_decoder_caches(ckpt.vae)
        quant = None
        if quantization != "none":
            dit_store = stores["dit"]
            ffn_dim = int(dit_store.meta("blocks.0.ffn.w1.weight")[1][0])
            quant = make_quant_context(
                quantization,
                hidden_size=ckpt.dit.hidden_size,
                depth=ckpt.dit.depth,
                ffn_dim=ffn_dim,
                has_weight=dit_store.has,
            )

        import tensorrt as trt

        logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
        writer.set_header(family="longcat_video_avatar", task=request.task, backend=request.backend)
        if hasattr(writer, "record_build"):
            writer.record_build(request)

        runtime_config = {
            "schema_version": 1,
            "family": "longcat_video_avatar",
            "task": request.task,
            "precision": "bf16",
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_latent_frames": num_latent_frames,
            "h_lat": h_lat,
            "w_lat": w_lat,
            "fps": DEFAULT_FPS,
            "default_num_steps": DEFAULT_NUM_STEPS,
            "distill_mix_steps": DEFAULT_MIX_STEPS,
            "distill_mix_alpha": DEFAULT_MIX_ALPHA,
            "num_train_timesteps": ckpt.scheduler.num_train_timesteps,
            "flow_shift": ckpt.scheduler.shift,
            "max_sequence_length": max_seq_len,
            "umt5_vocab_size": ckpt.umt5.vocab_size,
            "umt5_d_model": ckpt.umt5.d_model,
            "umt5_eos_id": ckpt.umt5.eos_token_id,
            "umt5_pad_id": ckpt.umt5.pad_token_id,
            "umt5_chunks": len(umt5_ranges),
            "whisper_d_model": ckpt.whisper.d_model,
            "whisper_num_mel_bins": ckpt.whisper.num_mel_bins,
            "whisper_max_source_positions": ckpt.whisper.max_source_positions,
            "whisper_sampling_rate": ckpt.whisper.sampling_rate,
            "whisper_n_fft": ckpt.whisper.n_fft,
            "whisper_hop_length": ckpt.whisper.hop_length,
            "whisper_chunk_length_s": ckpt.whisper.chunk_length_s,
            "audio_window": ckpt.dit.audio_window,
            "audio_blocks": ckpt.dit.audio_blocks,
            "audio_channels": ckpt.dit.audio_channels,
            "audio_context_tokens": ckpt.dit.audio_context_tokens,
            "audio_output_dim": ckpt.dit.audio_output_dim,
            "vae_z_dim": ckpt.vae.z_dim,
            "vae_base_dim": ckpt.vae.base_dim,
            "vae_dim_mult": list(ckpt.vae.dim_mult),
            "vae_num_res_blocks": ckpt.vae.num_res_blocks,
            "vae_temperal_downsample": list(ckpt.vae.temperal_downsample),
            "vae_scale_temporal": ckpt.vae.scale_factor_temporal,
            "vae_scale_spatial": ckpt.vae.scale_factor_spatial,
            "vae_decoder_caches": vae_cache_count,
            "dit_hidden_size": ckpt.dit.hidden_size,
            "dit_adaln_tembed_dim": ckpt.dit.adaln_tembed_dim,
            "dit_patch_size": list(ckpt.dit.patch_size),
            "dit_chunks": len(dit_ranges),
        }
        _validate_runtime_config(runtime_config)

        mel_filters = compute_mel_filterbank_slaney(
            num_frequency_bins=ckpt.whisper.n_fft // 2 + 1,
            num_mel_filters=ckpt.whisper.num_mel_bins,
            sampling_rate=ckpt.whisper.sampling_rate,
        )

        budget = _BundleByteBudget()
        rt_bytes = json.dumps(runtime_config, indent=2, sort_keys=True).encode("utf-8")
        mel_bytes = mel_filters.tobytes()
        writer.add_bytes("runtime.json", rt_bytes)
        budget.record("runtime.json", len(rt_bytes))
        writer.add_bytes("tokenizer.json", tokenizer_bytes)
        budget.record("tokenizer.json", len(tokenizer_bytes))
        writer.add_bytes("whisper_mel_filters.bin", mel_bytes)
        budget.record("whisper_mel_filters.bin", len(mel_bytes))

        with writer.open_section("umt5.embed.bf16") as stream:
            emb_bytes = text_builder.write_umt5_embedding_table(stores["umt5"], stream)
        budget.record("umt5.embed.bf16", emb_bytes)

        for idx, (start, end) in enumerate(umt5_ranges):
            sec_name = f"umt5.chunk.{idx}.plan"
            with writer.open_section(sec_name) as stream:
                nbytes = text_builder.build_umt5_chunk(
                    ckpt.umt5,
                    stores["umt5"],
                    logger,
                    layer_start=start,
                    layer_end=end,
                    max_seq_len=max_seq_len,
                    include_final_norm=(idx == len(umt5_ranges) - 1),
                    stream=stream,
                )
            budget.record(sec_name, nbytes, is_plan=True)
            gc.collect()

        with writer.open_section("whisper.encoder.plan") as stream:
            nbytes = whisper_builder.build_whisper_encoder(
                ckpt.whisper, stores["whisper"], logger, stream=stream
            )
        budget.record("whisper.encoder.plan", nbytes, is_plan=True)
        gc.collect()

        with writer.open_section("vae.encoder.plan") as stream:
            nbytes = vae_builder.build_vae_encoder_first_frame(
                ckpt.vae, stores["vae"], logger, height=height, width=width, stream=stream
            )
        budget.record("vae.encoder.plan", nbytes, is_plan=True)
        gc.collect()

        with writer.open_section("vae.decoder.first.plan") as stream:
            nbytes = vae_builder.build_vae_decoder_step(
                ckpt.vae,
                stores["vae"],
                logger,
                height=height,
                width=width,
                first_frame_only=True,
                stream=stream,
            )
        budget.record("vae.decoder.first.plan", nbytes, is_plan=True)
        gc.collect()

        with writer.open_section("vae.decoder.step.plan") as stream:
            nbytes = vae_builder.build_vae_decoder_step(
                ckpt.vae,
                stores["vae"],
                logger,
                height=height,
                width=width,
                first_frame_only=False,
                stream=stream,
            )
        budget.record("vae.decoder.step.plan", nbytes, is_plan=True)
        gc.collect()

        with writer.open_section("dit.cond.plan") as stream:
            nbytes = transformer_builder.build_dit_cond(
                ckpt.dit,
                stores["dit"],
                logger,
                max_seq_len=max_seq_len,
                num_latent_frames=num_latent_frames,
                stream=stream,
            )
        budget.record("dit.cond.plan", nbytes, is_plan=True)
        gc.collect()

        with writer.open_section("dit.in.plan") as stream:
            nbytes = transformer_builder.build_dit_in(
                ckpt.dit,
                stores["dit"],
                logger,
                num_latent_frames=num_latent_frames,
                h_lat=h_lat,
                w_lat=w_lat,
                stream=stream,
            )
        budget.record("dit.in.plan", nbytes, is_plan=True)
        gc.collect()

        for idx, (start, end) in enumerate(dit_ranges):
            sec_name = f"dit.chunk.{idx}.plan"
            with writer.open_section(sec_name) as stream:
                nbytes = transformer_builder.build_dit_chunk(
                    ckpt.dit,
                    stores["dit"],
                    stores["lora_a"],
                    stores["lora_b"],
                    logger,
                    block_start=start,
                    block_end=end,
                    num_latent_frames=num_latent_frames,
                    h_lat=h_lat,
                    w_lat=w_lat,
                    max_seq_len=max_seq_len,
                    stream=stream,
                    quant=quant,
                )
            budget.record(sec_name, nbytes, is_plan=True)
            gc.collect()

        with writer.open_section("dit.out.plan") as stream:
            nbytes = transformer_builder.build_dit_out(
                ckpt.dit,
                stores["dit"],
                logger,
                num_latent_frames=num_latent_frames,
                h_lat=h_lat,
                w_lat=w_lat,
                stream=stream,
            )
        budget.record("dit.out.plan", nbytes, is_plan=True)
        gc.collect()
