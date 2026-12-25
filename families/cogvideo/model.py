# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one CogVideoX text-to-video bundle.

The bundle embeds the T5 text encoder plan, the CogVideoX 3D DiT plan, the
chunked 3D causal VAE decoder plan(s), ``tokenizer.json`` and ``runtime.json``.
Resolution, frame count and text length are fixed per bundle; sampling options
are runtime Config fields on the ``text_to_video`` Task.
"""

from __future__ import annotations

import time
from pathlib import Path

from .checkpoint import CogVideoCheckpoint, SafetensorsDirectory, load_checkpoint

PRECISIONS = ("fp16", "bf16", "fp32")
QUANTIZATIONS = ("none", "fp8")
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 6.0
DEFAULT_FPS = 8.0
MAX_IMAGE_SIZE = 2048
MAX_VIDEO_FRAMES = 129


def _valid_frame_count(num_frames: int, temporal_ratio: int) -> bool:
    """Frame counts whose ``AutoencoderKLCogVideoX`` chunked decode outputs exactly ``num_frames``."""
    if num_frames < 1 or num_frames > MAX_VIDEO_FRAMES:
        return False
    if num_frames == 1:
        return True
    batch_pixel_frames = 2 * temporal_ratio  # 8 for temporal_compression_ratio=4
    return (num_frames - 1) % batch_pixel_frames == 0 or num_frames % batch_pixel_frames == 0


def _plan(name: str, precision: str, define, verbose: bool, configure=None) -> object:
    """Build one strongly typed TensorRT network and return its serialized plan."""
    import tensorrt as trt

    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    define(graph)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    # Keep FP32 reductions and norms true FP32 without TF32 rounding.
    config.clear_flag(trt.BuilderFlag.TF32)
    if configure is not None:
        configure(config)
    begin = time.monotonic()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the cogvideo {name}")
    print(
        f"[cogvideo] built {name} ({precision}) in {time.monotonic() - begin:.1f} s, "
        f"{plan.nbytes / 2**30:.2f} GiB"
    )
    return plan


def _runtime_config(
    checkpoint: CogVideoCheckpoint,
    precision: str,
    height: int,
    width: int,
    num_frames: int,
    text_length: int,
) -> dict:
    from .vae_builder import decoded_chunk_frames, expected_vae_cache_specs, vae_chunk_plan

    spatial_scale = checkpoint.vae.spatial_scale_factor
    temporal_scale = checkpoint.vae.temporal_compression_ratio
    latent_frames = (num_frames - 1) // temporal_scale + 1
    latent_height = height // spatial_scale
    latent_width = width // spatial_scale
    init_latent_frames, step_chunk_count = vae_chunk_plan(latent_frames)
    init_output_frames = decoded_chunk_frames(init_latent_frames, temporal_scale)
    step_output_frames = decoded_chunk_frames(2, temporal_scale) if step_chunk_count > 0 else 0
    if init_output_frames + step_chunk_count * step_output_frames != num_frames:
        raise ValueError(
            f"decoded frame count mismatch for num_frames={num_frames} (latent_frames={latent_frames})"
        )
    cache_specs = expected_vae_cache_specs(checkpoint.vae, latent_height, latent_width)
    return {
        "precision": precision,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "text_length": text_length,
        "text_vocab_size": checkpoint.text_encoder.vocab_size,
        "text_embed_dim": checkpoint.text_encoder.d_model,
        "inner_dim": checkpoint.transformer.inner_dim,
        "latent_channels": checkpoint.vae.latent_channels,
        "latent_frames": latent_frames,
        "latent_height": latent_height,
        "latent_width": latent_width,
        "vae_scale_factor_spatial": spatial_scale,
        "vae_scale_factor_temporal": temporal_scale,
        "vae_scaling_factor": checkpoint.vae.scaling_factor,
        "vae_init_latent_frames": init_latent_frames,
        "vae_init_output_frames": init_output_frames,
        "vae_step_chunk_count": step_chunk_count,
        "vae_step_output_frames": step_output_frames,
        "vae_cache_specs": [
            {"name": key, "shape": list(shape)} for key, shape in cache_specs
        ],
        "num_train_timesteps": checkpoint.scheduler.num_train_timesteps,
        "beta_start": checkpoint.scheduler.beta_start,
        "beta_end": checkpoint.scheduler.beta_end,
        "snr_shift_scale": checkpoint.scheduler.snr_shift_scale,
        "default_num_inference_steps": DEFAULT_STEPS,
        "default_guidance_scale": DEFAULT_GUIDANCE,
        "default_fps": DEFAULT_FPS,
    }


def _write_component(
    writer,
    section: str,
    name: str,
    precision: str,
    verbose: bool,
    directory: Path,
    define,
    quantize=None,
) -> None:
    """Build and write one engine section, releasing host buffers on return.

    ``quantize(weights)``, when given, returns the ``QuantContext`` passed to ``define``.
    """
    weights = SafetensorsDirectory(directory)
    quant = None if quantize is None else quantize(weights)
    plan = _plan(
        name,
        precision,
        lambda graph: define(graph, weights, quant),
        verbose,
        None if quant is None else quant.configure,
    )
    with writer.open_section(section) as handle:
        handle.write(memoryview(plan))


def _write_components(
    writer,
    checkpoint: CogVideoCheckpoint,
    precision: str,
    verbose: bool,
    height: int,
    width: int,
    num_frames: int,
    text_length: int,
    quantization: str = "none",
) -> None:
    from .quantization import transformer_quantization
    from .text_encoder_builder import build_text_encoder_network
    from .transformer_builder import build_transformer_network
    from .vae_builder import build_vae_decoder_network, vae_chunk_plan

    spatial_scale = checkpoint.vae.spatial_scale_factor
    temporal_scale = checkpoint.vae.temporal_compression_ratio
    latent_frames = (num_frames - 1) // temporal_scale + 1
    latent_height = height // spatial_scale
    latent_width = width // spatial_scale
    init_latent_frames, step_chunk_count = vae_chunk_plan(latent_frames)

    _write_component(
        writer,
        "text_encoder.plan",
        "text encoder",
        precision,
        verbose,
        checkpoint.root / "text_encoder",
        lambda graph, weights, _quant: build_text_encoder_network(
            graph, weights, checkpoint.text_encoder, text_length
        ),
    )
    _write_component(
        writer,
        "transformer.plan",
        "transformer",
        precision,
        verbose,
        checkpoint.root / "transformer",
        lambda graph, weights, quant: build_transformer_network(
            graph,
            weights,
            checkpoint.transformer,
            latent_frames,
            latent_height,
            latent_width,
            text_length,
            quant,
        ),
        None
        if quantization == "none"
        else lambda weights: transformer_quantization(
            weights, checkpoint.transformer, quantization
        ),
    )
    _write_component(
        writer,
        "vae_decoder_init.plan",
        "VAE decoder init",
        precision,
        verbose,
        checkpoint.root / "vae",
        lambda graph, weights, _quant: build_vae_decoder_network(
            graph,
            weights,
            checkpoint.vae,
            init_latent_frames,
            latent_height,
            latent_width,
            with_cache_inputs=False,
            emit_cache_outputs=step_chunk_count > 0,
        ),
    )
    if step_chunk_count > 0:
        _write_component(
            writer,
            "vae_decoder_step.plan",
            "VAE decoder step",
            precision,
            verbose,
            checkpoint.root / "vae",
            lambda graph, weights, _quant: build_vae_decoder_network(
                graph,
                weights,
                checkpoint.vae,
                2,
                latent_height,
                latent_width,
                with_cache_inputs=True,
                emit_cache_outputs=True,
            ),
        )


def build(request, writer) -> None:
    """Build one CogVideoX text-to-video bundle."""
    if request.task != "text_to_video":
        raise ValueError("cogvideo supports only task=text_to_video")
    if request.backend != "trt":
        raise ValueError("cogvideo supports only backend=trt")
    if request.precision not in PRECISIONS:
        raise ValueError(f"cogvideo supports precision fp16, bf16 or fp32, not {request.precision}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cogvideo does not support dynamic_kv_cache")
    if request.max_batch_size != 1:
        raise NotImplementedError("cogvideo does not support max_batch_size != 1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("cogvideo does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("cogvideo does not support context parallelism")
    quantization = "none" if request.quantization is None else request.quantization
    if quantization not in QUANTIZATIONS:
        raise NotImplementedError(
            f"cogvideo supports quantization none or fp8, not {request.quantization}"
        )
    if request.fp32_layers:
        raise NotImplementedError("cogvideo does not support fp32_layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("cogvideo does not support mtp_seq_len")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cogvideo does not support max_prefill_tokens")

    checkpoint = load_checkpoint(Path(request.model_dir))
    spatial_scale = checkpoint.vae.spatial_scale_factor
    patch_multiple = spatial_scale * checkpoint.transformer.patch_size
    default_height = checkpoint.transformer.sample_height * spatial_scale
    default_width = checkpoint.transformer.sample_width * spatial_scale
    default_frames = checkpoint.transformer.sample_frames

    height = default_height if request.image_height is None else request.image_height
    width = default_width if request.image_width is None else request.image_width
    num_frames = default_frames if request.video_num_frames is None else request.video_num_frames
    text_length = (
        checkpoint.transformer.max_text_seq_length
        if request.max_sequence_length is None
        else request.max_sequence_length
    )

    min_side = max(16, patch_multiple, 2 * spatial_scale)
    if (
        height < min_side
        or width < min_side
        or height % patch_multiple != 0
        or width % patch_multiple != 0
        or height > MAX_IMAGE_SIZE
        or width > MAX_IMAGE_SIZE
    ):
        raise ValueError(
            f"cogvideo height and width must be multiples of {patch_multiple} "
            f"in [{min_side}, {MAX_IMAGE_SIZE}], got {height}x{width}"
        )
    if not _valid_frame_count(num_frames, checkpoint.vae.temporal_compression_ratio):
        raise ValueError(
            f"cogvideo video_num_frames must be 1, 8k, or 8k+1 in [1, {MAX_VIDEO_FRAMES}], "
            f"got {num_frames}"
        )
    if text_length != checkpoint.transformer.max_text_seq_length:
        raise ValueError(
            f"cogvideo max_sequence_length must equal transformer max_text_seq_length "
            f"({checkpoint.transformer.max_text_seq_length}), got {text_length}"
        )
    latent_frames = (num_frames - 1) // checkpoint.vae.temporal_compression_ratio + 1
    latent_numel = (
        latent_frames
        * checkpoint.vae.latent_channels
        * (height // spatial_scale)
        * (width // spatial_scale)
    )
    if latent_numel < 16:
        raise ValueError(
            f"cogvideo latent tensor requires at least 16 elements for Torch-compatible RNG, "
            f"got {latent_numel}"
        )

    from .text_encoder_builder import expected_text_encoder_tensors
    from .tokenizer_asset import tokenizer_json
    from .transformer_builder import expected_transformer_tensors
    from .vae_builder import expected_vae_decoder_tensors

    tokenizer = tokenizer_json(checkpoint.root, checkpoint.text_encoder.vocab_size)
    runtime_cfg = _runtime_config(
        checkpoint, request.precision, height, width, num_frames, text_length
    )

    # Validate all component safetensors headers before compiling any engine.
    for subdir, expected in (
        ("text_encoder", expected_text_encoder_tensors(checkpoint.text_encoder)),
        ("transformer", expected_transformer_tensors(checkpoint.transformer)),
        ("vae", expected_vae_decoder_tensors(checkpoint.vae)),
    ):
        weights = SafetensorsDirectory(checkpoint.root / subdir)
        try:
            weights.require_tensors(expected)
        finally:
            weights.close()

    writer.set_header(family="cogvideo", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime_cfg)
    writer.add_bytes("tokenizer.json", tokenizer)
    _write_components(
        writer,
        checkpoint,
        request.precision,
        request.verbose,
        height,
        width,
        num_frames,
        text_length,
        quantization,
    )
