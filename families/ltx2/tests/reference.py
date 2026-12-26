# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent complete LTX-2 oracle using the official Diffusers pipeline.

No production family graph or runtime implementation is imported. Initial
latents are passed through the upstream pipeline's real latent operands; the
family's documented NumPy MT19937 seed convention makes the workload replayable.
"""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, LTX2Pipeline
from diffusers.pipelines.ltx2.vocoder import LTX2Vocoder
from transformers import Gemma3ForConditionalGeneration
from torch.nn.attention import SDPBackend, sdpa_kernel


def run(args):
    if diffusers.__version__ != "0.37.0":
        raise RuntimeError("LTX-2 reference requires the pinned diffusers==0.37.0")
    # Use CUDA for the BF16 model so host-specific CPU kernels do not change
    # the denoising trajectory. Configure cuBLAS before it creates a handle.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    root = args.model_dir
    # Load codecs in their actual reference dtype. Loading BF16 and then calling
    # .float() would permanently round their original FP32 parameters/statistics.
    vae = AutoencoderKLLTX2Video.from_pretrained(
        root, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    ).eval()
    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(
        root, subfolder="audio_vae", torch_dtype=torch.float32, local_files_only=True
    ).eval()
    vocoder = LTX2Vocoder.from_pretrained(
        root, subfolder="vocoder", torch_dtype=torch.float32, local_files_only=True
    ).eval()
    text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
        root / "text_encoder",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    pipeline = LTX2Pipeline.from_pretrained(
        root,
        torch_dtype=torch.bfloat16,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        text_encoder=text_encoder,
        local_files_only=True,
    )
    # Keep model components on the host until the official pipeline uses them.
    pipeline.enable_model_cpu_offload(device="cuda")
    pipeline.text_encoder.eval()
    pipeline.transformer.eval()
    pipeline.connectors.eval()
    pipeline.tokenizer.padding_side = "left"
    tokenized = [
        pipeline.tokenizer(
            text.strip(),
            padding="max_length",
            max_length=args.text_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="np",
        )
        for text in (args.prompt, args.negative_prompt)
    ]
    latent_frames = (args.num_frames - 1) // pipeline.vae_temporal_compression_ratio + 1
    latent_height = args.height // pipeline.vae_spatial_compression_ratio
    latent_width = args.width // pipeline.vae_spatial_compression_ratio
    audio_frames = round(
        args.num_frames
        / args.frame_rate
        * pipeline.audio_sampling_rate
        / pipeline.audio_hop_length
        / pipeline.audio_vae_temporal_compression_ratio
    )
    latent_mel_bins = pipeline.audio_vae.config.mel_bins // pipeline.audio_vae_mel_compression_ratio
    rng = np.random.RandomState(args.seed)
    raw_video = rng.standard_normal((1, 128, latent_frames, latent_height, latent_width)).astype(
        np.float32
    )
    raw_audio = rng.standard_normal((1, 8, audio_frames, latent_mel_bins)).astype(np.float32)
    # Upstream interprets a supplied 5D video as a *denormalized* VAE latent,
    # while a packed 3D video is already normalized. Its audio preparation
    # normalizes even packed operands. Preserve the independently generated
    # normalized noise by using the documented packed video path and the inverse
    # audio normalization. The inverse runs in float64 with the original FP32
    # statistics promoted exactly, avoiding an extra FP32 rounding before the
    # pipeline's own normalization and final FP32 cast.
    normalized_video = pipeline._pack_latents(
        torch.from_numpy(raw_video),
        pipeline.transformer_spatial_patch_size,
        pipeline.transformer_temporal_patch_size,
    )
    normalized_audio = pipeline._pack_audio_latents(torch.from_numpy(raw_audio))
    supplied_audio = pipeline._denormalize_audio_latents(
        normalized_audio.double(), pipeline.audio_vae.latents_mean, pipeline.audio_vae.latents_std
    )
    prepared_video = pipeline.prepare_latents(
        batch_size=1,
        num_channels_latents=128,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        noise_scale=0.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        latents=normalized_video,
    )
    prepared_audio = pipeline.prepare_audio_latents(
        batch_size=1,
        num_channels_latents=8,
        audio_latent_length=audio_frames,
        num_mel_bins=pipeline.audio_vae.config.mel_bins,
        noise_scale=0.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        latents=supplied_audio,
    )
    if not torch.equal(prepared_video, normalized_video):
        raise AssertionError("official preparation changed the normalized initial video noise")
    if not torch.equal(prepared_audio, normalized_audio):
        raise AssertionError("official preparation changed the normalized initial audio noise")
    # Select PyTorch's official FP32-accumulating math SDPA backend so the
    # attention arithmetic stays explicit and independent of the export adapters.
    tracing = nullcontext()
    if args.trace_dir is not None:
        from trace_capture import ReferenceTrace

        tracing = ReferenceTrace(pipeline, args.trace_dir, args.steps, args.guidance_scale)
        tracing.save("initial_video", prepared_video)
        tracing.save("initial_audio", prepared_audio)
    with tracing as trace, torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        frames, audio = pipeline(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            guidance_rescale=0.0,
            noise_scale=0.0,
            latents=normalized_video,
            audio_latents=supplied_audio,
            max_sequence_length=args.text_length,
            output_type="np",
            return_dict=False,
        )
        if trace is not None:
            trace.save("scheduler_sigmas", pipeline.scheduler.sigmas)
            trace.save("scheduler_timesteps", pipeline.scheduler.timesteps)
            trace.save("video_thwc", np.asarray(frames, dtype=np.float32)[0])
            trace.save(
                "video_decoded_cthw", np.asarray(frames, dtype=np.float32).transpose(0, 4, 1, 2, 3)
            )
            trace.save("audio_decoded_planar", audio)
            trace.save("audio_interleaved", audio[0].T)
    frames = np.asarray(frames, dtype=np.float32)
    if frames.shape != (1, args.num_frames, args.height, args.width, 3):
        raise AssertionError(f"unexpected official video layout: {frames.shape}")
    audio = audio.detach().float().cpu().numpy()
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] != 2:
        raise AssertionError(f"unexpected official stereo audio layout: {audio.shape}")
    if args.verify_output is not None:
        previous = np.load(args.verify_output)
        np.testing.assert_array_equal(frames[0], previous["frames"])
        np.testing.assert_array_equal(audio[0].T, previous["audio"])
    np.savez(
        args.output,
        frames=frames[0],
        audio=audio[0].T.copy(),
        initial_video_latents=raw_video,
        initial_audio_latents=raw_audio,
        prepared_video_latents=prepared_video.numpy(),
        prepared_audio_latents=prepared_audio.numpy(),
        video_preparation_max_error=np.asarray(
            float((prepared_video - normalized_video).abs().max())
        ),
        audio_preparation_max_error=np.asarray(
            float((prepared_audio - normalized_audio).abs().max())
        ),
        positive_input_ids=tokenized[0]["input_ids"].astype(np.int32),
        positive_attention_mask=tokenized[0]["attention_mask"].astype(np.int32),
        negative_input_ids=tokenized[1]["input_ids"].astype(np.int32),
        negative_attention_mask=tokenized[1]["attention_mask"].astype(np.int32),
        sigmas=pipeline.scheduler.sigmas.detach().float().cpu().numpy(),
        timesteps=pipeline.scheduler.timesteps.detach().float().cpu().numpy(),
        timestamps_seconds=np.arange(args.num_frames, dtype=np.float64) / args.frame_rate,
        audio_start_seconds=np.asarray(0.0),
        sample_rate=np.asarray(pipeline.vocoder.config.output_sampling_rate),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--frame-rate", type=float, default=24.0)
    parser.add_argument("--text-length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--verify-output", type=Path)
    run(parser.parse_args())
