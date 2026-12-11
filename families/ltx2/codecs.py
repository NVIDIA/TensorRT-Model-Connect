# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time LTX-2 codec graphs for the pinned Diffusers 0.37.0 model.

The wrappers expose packed float32 latent inputs and float32 media outputs.
Their modules are traced into TensorRT plans; native execution imports neither
PyTorch nor Diffusers. Codec weights and latent statistics load directly in
FP32, preserving the original checkpoint values.
"""

from pathlib import Path

import torch
from torch import nn


class VideoDecoder(nn.Module):
    """Unpack normalized video tokens and decode complete RGB video.

    Public layouts are [1, latent_frames * latent_height * latent_width, 128]
    and [1, 3, frames, height, width]. The official pipeline rounds the
    denormalized latents through the conditioning dtype before its FP32 VAE;
    this boundary is retained explicitly rather than rounding codec weights.
    """

    def __init__(self, vae, height, width, num_frames, *, conditioning_dtype=torch.bfloat16):
        super().__init__()
        spatial = int(vae.spatial_compression_ratio)
        temporal = int(vae.temporal_compression_ratio)
        if height <= 0 or width <= 0 or height % spatial or width % spatial:
            raise ValueError("LTX-2 video dimensions must be positive multiples of the VAE stride")
        if num_frames <= 0 or (num_frames - 1) % temporal:
            raise ValueError(
                "LTX-2 video frame count must equal the temporal stride times n plus 1"
            )
        if bool(vae.config.timestep_conditioning):
            raise ValueError("LTX-2 timestep-conditioned video decoding is not implemented")
        if any(vae.config.decoder_inject_noise):
            raise ValueError("LTX-2 stochastic video decoder layers are not implemented")
        if int(vae.config.latent_channels) != 128 or int(vae.config.out_channels) != 3:
            raise ValueError("LTX-2 requires a 128-channel latent and RGB video decoder")
        self.latent_height = height // spatial
        self.latent_width = width // spatial
        self.latent_frames = (num_frames - 1) // temporal + 1
        if (
            vae.config.decoder_spatial_padding_mode == "reflect"
            and min(self.latent_height, self.latent_width) < 2
        ):
            raise ValueError(
                "LTX-2 reflection padding requires at least two latent spatial positions"
            )
        if conditioning_dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("LTX-2 conditioning dtype must be FP32, FP16 or BF16")
        self.conditioning_dtype = conditioning_dtype
        self.scaling_factor = float(vae.config.scaling_factor)
        if self.scaling_factor <= 0:
            raise ValueError("LTX-2 video VAE scaling factor must be positive")
        self.register_buffer(
            "latent_mean", vae.latents_mean.detach().float().clone().reshape(1, 128, 1, 1, 1)
        )
        self.register_buffer(
            "latent_std", vae.latents_std.detach().float().clone().reshape(1, 128, 1, 1, 1)
        )
        self.vae = vae.eval().float()
        self.vae.use_slicing = False
        self.vae.use_tiling = False
        self.vae.use_framewise_decoding = False

    def forward(self, video_latents):
        # patch_size and patch_size_t are both 1 in this checkpoint's DiT.
        latents = (
            video_latents.float()
            .reshape(1, self.latent_frames, self.latent_height, self.latent_width, 128)
            .permute(0, 4, 1, 2, 3)
        )
        latents = latents * self.latent_std / self.scaling_factor + self.latent_mean
        latents = latents.to(self.conditioning_dtype).float()
        frames = self.vae.decode(latents, return_dict=False)[0]
        # VaeImageProcessor's default denormalization, with the native CTHW layout retained.
        return (frames.float() / 2 + 0.5).clamp(0, 1)


class AudioDecoder(nn.Module):
    """Decode packed audio latents to untrimmed stereo PCM [1, 2, samples].

    The 128 latent statistics are applied to the packed feature axis before
    unpacking eight latent channels and sixteen latent mel bins. The audio
    VAE and vocoder retain their original FP32 weights and arithmetic.
    """

    def __init__(self, vae, vocoder, audio_tokens):
        super().__init__()
        if audio_tokens <= 0:
            raise ValueError("LTX-2 audio latent length must be positive")
        self.audio_tokens = int(audio_tokens)
        self.latent_channels = int(vae.config.latent_channels)
        self.latent_mel_bins = int(vae.config.mel_bins) // int(vae.mel_compression_ratio)
        if (self.latent_channels, self.latent_mel_bins) != (8, 16):
            raise ValueError(
                "LTX-2 audio decoding requires eight latent channels and sixteen mel bins"
            )
        if int(vocoder.config.out_channels) != 2 or int(vocoder.config.in_channels) != 128:
            raise ValueError("LTX-2 vocoder must map stereo 64-bin spectrograms to stereo PCM")
        if int(vae.config.output_channels) != 2:
            raise ValueError("LTX-2 audio VAE must preserve both spectrogram channels")
        self.sample_rate = int(vocoder.config.output_sampling_rate)
        self.register_buffer(
            "latent_mean", vae.latents_mean.detach().float().clone().reshape(1, 1, 128)
        )
        self.register_buffer(
            "latent_std", vae.latents_std.detach().float().clone().reshape(1, 1, 128)
        )
        self.vae = vae.eval().float()
        self.vae.use_slicing = False
        self.vocoder = vocoder.eval().float()

    def forward(self, audio_latents):
        latents = audio_latents.float() * self.latent_std + self.latent_mean
        latents = latents.reshape(1, self.audio_tokens, self.latent_channels, self.latent_mel_bins)
        latents = latents.permute(0, 2, 1, 3)
        spectrogram = self.vae.decode(latents, return_dict=False)[0]
        return self.vocoder(spectrogram.float()).float()


def load_video_decoder(root, height, width, num_frames, *, conditioning_dtype=torch.bfloat16):
    """Load only local safe tensors into an FP32 video-decoding export module."""
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video

    vae = AutoencoderKLLTX2Video.from_pretrained(
        Path(root) / "vae", torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    )
    # Text-to-video decoding never calls the encoder. Do not retain its weights
    # in the export module or its traced parameter list.
    vae.encoder = None
    return VideoDecoder(vae, height, width, num_frames, conditioning_dtype=conditioning_dtype)


def load_audio_decoder(root, audio_tokens):
    """Load local FP32 audio VAE and vocoder modules for TensorRT export."""
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2Vocoder

    root = Path(root)
    vae = AutoencoderKLLTX2Audio.from_pretrained(
        root / "audio_vae", torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    )
    vae.encoder = None
    vocoder = LTX2Vocoder.from_pretrained(
        root / "vocoder", torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    )
    return AudioDecoder(vae, vocoder, audio_tokens)
