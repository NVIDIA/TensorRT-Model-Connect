# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5Gemma2 conditioning, full video denoising and causal Wan decoding."""

from pathlib import Path
import numpy as np
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        # At 512 positions every pair fits the encoder's 1024-position
        # bidirectional local window. Its full/local RoPE remain distinct.
        dtype = next(self.model.parameters()).dtype
        mask = torch.where(
            attention_mask[:, None, None, :].bool(),
            torch.zeros((), dtype=dtype),
            torch.tensor(torch.finfo(dtype).min, dtype=dtype),
        )
        return self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask={"full_attention": mask, "sliding_attention": mask},
            return_dict=True,
        ).last_hidden_state


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        # FP32 statistics for every input type, rounded once to the input type.
        value = hidden.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.epsilon)
        normalized = normalized.to(hidden.dtype)
        return normalized if self.weight is None else normalized * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class FixedRotary(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        cos, sin = original(torch.zeros((1, 33, 3, 32, 32)))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, hidden):
        return self.cos, self.sin


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_rms_norms(model)
        model.rope = FixedRotary(model.rope)

    def forward(self, sample, conditioning, attention_mask, timestep):
        hidden = torch.cat(
            (sample, torch.zeros_like(sample), torch.zeros_like(sample[:, :1])), dim=1
        )
        return self.model(
            hidden_states=hidden,
            encoder_hidden_states=conditioning,
            encoder_attention_mask=attention_mask,
            timestep=timestep,
            return_dict=False,
        )[0]


class Precision(torch.nn.Module):
    """Run ``inner`` in ``dtype`` while the engine keeps FP32 floating-point inputs and output.

    Inputs at the positions in ``exact`` stay FP32 (the denoiser timestep: the time projection
    computes its sinusoid in FP32 and casts it to the weight type itself).
    """

    def __init__(self, inner, dtype, exact=()):
        super().__init__()
        self.inner = inner.to(dtype)
        self.dtype = dtype
        self.exact = frozenset(exact)

    def forward(self, *inputs):
        inputs = [
            value.to(self.dtype) if value.is_floating_point() and index not in self.exact else value
            for index, value in enumerate(inputs)
        ]
        return self.inner(*inputs).float()


class ExactSpatialDouble(torch.nn.Module):
    """Integer 2x nearest-exact resize as an equivalent graph of repeats."""

    def forward(self, hidden):
        return hidden.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def lower_upsamplers(module):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanUpsample

    for name, child in list(module.named_children()):
        if isinstance(child, WanUpsample):
            if child.mode != "nearest-exact" or tuple(child.scale_factor) != (2.0, 2.0):
                raise NotImplementedError(
                    "motif_video requires the published 2x spatial upsamplers"
                )
            setattr(module, name, ExactSpatialDouble())
        else:
            lower_upsamplers(child)


class SpatialAttention(torch.nn.Module):
    """Wan attention with explicit QKV geometry for the ONNX importer."""

    def __init__(self, original):
        super().__init__()
        self.channels = original.dim
        self.norm = original.norm
        self.to_qkv = original.to_qkv
        self.proj = original.proj

    def forward(self, hidden):
        batch, _, time, height, width = hidden.shape
        image = hidden.permute(0, 2, 1, 3, 4).reshape(batch * time, self.channels, height, width)
        qkv = self.to_qkv(self.norm(image))
        qkv = qkv.reshape(batch * time, 1, self.channels * 3, height * width)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        query, key, value = qkv.split(self.channels, dim=-1)
        image = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        image = (
            image.squeeze(1).permute(0, 2, 1).reshape(batch * time, self.channels, height, width)
        )
        image = self.proj(image).reshape(batch, time, self.channels, height, width)
        return image.permute(0, 2, 1, 3, 4) + hidden


def lower_decoder_attention(module):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock

    for name, child in list(module.named_children()):
        if isinstance(child, WanAttentionBlock):
            setattr(module, name, SpatialAttention(child))
        else:
            lower_decoder_attention(child)


class WholeSequenceUpsample(torch.nn.Module):
    """Express Wan's first-frame/cache resampling on a complete sequence."""

    def __init__(self, original):
        super().__init__()
        self.spatial = original.resample
        self.temporal = original.time_conv

    def forward(self, hidden):
        batch, channels, frames, height, width = hidden.shape
        # The first chunk bypasses time_conv. The following chunks start with
        # its "Rep" sentinel, so their causal history begins with zero padding.
        tail = self.temporal(hidden[:, :, 1:])
        tail = tail.reshape(batch, 2, channels, frames - 1, height, width)
        tail = tail.permute(0, 2, 3, 1, 4, 5).reshape(
            batch, channels, 2 * (frames - 1), height, width
        )
        hidden = torch.cat((hidden[:, :, :1], tail), dim=2)
        frames = hidden.shape[2]
        image = hidden.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        image = self.spatial(image)
        return image.reshape(batch, frames, image.shape[1], image.shape[2], image.shape[3]).permute(
            0, 2, 1, 3, 4
        )


def lower_temporal_upsamplers(module):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample

    for name, child in list(module.named_children()):
        if isinstance(child, WanResample) and child.mode == "upsample3d":
            setattr(module, name, WholeSequenceUpsample(child))
        else:
            lower_temporal_upsamplers(child)


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_upsamplers(model)
        lower_decoder_attention(model.decoder)
        lower_temporal_upsamplers(model.decoder)
        self.register_buffer(
            "mean", torch.tensor(model.config.latents_mean).reshape(1, 16, 1, 1, 1)
        )
        self.register_buffer("std", torch.tensor(model.config.latents_std).reshape(1, 16, 1, 1, 1))

    def forward(self, latents):
        video = self.model.decoder(self.model.post_quant_conv(latents * self.std + self.mean))
        # The output range mapping runs in FP32 for every decoder type.
        video = video.float().clamp(-1.0, 1.0)
        return (video / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)


def export_plan(module, inputs, names, output, directory: Path, verbose=False):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "motif_video import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("motif_video graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("motif_video TensorRT component build failed")
    return bytes(plan)


def compile_schedules(scheduler):
    schedules = [None]
    # Preserve the exact public pipeline call, including its explicit sigma grid.
    for count in range(1, 1001):
        scheduler.set_timesteps(count, sigmas=np.linspace(1.0, 1 / count, count), mu=0.5)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": scheduler.timesteps.float().tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
