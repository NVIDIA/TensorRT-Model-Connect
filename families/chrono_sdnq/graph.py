# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published UMT5/CLIP conditioning, causal Wan VAE and ChronoEdit flow."""

import gc
import math
from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        hidden = self.model(
            input_ids=input_ids.long(), attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        return hidden * attention_mask[:, :, None].float()


class ImageGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(
            pixel_values=pixels, output_hidden_states=True, return_dict=True
        ).hidden_states[-2]


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        normalized = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.epsilon)
        return normalized if self.weight is None else normalized * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class FixedTimesteps(torch.nn.Module):
    def __init__(self, original, device):
        super().__init__()
        half = original.num_channels // 2
        self.flip = original.flip_sin_to_cos
        self.scale = original.scale
        exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=device)
        self.register_buffer(
            "frequencies", torch.exp(exponent / (half - original.downscale_freq_shift))
        )

    def forward(self, time):
        phase = (time[:, None].float() * self.frequencies[None]) * self.scale
        sin, cos = torch.sin(phase), torch.cos(phase)
        return torch.cat((cos, sin) if self.flip else (sin, cos), dim=-1)


class FixedRotary(torch.nn.Module):
    def __init__(self, original, latent_side):
        super().__init__()
        cos, sin = original(torch.zeros(1, 36, 2, latent_side, latent_side))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, hidden):
        return self.cos, self.sin


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model, latent_side=28):
        super().__init__()
        self.model = model
        lower_rms_norms(model)
        model.rope = FixedRotary(model.rope, latent_side)
        embedding = model.condition_embedder
        embedding.timesteps_proj = FixedTimesteps(
            embedding.timesteps_proj, next(embedding.time_embedder.parameters()).device
        )

    def forward(self, sample, image_condition, conditioning, image_features, timestep):
        return self.model(
            hidden_states=torch.cat((sample, image_condition), dim=1),
            encoder_hidden_states=conditioning,
            encoder_hidden_states_image=image_features,
            timestep=timestep,
            return_dict=False,
        )[0]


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
                    "chrono_sdnq requires the published 2x spatial upsamplers"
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


def lower_spatial_attention(module):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock

    for name, child in list(module.named_children()):
        if isinstance(child, WanAttentionBlock):
            setattr(module, name, SpatialAttention(child))
        else:
            lower_spatial_attention(child)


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


class EncodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_spatial_attention(model.encoder)
        self.register_buffer(
            "mean", torch.tensor(model.config.latents_mean).reshape(1, 16, 1, 1, 1)
        )
        inverse = torch.tensor(model.config.latents_std, device="cuda").reciprocal().cpu()
        self.register_buffer("inverse_std", inverse.reshape(1, 16, 1, 1, 1))

    def forward(self, image):
        video = torch.cat(
            (image[:, :, None], torch.zeros_like(image[:, :, None]).expand(-1, -1, 4, -1, -1)),
            dim=2,
        )
        latent = self.model.encode(video, return_dict=False)[0].mode()
        return (latent - self.mean) * self.inverse_std


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_upsamplers(model)
        lower_spatial_attention(model.decoder)
        lower_temporal_upsamplers(model.decoder)
        self.register_buffer(
            "mean", torch.tensor(model.config.latents_mean).reshape(1, 16, 1, 1, 1)
        )
        inverse = torch.tensor(model.config.latents_std, device="cuda").reciprocal().cpu()
        self.register_buffer("inverse_std", inverse.reshape(1, 16, 1, 1, 1))

    def forward(self, latents):
        latent = latents / self.inverse_std + self.mean
        video = self.model.decoder(self.model.post_quant_conv(latent))
        # The published image-edit recipe returns the fifth, final frame.
        return (video[:, :, 4] / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(module, inputs, names, output, directory: Path, *, verbose=False):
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
    del module
    gc.collect()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "chrono_sdnq import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("chrono_sdnq graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("chrono_sdnq TensorRT component build failed")
    return memoryview(plan)
