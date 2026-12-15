# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full FP32 Gemma, LTX 2.3 DMD, causal video/audio VAEs and BWE vocoder."""

import gc
import json
import math
from pathlib import Path

import torch


class RootMeanSquareNorm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.eps = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        result = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.eps)
        return result if self.weight is None else result * self.weight


class _ExportFusedRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, epsilon):
        return torch.nn.functional.rms_norm(hidden, (hidden.shape[-1],), weight, epsilon)

    @staticmethod
    def symbolic(graph, hidden, weight, epsilon):
        shape_spec = {
            "num_inputs": 2,
            "num_outputs": 1,
            "outputs": [{"dims": "same_as_input_0", "dtype": "float32"}],
            "workspace_bytes": 0,
            "extra_args": [{"type": "float", "value": epsilon}],
        }
        output = graph.op(
            "trtmc::TvmFfiKernel",
            hidden,
            weight,
            plugin_version_s="2",
            kernel_name_s="joy_echo.rms_norm_fp32_v1",
            shape_spec_s=json.dumps(shape_spec, separators=(",", ":")),
        )
        return output.setType(hidden.type())


class FusedRootMeanSquareNorm(RootMeanSquareNorm):
    def forward(self, hidden):
        weight = self.weight
        if weight is None and torch.onnx.is_in_onnx_export():
            weight = torch.ones(hidden.shape[-1], dtype=hidden.dtype, device=hidden.device)
        return _ExportFusedRmsNorm.apply(hidden, weight, self.eps)


def lower_denoiser_norms(module):
    from diffusers.models.normalization import RMSNorm

    for name, child in list(module.named_children()):
        if isinstance(child, (torch.nn.RMSNorm, RMSNorm)):
            setattr(module, name, FusedRootMeanSquareNorm(child))
        else:
            lower_denoiser_norms(child)


def lower_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_norms(child)


class TextGraph(torch.nn.Module):
    def __init__(self, model, connectors):
        super().__init__()
        self.model = model
        self.connectors = connectors
        self.register_buffer("positions", torch.arange(1024)[None])
        self.register_buffer("causal", torch.arange(1024)[None] <= torch.arange(1024)[:, None])
        lower_norms(connectors)
        lower_attention(connectors)
        connectors.video_connector = ConnectorGraph(connectors.video_connector)
        connectors.audio_connector = ConnectorGraph(connectors.audio_connector)

    def forward(self, input_ids, attention_mask):
        allowed = self.causal[None, None] & attention_mask[:, None, None, :].bool()
        mask = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)
        hidden = self.model(
            input_ids=input_ids.long(),
            attention_mask=mask,
            position_ids=self.positions,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states
        video, audio, mask = self.connectors(torch.stack(hidden, dim=-1), attention_mask)
        return video, audio, mask.int()


class ConnectorGraph(torch.nn.Module):
    """Published register placement for the family's contiguous left padding."""

    def __init__(self, original):
        super().__init__()
        self.registers = original.learnable_registers
        if self.registers is None or 1024 % original.num_learnable_registers:
            raise NotImplementedError("joy_echo requires its learned-register connectors")
        self.repeats = 1024 // original.num_learnable_registers
        self.blocks = original.transformer_blocks
        self.norm = original.norm_out
        self.register_buffer("positions", torch.arange(1024, dtype=torch.int32)[None])
        cos, sin = original.rope(1, 1024, device=torch.device("cuda"))
        self.register_buffer("cos", cos.float().cpu())
        self.register_buffer("sin", sin.float().cpu())

    def forward(self, hidden, attention_mask, attn_mask_binarize_threshold=-9000.0):
        binary = (attention_mask >= attn_mask_binarize_threshold).reshape(1, 1024).int()
        count = binary.sum(1, keepdim=True)
        # Valid tokens occupy the rightmost count positions. Their stable-sort
        # permutation is a shift; padded values are replaced by registers.
        indices = (self.positions + (1024 - count)).clamp(0, 1023).long()
        aligned = torch.gather(hidden, 1, indices[:, :, None].expand(-1, -1, hidden.shape[-1]))
        registers = self.registers.repeat(self.repeats, 1)[None]
        hidden = torch.where((self.positions < count)[:, :, None], aligned, registers)
        mask = torch.zeros_like(attention_mask)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=mask, rotary_emb=(self.cos, self.sin))
        return self.norm(hidden), mask


class FixedRotary(torch.nn.Module):
    def __init__(self, original, coordinates):
        super().__init__()
        cos, sin = original(coordinates.cuda(), device=torch.device("cuda"))
        self.register_buffer("cos", cos.float().cpu())
        self.register_buffer("sin", sin.float().cpu())

    def forward(self, coordinates, device=None):
        return self.cos, self.sin


def split_rotary(hidden, frequencies):
    """Functional split RoPE; ONNX cannot retain the source's view mutations."""
    cos, sin = frequencies
    batch, heads, sequence, half = cos.shape
    hidden = hidden.reshape(batch, sequence, heads, 2 * half).transpose(1, 2)
    first, second = hidden.chunk(2, dim=-1)
    result = torch.cat(
        (torch.addcmul(first * cos, -sin, second), torch.addcmul(second * cos, sin, first)), dim=-1
    )
    return result.transpose(1, 2).reshape(batch, sequence, heads * 2 * half)


class Attention:
    """Published gated LTX attention with functional split-rotary products."""

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        query_rotary_emb=None,
        key_rotary_emb=None,
        perturbation_mask=None,
        all_perturbed=False,
    ):
        if perturbation_mask is not None or all_perturbed:
            raise NotImplementedError("joy_echo does not support perturbed attention")
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        batch, sequence, _ = context.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence, batch)
            attention_mask = attention_mask.reshape(batch, attn.heads, -1, attention_mask.shape[-1])
        query = attn.norm_q(attn.to_q(hidden_states))
        key = attn.norm_k(attn.to_k(context))
        value = attn.to_v(context)
        if query_rotary_emb is not None:
            if attn.rope_type != "split":
                raise NotImplementedError("joy_echo requires split rotary attention")
            query = split_rotary(query, query_rotary_emb)
            key = split_rotary(key, query_rotary_emb if key_rotary_emb is None else key_rotary_emb)
        query = query.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        result = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        ).transpose(1, 2)
        if attn.to_gate_logits is not None:
            gates = 2.0 * torch.sigmoid(attn.to_gate_logits(hidden_states))
            result = result * gates[:, :, :, None]
        result = result.flatten(2, 3)
        return attn.to_out[1](attn.to_out[0](result))


def lower_attention(module):
    from diffusers.models.transformers.transformer_ltx2 import LTX2Attention

    for child in module.modules():
        if isinstance(child, LTX2Attention):
            child.set_processor(Attention())


class FixedTimesteps(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        half = original.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device="cuda")
        self.register_buffer(
            "frequencies", torch.exp(exponent / (half - original.downscale_freq_shift)).cpu()
        )
        self.flip = original.flip_sin_to_cos
        self.scale = original.scale

    def forward(self, time):
        phase = time[:, None].float() * self.frequencies[None] * self.scale
        sin, cos = torch.sin(phase), torch.cos(phase)
        return torch.cat((cos, sin) if self.flip else (sin, cos), dim=-1)


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        video = model.rope.prepare_video_coords(1, 2, 8, 8, torch.device("cpu"), fps=24.0)
        audio = model.audio_rope.prepare_audio_coords(1, 9, torch.device("cpu"))
        self.register_buffer("video_coords", video)
        self.register_buffer("audio_coords", audio)
        for name, coords in (
            ("rope", video),
            ("audio_rope", audio),
            ("cross_attn_rope", video[:, :1]),
            ("cross_attn_audio_rope", audio[:, :1]),
        ):
            setattr(model, name, FixedRotary(getattr(model, name), coords))
        for child in model.modules():
            if hasattr(child, "time_proj") and child.time_proj.__class__.__name__ == "Timesteps":
                child.time_proj = FixedTimesteps(child.time_proj)
        lower_denoiser_norms(model)
        lower_attention(model)

    def forward(self, video, audio, video_context, audio_context, attention_mask, sigma):
        time = sigma.reshape(1, 1) * 1000.0
        return self.model(
            hidden_states=video.permute(0, 1, 3, 4, 2).reshape(1, 128, 128),
            audio_hidden_states=audio,
            encoder_hidden_states=video_context,
            audio_encoder_hidden_states=audio_context,
            timestep=time.expand(1, 128),
            audio_timestep=time.expand(1, 9),
            sigma=time,
            audio_sigma=time,
            encoder_attention_mask=attention_mask,
            audio_encoder_attention_mask=attention_mask,
            video_coords=self.video_coords,
            audio_coords=self.audio_coords,
            use_cross_timestep=True,
            return_dict=False,
        )


class VideoDecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_norms(model)

    def forward(self, video):
        latent = video.permute(0, 2, 1, 3, 4)
        latent = (
            latent * self.model.latents_std[None, :, None, None, None]
            + self.model.latents_mean[None, :, None, None, None]
        )
        result = self.model.decode(latent, return_dict=False)[0]
        return (result / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)


class AudioDecodeGraph(torch.nn.Module):
    def __init__(self, model, vocoder):
        super().__init__()
        self.model = model
        self.vocoder = vocoder
        lower_norms(model)
        lower_norms(vocoder)
        lower_audio_filters(vocoder)

    def forward(self, audio):
        latent = (
            audio * self.model.latents_std[None, None, :] + self.model.latents_mean[None, None, :]
        )
        latent = latent.reshape(1, 9, 8, 16).permute(0, 2, 1, 3)
        mel = self.model.decode(latent, return_dict=False)[0]
        return self.vocoder(mel)


class StaticAudioFilter(torch.nn.Module):
    """The published depthwise sinc convolution with a fixed channel count."""

    def __init__(self, original, up):
        super().__init__()
        self.register_buffer("filter", original.filter)
        self.up = up
        self.ratio = original.ratio
        self.mode = original.padding_mode
        self.pad_left = original.pad_left
        self.pad_right = original.pad_right
        self.pad = original.pad if up else 0
        self.use_padding = True if up else original.use_padding

    def forward(self, hidden):
        channels = int(hidden.shape[1])
        kernel = self.filter.expand(channels, -1, -1)
        if self.up:
            hidden = torch.nn.functional.pad(hidden, (self.pad, self.pad), mode=self.mode)
            hidden = self.ratio * torch.nn.functional.conv_transpose1d(
                hidden, kernel, stride=self.ratio, groups=channels
            )
            return hidden[..., self.pad_left : -self.pad_right]
        if self.use_padding:
            hidden = torch.nn.functional.pad(
                hidden, (self.pad_left, self.pad_right), mode=self.mode
            )
        return torch.nn.functional.conv1d(hidden, kernel, stride=self.ratio, groups=channels)


def lower_audio_filters(module):
    from diffusers.pipelines.ltx2.vocoder import UpSample1d, DownSample1d

    for name, child in list(module.named_children()):
        if isinstance(child, (UpSample1d, DownSample1d)):
            setattr(module, name, StaticAudioFilter(child, isinstance(child, UpSample1d)))
        else:
            lower_audio_filters(child)


def export_plan(module, inputs, names, outputs, directory: Path, *, verbose=False):
    import tensorrt as trt

    if any(isinstance(child, FusedRootMeanSquareNorm) for child in module.modules()):
        from .native_kernels import register_rms_norm

        register_rms_norm()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=list(outputs),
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
            "joy_echo import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("joy_echo graph inputs disagree with the native contract")
    if network.num_outputs != len(outputs):
        raise ValueError("joy_echo graph output count disagrees with the native contract")
    for index, name in enumerate(outputs):
        network.get_output(index).name = name
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("joy_echo TensorRT build failed")
    return memoryview(plan)
