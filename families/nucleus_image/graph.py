# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL conditioning, expert-choice flow denoising and Qwen image decoding."""

from pathlib import Path
import gc
import math
import numpy as np
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        positions = torch.arange(256)
        self.register_buffer("positions", positions[None])
        self.register_buffer("causal", positions[None] <= positions[:, None])

    def forward(self, input_ids, attention_mask):
        tokens = input_ids.shape[1]
        causal = self.causal[:tokens, :tokens]
        allowed = causal[None, None] & attention_mask[:, None, None, :].bool()
        mask = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)
        return self.model(
            input_ids=input_ids.long(),
            attention_mask=mask,
            position_ids=self.positions[:, :tokens],
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-8]


class EqualCapacityExperts(torch.nn.Module):
    """Express the source's per-expert SwiGLU products in the exported graph."""

    def __init__(self, original):
        super().__init__()
        self.gate_up_proj = original.gate_up_proj
        self.down_proj = original.down_proj
        self.num_experts = original.num_experts
        self.hidden_size = original.hidden_size

    def forward(self, hidden):
        shape = hidden.shape
        by_expert = hidden.reshape(self.num_experts, -1, self.hidden_size)
        outputs = []
        # Preserve each expert's independent matrix products. A batched
        # matrix product changes rounding enough to affect subsequent routing.
        for values, gate_up, down in zip(
            by_expert.unbind(0), self.gate_up_proj.unbind(0), self.down_proj.unbind(0), strict=True
        ):
            gate, up = torch.mm(values, gate_up).chunk(2, dim=-1)
            outputs.append(torch.mm(torch.nn.functional.silu(gate) * up, down))
        return torch.stack(outputs).reshape(shape)


def accumulate_by_expert(base, indices, updates):
    # Each expert's TopK selects unique tokens. Update one expert at a time
    # to preserve the source's accumulation order without colliding writes.
    for tokens, values in zip(indices.unbind(0), updates.unbind(0), strict=True):
        total = base[tokens] + values
        rows = tokens[:, None].expand(-1, base.shape[1])
        base = base.scatter(0, rows, total)
    return base


class ExpertChoice(torch.nn.Module):
    """Published expert-choice routing and shared-base scatter accumulation."""

    def __init__(self, original):
        super().__init__()
        self.gate = original.gate
        self.shared_expert = original.shared_expert
        self.experts = EqualCapacityExperts(original.experts)
        self.capacity_factor = original.capacity_factor
        self.num_experts = original.num_experts
        self.use_sigmoid = original.use_sigmoid
        self.route_scale = original.route_scale

    def forward(self, hidden_states, hidden_states_unmodulated, timestep=None):
        import math

        batch, sequence, dim = hidden_states.shape
        expanded = timestep[:, None].expand(batch, sequence, -1)
        logits = self.gate(torch.cat((expanded, hidden_states_unmodulated), dim=-1))
        scores = (
            torch.sigmoid(logits.float())
            if self.use_sigmoid
            else torch.softmax(logits.float(), dim=-1)
        )
        affinity = scores.transpose(1, 2)
        capacity = max(1, math.ceil(self.capacity_factor * sequence / self.num_experts))
        selected = affinity.topk(capacity, dim=-1).indices
        indices = selected.reshape(self.num_experts, capacity)
        gating = affinity.gather(-1, selected).reshape(self.num_experts, capacity, 1)
        score_sums = accumulate_by_expert(gating.new_zeros((sequence, 1)), indices, gating)
        gating = gating / (score_sums[indices] + 1e-12) * self.route_scale
        routed = self.experts(hidden_states.reshape(sequence, dim)[indices.flatten()])
        routed = routed.reshape(self.num_experts, capacity, dim) * gating
        shared = self.shared_expert(hidden_states).reshape(sequence, dim)
        return accumulate_by_expert(shared, indices, routed).reshape(batch, sequence, dim)


def rotate(hidden, cosine, sine):
    # The source complex product uses adjacent real/imaginary pairs.
    real, imaginary = hidden[..., 0::2], hidden[..., 1::2]
    cosine, sine = cosine[None, :, None], sine[None, :, None]
    # Keep the cosine product first in both components to match the source
    # complex multiply's fused FP32 rounding.
    return torch.stack(
        (real * cosine - imaginary * sine, imaginary * cosine + real * sine), dim=-1
    ).flatten(-2)


class JointAttention:
    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        cached_txt_key=None,
        cached_txt_value=None,
    ):
        heads = attn.heads
        head_dim = attn.inner_dim // heads
        kv_heads = attn.inner_kv_dim // head_dim
        query = attn.to_q(hidden_states).unflatten(-1, (heads, head_dim))
        image_key = attn.to_k(hidden_states).unflatten(-1, (kv_heads, head_dim))
        image_value = attn.to_v(hidden_states).unflatten(-1, (kv_heads, head_dim))
        query, image_key = attn.norm_q(query), attn.norm_k(image_key)
        image_cos, image_sin, text_cos, text_sin = image_rotary_emb
        query = rotate(query, image_cos, image_sin)
        image_key = rotate(image_key, image_cos, image_sin)
        text_key = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (kv_heads, head_dim))
        text_value = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (kv_heads, head_dim))
        text_key = rotate(attn.norm_added_k(text_key), text_cos, text_sin)
        key = torch.cat((image_key, text_key), dim=1).repeat_interleave(heads // kv_heads, dim=2)
        value = torch.cat((image_value, text_value), dim=1).repeat_interleave(
            heads // kv_heads, dim=2
        )
        result = (
            torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
            .transpose(1, 2)
            .flatten(2)
        )
        return attn.to_out[1](attn.to_out[0](result))


class FixedTimesteps(torch.nn.Module):
    """Preserve the reference device's FP32 frequency lattice during export."""

    def __init__(self, projection, device):
        super().__init__()
        self.num_channels = projection.num_channels
        self.flip_sin_to_cos = projection.flip_sin_to_cos
        self.downscale_freq_shift = projection.downscale_freq_shift
        self.scale = projection.scale
        if self.num_channels % 2:
            raise NotImplementedError("nucleus_image requires even timestep width")
        half = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=device)
        exponent = exponent / (half - self.downscale_freq_shift)
        self.register_buffer("frequency", torch.exp(exponent))

    def forward(self, timestep):
        phase = timestep[:, None].float() * self.frequency[None]
        phase = self.scale * phase
        sine, cosine = torch.sin(phase), torch.cos(phase)
        return torch.cat((cosine, sine) if self.flip_sin_to_cos else (sine, cosine), dim=1)


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # CPU constant folding otherwise reevaluates exp, changing frequencies
        # by one ULP from the original CUDA projection. At flow timestep 2/3,
        # the resulting phase error can change expert-choice routing.
        model.time_text_embed.time_proj = FixedTimesteps(
            model.time_text_embed.time_proj, next(model.time_text_embed.parameters()).device
        )
        from diffusers.models.transformers.transformer_nucleusmoe_image import NucleusMoELayer

        for block in model.transformer_blocks:
            if isinstance(block.img_mlp, NucleusMoELayer):
                block.img_mlp = ExpertChoice(block.img_mlp)
            block.attn.set_processor(JointAttention())
        image, text = model.pos_embed(
            [(1, 32, 32)], device=torch.device("cpu"), max_txt_seq_len=256
        )
        for name, value in (
            ("image_cos", image.real),
            ("image_sin", image.imag),
            ("text_cos", text.real),
            ("text_sin", text.imag),
        ):
            self.register_buffer(name, value.contiguous())

    def forward(self, sample, conditioning, attention_mask, timestep):
        packed = sample.reshape(1, 16, 32, 2, 32, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, 1024, 64)
        hidden = self.model.img_in(packed)
        conditioning = self.model.txt_norm(conditioning)
        embedding = self.model.time_text_embed(timestep, hidden)
        allowed = torch.cat(
            (torch.ones((1, 1024), device=sample.device, dtype=torch.bool), attention_mask.bool()),
            dim=1,
        )
        mask = torch.where(allowed[:, None, None], 0.0, torch.finfo(torch.float32).min)
        tokens = conditioning.shape[1]
        rotary = (self.image_cos, self.image_sin, self.text_cos[:tokens], self.text_sin[:tokens])
        for block in self.model.transformer_blocks:
            hidden = block(
                hidden_states=hidden,
                encoder_hidden_states=conditioning,
                temb=embedding,
                image_rotary_emb=rotary,
                attention_kwargs={"attention_mask": mask},
            )
        prediction = self.model.proj_out(self.model.norm_out(hidden, embedding))
        return (
            prediction.reshape(1, 32, 32, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, 64, 64)
        )


class ExactSpatialDouble(torch.nn.Module):
    """Integer 2x nearest-exact resize as an equivalent graph of repeats."""

    def forward(self, hidden):
        return hidden.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def lower_upsamplers(module):
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageUpsample

    for name, child in list(module.named_children()):
        if isinstance(child, QwenImageUpsample):
            if child.mode != "nearest-exact" or tuple(child.scale_factor) != (2.0, 2.0):
                raise NotImplementedError(
                    "nucleus_image requires the published 2x spatial upsamplers"
                )
            setattr(module, name, ExactSpatialDouble())
        else:
            lower_upsamplers(child)


class SpatialAttention(torch.nn.Module):
    """Qwen-Image attention with explicit QKV geometry for the ONNX importer."""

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
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageAttentionBlock

    for name, child in list(module.named_children()):
        if isinstance(child, QwenImageAttentionBlock):
            setattr(module, name, SpatialAttention(child))
        else:
            lower_decoder_attention(child)


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_upsamplers(model)
        lower_decoder_attention(model.decoder)
        self.register_buffer(
            "mean", torch.tensor(model.config.latents_mean).reshape(1, 16, 1, 1, 1)
        )
        self.register_buffer("std", torch.tensor(model.config.latents_std).reshape(1, 16, 1, 1, 1))

    def forward(self, latents):
        image = self.model.decode(latents[:, :, None] * self.std + self.mean, return_dict=False)[0][
            :, :, 0
        ]
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(module, inputs, names, output, directory: Path, verbose=False, *, text_inputs=()):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    dynamic_axes = {name: {1: "text_tokens"} for name in text_inputs}
    if dynamic_axes and output == "conditioning":
        dynamic_axes[output] = {1: "text_tokens"}
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
            dynamic_axes=dynamic_axes or None,
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )
    # The ONNX external tensors now own the exported weights. Release the
    # checkpoint before TensorRT imports and optimizes the same component.
    del module
    gc.collect()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    if not trt.init_libnvinfer_plugins(logger, ""):
        raise RuntimeError("nucleus_image cannot initialize TensorRT plugins")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "nucleus_image import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("nucleus_image graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if text_inputs:
        profile = builder.create_optimization_profile()
        for name, tensor in zip(names, inputs, strict=True):
            if name in text_inputs:
                batch, _, *features = tensor.shape
                profile.set_shape(
                    name,
                    (batch, 8, *features),
                    (batch, 128, *features),
                    (batch, 256, *features),
                )
        if config.add_optimization_profile(profile) < 0:
            raise ValueError("nucleus_image cannot add the text profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("nucleus_image TensorRT component build failed")
    return memoryview(plan)


def compile_schedules(scheduler):
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count, sigmas=np.linspace(1.0, 1 / count, count), mu=0.63)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": (scheduler.timesteps.float() / 1000).tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
