# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time graph adapters for the pinned Diffusers LTX-2 implementation.

Only TensorRT plans execute in the family runtime. These adapters preserve
the upstream math while exposing fixed, explicit native engine boundaries.
"""

import torch
from torch import nn


class ExportRMSNorm(nn.Module):
    """Expose native RMSNorm's FP32 accumulation to the ONNX exporter."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class ExportActivation(nn.Module):
    """Retain fused PyTorch activation arithmetic before its BF16 rounding."""

    def __init__(self, activation):
        super().__init__()
        self.activation = activation

    def forward(self, x):
        return self.activation(x.float()).to(x.dtype)


class ExportProjectedGELU(nn.Module):
    """Keep the BF16 projection separate from GELU's FP32 interior math."""

    def __init__(self, activation):
        super().__init__()
        self.proj = activation.proj
        self.approximate = activation.approximate

    def forward(self, x):
        projected = self.proj(x)
        return torch.nn.functional.gelu(projected.float(), approximate=self.approximate).to(
            projected.dtype
        )


class ConditioningLinear(nn.Module):
    """Accumulate short partial dot products in FP32 before rounding to BF16."""

    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x):
        rows = x.reshape(-1, self.in_features).float()
        weight = self.weight.float()
        block_width = 256
        if self.in_features <= block_width:
            bias = self.bias.float() if self.bias is not None else None
            result = nn.functional.linear(rows, weight, bias)
        else:
            padding = -self.in_features % block_width
            if padding:
                rows = nn.functional.pad(rows, (0, padding))
                weight = nn.functional.pad(weight, (0, padding))
            blocks = (self.in_features + padding) // block_width
            partials = rows.reshape(-1, blocks, block_width).permute(1, 0, 2) @ weight.reshape(
                self.out_features, blocks, block_width
            ).permute(1, 2, 0)
            result = partials.sum(0)
            if self.bias is not None:
                result = result + self.bias.float()
        return result.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


class FixedRoPE(nn.Module):
    """Evaluate static position geometry in its original precision at build time."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("cos", values[0].float())
        self.register_buffer("sin", values[1].float())

    def forward(self, *args, **kwargs):
        return self.cos, self.sin


class FixedTimestepEmbedding(nn.Module):
    """Preserve upstream BF16 conditioning for the bundle's fixed schedule."""

    def __init__(self, module, timesteps, batch_size):
        super().__init__()
        times = timesteps.detach().float().cpu().flatten().clone()
        modulation, embedding = [], []
        with torch.inference_mode():
            for time in times:
                values, hidden = module(
                    time.repeat(batch_size), batch_size=batch_size, hidden_dtype=torch.bfloat16
                )
                modulation.append(values[0])
                embedding.append(hidden[0])
        self.register_buffer("timesteps", times)
        self.register_buffer("modulation", torch.stack(modulation))
        self.register_buffer("embedding", torch.stack(embedding))

    def forward(self, timestep, batch_size=None, hidden_dtype=None):
        index = (timestep.flatten()[:, None] - self.timesteps[None, :]).abs().argmin(-1)
        return self.modulation[index], self.embedding[index]


def preserve_bf16_elementwise_rounding(path):
    """Retain separate PyTorch BF16 arithmetic boundaries in exported graphs."""
    import onnx
    from onnx import TensorProto, helper

    # The weights stay in their external files. Shape inference only
    # supplies the tensor types needed to select the BF16 arithmetic.
    model = onnx.load(path, load_external_data=False)
    typed = onnx.shape_inference.infer_shapes(model)
    bf16 = {
        value.name
        for value in (*typed.graph.value_info, *typed.graph.output)
        if value.type.tensor_type.elem_type == TensorProto.BFLOAT16
    }
    products = {node.output[0] for node in model.graph.node if node.op_type == "MatMul"}
    nodes = []
    for node in model.graph.node:
        if node.op_type not in ("Add", "Mul") or node.output[0] not in bf16:
            nodes.append(node)
            continue
        # PyTorch applies the bias inside its linear projection, so keep
        # MatMul and its bias available for TensorRT to lower together.
        if node.op_type == "Add" and products.intersection(node.input):
            nodes.append(node)
            continue
        # A BF16 multiply and add can fuse into one rounding in TensorRT.
        # Compute each operation in FP32 and round its result separately.
        output = node.output[0]
        name = node.name or output
        for i, operand in enumerate(node.input):
            promoted = f"{name}_operand_{i}_fp32"
            nodes.append(
                helper.make_node("Cast", [operand], [promoted], name=promoted, to=TensorProto.FLOAT)
            )
            node.input[i] = promoted
        node.output[0] = f"{output}_fp32"
        nodes.append(node)
        nodes.append(
            helper.make_node(
                "Cast",
                [node.output[0]],
                [output],
                name=f"{name}_round_bf16",
                to=TensorProto.BFLOAT16,
            )
        )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, path)


def _rotary(x, values):
    cos, sin = values
    batch, heads, length, half = cos.shape
    rows = x.reshape(batch, length, heads, 2 * half).transpose(1, 2).float()
    first, second = rows.chunk(2, dim=-1)
    # Upstream addcmul retains the product-and-add rounding of split RoPE.
    y = torch.cat(
        (torch.addcmul(first * cos, -sin, second), torch.addcmul(second * cos, sin, first)),
        dim=-1,
    )
    return y.transpose(1, 2).reshape(batch, length, heads * 2 * half).to(x.dtype)


class ExportAttention:
    """Decompose SDPA with its FP32 probability arithmetic and BF16 boundary.

    Projections, q/k normalization and split RoPE follow the official
    LTX2AudioVideoAttnProcessor. Keeping SDPA arithmetic in FP32 avoids an
    extra BF16 rounding at each decomposed matmul/softmax operation.
    """

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        query_rotary_emb=None,
        key_rotary_emb=None,
    ):
        source = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = attn.norm_q(attn.to_q(hidden_states))
        key = attn.norm_k(attn.to_k(source))
        value = attn.to_v(source)
        if query_rotary_emb is not None:
            query = _rotary(query, query_rotary_emb)
            key = _rotary(key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb)
        b, qlen, dim = query.shape
        klen = key.shape[1]
        width = dim // attn.heads
        q = query.reshape(b, qlen, attn.heads, width).transpose(1, 2).float()
        k = key.reshape(b, klen, attn.heads, width).transpose(1, 2).float()
        v = value.reshape(b, klen, attn.heads, width).transpose(1, 2).float()
        # The official math SDPA backend splits scaling across Q and K.
        # Scaling the completed dot product changes BF16 rounding downstream.
        scores = (q * (width**-0.25)) @ (k * (width**-0.25)).transpose(-1, -2)
        if attention_mask is not None:
            scores = scores + attention_mask.reshape(b, 1, -1, klen).float()
        out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, qlen, dim).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](out))


def prepare_export(module):
    """Lower only math whose fused PyTorch op lacks the required ONNX boundary."""
    from diffusers.models.transformers.transformer_ltx2 import LTX2Attention
    from diffusers.models.activations import GELU
    from transformers.activations import PytorchGELUTanh

    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, ExportRMSNorm(child))
        elif isinstance(child, (nn.GELU, nn.SiLU, PytorchGELUTanh)):
            setattr(module, name, ExportActivation(child))
        elif isinstance(child, GELU):
            setattr(module, name, ExportProjectedGELU(child))
        else:
            prepare_export(child)
    if isinstance(module, LTX2Attention):
        module.set_processor(ExportAttention())
    return module.eval()


def prepare_conditioning_export(module):
    module = prepare_export(module)
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child.weight.dtype == torch.bfloat16:
                setattr(parent, name, ConditioningLinear(child))
    return module


class TextGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = prepare_conditioning_export(model)

    def forward(self, input_ids, attention_mask):
        positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
        distance = positions[:, None] - positions[None, :]
        valid = attention_mask.bool()[:, None, None, :]
        causal = (distance >= 0)[None, None] & valid
        sliding = causal & (distance < self.model.config.sliding_window)[None, None]
        masks = {
            "full_attention": torch.where(causal, 0.0, torch.finfo(torch.bfloat16).min).to(
                torch.bfloat16
            ),
            "sliding_attention": torch.where(sliding, 0.0, torch.finfo(torch.bfloat16).min).to(
                torch.bfloat16
            ),
        }
        states = self.model(
            input_ids=input_ids.long(),
            attention_mask=masks,
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states
        x = torch.stack(states, dim=-1)
        # Official LTX2Pipeline._pack_text_embeds: one normalization per layer,
        # over the actual (unpadded) token positions and hidden channels.
        mask = attention_mask.bool()[:, :, None, None]
        masked = x.masked_fill(~mask, 0)
        count = (attention_mask.sum(-1) * x.shape[2]).reshape(-1, 1, 1, 1)
        mean = masked.sum(dim=(1, 2), keepdim=True) / (count + 1e-6)
        low = x.masked_fill(~mask, float("inf")).amin(dim=(1, 2), keepdim=True)
        high = x.masked_fill(~mask, -float("inf")).amax(dim=(1, 2), keepdim=True)
        y = ((x - mean) / (high - low + 1e-6)) * 8
        return y.masked_fill(~mask, 0).to(x.dtype).flatten(2).float()


class ConnectorsGraph(nn.Module):
    def __init__(self, model, length, batch_size=1):
        super().__init__()
        self.model = prepare_conditioning_export(model)
        self.length = length
        for branch in (model.video_connector, model.audio_connector):
            branch.rope = FixedRoPE(branch.rope(batch_size, length, device=torch.device("cpu")))

    def branch(self, branch, projected, mask):
        # The pipeline uses left-padded text. Compact valid tokens using a
        # fixed-size Gather rather than a data-dependent NonZero/pad operation.
        positions = torch.arange(self.length, device=projected.device)
        valid = mask.sum(-1, keepdim=True)
        indices = torch.clamp(positions[None] + self.length - valid, max=self.length - 1)
        rows = torch.gather(
            projected, 1, indices.long()[:, :, None].expand(-1, -1, projected.shape[-1])
        )
        registers = branch.learnable_registers.repeat(
            self.length // branch.num_learnable_registers, 1
        )[None]
        hidden = torch.where((positions[None] < valid)[:, :, None], rows, registers)
        rotary = branch.rope()
        for block in branch.transformer_blocks:
            hidden = block(hidden, attention_mask=None, rotary_emb=rotary)
        return branch.norm_out(hidden)

    def forward(self, prompt_embeds, attention_mask):
        projected = self.model.text_proj_in(prompt_embeds.to(torch.bfloat16))
        video = self.branch(self.model.video_connector, projected, attention_mask)
        audio = self.branch(self.model.audio_connector, projected, attention_mask)
        return video.float(), audio.float(), torch.ones_like(attention_mask).float()


class JointGraph(nn.Module):
    def __init__(self, model, frames, height, width, audio_tokens, batch_size=1, timesteps=None):
        super().__init__()
        if timesteps is not None:
            gate_scale = (
                model.config.cross_attn_timestep_scale_multiplier
                / model.config.timestep_scale_multiplier
            )
            for name, times in (
                ("time_embed", timesteps),
                ("audio_time_embed", timesteps),
                ("av_cross_attn_video_scale_shift", timesteps),
                ("av_cross_attn_audio_scale_shift", timesteps),
                ("av_cross_attn_video_a2v_gate", timesteps * gate_scale),
                ("av_cross_attn_audio_v2a_gate", timesteps * gate_scale),
            ):
                setattr(
                    model, name, FixedTimestepEmbedding(getattr(model, name), times, batch_size)
                )
        self.model = prepare_export(model)
        self.frames, self.height, self.width = frames, height, width
        self.audio_tokens = audio_tokens
        device = torch.device("cpu")
        video_coords = model.rope.prepare_video_coords(
            batch_size, frames, height, width, device, fps=24.0
        )
        audio_coords = model.audio_rope.prepare_audio_coords(batch_size, audio_tokens, device)
        model.rope = FixedRoPE(model.rope(video_coords, device=device))
        model.audio_rope = FixedRoPE(model.audio_rope(audio_coords, device=device))
        model.cross_attn_rope = FixedRoPE(model.cross_attn_rope(video_coords[:, :1], device=device))
        model.cross_attn_audio_rope = FixedRoPE(
            model.cross_attn_audio_rope(audio_coords, device=device)
        )
        self.register_buffer("video_coords", video_coords)
        self.register_buffer("audio_coords", audio_coords)

    def forward(
        self, video_latents, audio_latents, video_context, audio_context, text_mask, timestep
    ):
        video, audio = self.model(
            hidden_states=video_latents.to(torch.bfloat16),
            audio_hidden_states=audio_latents.to(torch.bfloat16),
            encoder_hidden_states=video_context.to(torch.bfloat16),
            audio_encoder_hidden_states=audio_context.to(torch.bfloat16),
            timestep=timestep,
            encoder_attention_mask=text_mask,
            audio_encoder_attention_mask=text_mask,
            video_coords=self.video_coords,
            audio_coords=self.audio_coords,
            return_dict=False,
        )
        return video.float(), audio.float()
