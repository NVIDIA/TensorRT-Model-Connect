# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed Pixtral graphs with the published MLX affine checkpoint encoding."""

import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def dequantize(packed, scales, biases):
    """Decode affine uint4 to FP16, rounding the real weight once."""
    if (
        packed.dtype != torch.uint32
        or scales.dtype != torch.float16
        or biases.dtype != scales.dtype
    ):
        raise ValueError("pixtral_mlx requires uint32 words and FP16 affine parameters")
    if (
        packed.ndim != 2
        or scales.shape != biases.shape
        or scales.shape != (packed.shape[0], packed.shape[1] // 8)
    ):
        raise ValueError("pixtral_mlx requires 64-element affine groups")
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    values = (
        ((packed.to(torch.int64).unsqueeze(2) >> shifts) & 15)
        .reshape(packed.shape[0], packed.shape[1] * 8)
        .float()
    )
    values = values * scales.float().repeat_interleave(64, 1) + biases.float().repeat_interleave(
        64, 1
    )
    return values.half()


class Weights:
    def __init__(self, directory):
        from safetensors import safe_open

        self.directory = Path(directory).resolve()
        self.mapping = json.loads((self.directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.handles = {}
        self.used = set()
        for filename in set(self.mapping.values()):
            relative = Path(filename)
            path = (self.directory / relative).resolve()
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not path.is_relative_to(self.directory)
                or path.suffix != ".safetensors"
            ):
                raise ValueError("pixtral_mlx checkpoint contains an unsafe weight path")
            self.handles[filename] = safe_open(str(path), framework="pt", device="cpu")

    def tensor(self, name, shape=None):
        value = self.handles[self.mapping[name]].get_tensor(name)
        self.used.add(name)
        if shape is not None and tuple(value.shape) != tuple(shape):
            raise ValueError("pixtral_mlx checkpoint shape mismatch: " + name)
        return value

    def half(self, name, shape):
        value = self.tensor(name, shape)
        if value.dtype != torch.float16:
            raise ValueError("pixtral_mlx requires FP16 unquantized parameters: " + name)
        return value

    def matrix(self, name, rows, columns):
        if name + ".scales" in self.mapping:
            return dequantize(
                self.tensor(name + ".weight", (rows, columns // 8)),
                self.tensor(name + ".scales", (rows, columns // 64)),
                self.tensor(name + ".biases", (rows, columns // 64)),
            )
        return self.half(name + ".weight", (rows, columns))

    def finish(self):
        # The publisher's loader discards these obsolete precomputed tables.
        unused = {
            name
            for name in self.mapping.keys() - self.used
            if not name.endswith(".rotary_emb.inv_freq")
        }
        if unused:
            raise ValueError(
                "pixtral_mlx checkpoint has unused parameters: " + ", ".join(sorted(unused))
            )


class Linear(nn.Module):
    def __init__(self, weights, name, inputs, outputs, bias=False):
        super().__init__()
        self.weight = nn.Parameter(weights.matrix(name, outputs, inputs), requires_grad=False)
        self.bias = (
            nn.Parameter(weights.half(name + ".bias", (outputs,)), requires_grad=False)
            if bias
            else None
        )

    def forward(self, hidden):
        value = F.linear(hidden, self.weight)
        return value if self.bias is None else value + self.bias


class RMSNorm(nn.Module):
    def __init__(self, weights, name, width, epsilon=1e-5):
        super().__init__()
        self.weight = nn.Parameter(weights.half(name + ".weight", (width,)), requires_grad=False)
        self.epsilon = epsilon

    def forward(self, hidden):
        value = hidden.float()
        normalized = value * torch.rsqrt(
            value.square().mean(hidden.ndim - 1, keepdim=True) + self.epsilon
        )
        return (normalized * self.weight.float()).half()


def rotate_half(hidden):
    width = hidden.shape[3]
    return torch.cat((-hidden[:, :, :, width // 2 : width], hidden[:, :, :, : width // 2]), dim=3)


def attend(query, key, value, causal=False):
    groups = query.shape[1] // key.shape[1]

    def expand_heads(hidden):
        return (
            hidden[:, :, None]
            .expand(hidden.shape[0], hidden.shape[1], groups, hidden.shape[2], hidden.shape[3])
            .reshape(hidden.shape[0], query.shape[1], hidden.shape[2], hidden.shape[3])
        )

    key, value = expand_heads(key), expand_heads(value)
    scores = (query.float() @ key.float().transpose(2, 3)) * (query.shape[3] ** -0.5)
    if causal:
        positions = torch.arange(query.shape[2], device=query.device)
        future = positions[None, :] > positions[:, None]
        scores = scores.masked_fill(future[None, None], torch.finfo(torch.float32).min)
    return (scores.softmax(dim=3) @ value.float()).half()


class Attention(nn.Module):
    def __init__(self, weights, name, width, heads, kv_heads, head_dim, language):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.language = language
        self.q = Linear(weights, name + ".q_proj", width, heads * head_dim)
        self.k = Linear(weights, name + ".k_proj", width, kv_heads * head_dim)
        self.v = Linear(weights, name + ".v_proj", width, kv_heads * head_dim)
        self.o = Linear(weights, name + ".o_proj", heads * head_dim, width)

    def forward(self, hidden, cosine, sine):
        batch, length, _ = hidden.shape
        query = self.q(hidden).reshape(batch, length, self.heads, self.head_dim).permute(0, 2, 1, 3)
        key = (
            self.k(hidden).reshape(batch, length, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        )
        value = (
            self.v(hidden).reshape(batch, length, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        )
        if self.language:
            query = (query.float() * cosine + rotate_half(query).float() * sine).half()
            key = (key.float() * cosine + rotate_half(key).float() * sine).half()
        else:
            query = query * cosine + rotate_half(query) * sine
            key = key * cosine + rotate_half(key) * sine
        result = attend(query, key, value, causal=self.language)
        return self.o(result.permute(0, 2, 1, 3).reshape(batch, length, self.heads * self.head_dim))


class FeedForward(nn.Module):
    def __init__(self, weights, name, width, intermediate):
        super().__init__()
        self.gate = Linear(weights, name + ".gate_proj", width, intermediate)
        self.up = Linear(weights, name + ".up_proj", width, intermediate)
        self.down = Linear(weights, name + ".down_proj", intermediate, width)

    def forward(self, hidden):
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class Block(nn.Module):
    def __init__(self, weights, name, language):
        super().__init__()
        width, intermediate, heads, kv_heads, head_dim = (
            (5120, 14336, 32, 8, 128) if language else (1024, 4096, 16, 16, 64)
        )
        self.norm1 = RMSNorm(
            weights, name + (".input_layernorm" if language else ".attention_norm"), width
        )
        self.norm2 = RMSNorm(
            weights, name + (".post_attention_layernorm" if language else ".ffn_norm"), width
        )
        self.attention = Attention(
            weights,
            name + (".self_attn" if language else ".attention"),
            width,
            heads,
            kv_heads,
            head_dim,
            language,
        )
        self.feed_forward = FeedForward(
            weights, name + (".mlp" if language else ".feed_forward"), width, intermediate
        )

    def forward(self, hidden, cosine, sine):
        hidden = hidden + self.attention(self.norm1(hidden), cosine, sine)
        return hidden + self.feed_forward(self.norm2(hidden))


class VisionGraph(nn.Module):
    def __init__(self, weights):
        super().__init__()
        prefix = "vision_tower.vision_model"
        self.conv = nn.Parameter(
            weights.half(prefix + ".patch_conv.weight", (1024, 16, 16, 3))
            .permute(0, 3, 1, 2)
            .contiguous(),
            requires_grad=False,
        )
        self.norm = RMSNorm(weights, prefix + ".ln_pre", 1024)
        self.blocks = nn.ModuleList(
            [Block(weights, prefix + ".transformer.layers." + str(i), False) for i in range(24)]
        )
        self.project1 = Linear(weights, "multi_modal_projector.linear_1", 1024, 5120, True)
        self.project2 = Linear(weights, "multi_modal_projector.linear_2", 5120, 5120, True)
        frequency = 1.0 / (10000.0 ** (torch.arange(0, 64, 2).float() / 64))
        vertical = torch.outer(torch.arange(32), frequency[::2])[:, None].expand(32, 32, 16)
        horizontal = torch.outer(torch.arange(32), frequency[1::2])[None].expand(32, 32, 16)
        phase = torch.cat((vertical, horizontal), dim=2).reshape(1024, 32)
        phase = torch.cat((phase, phase), dim=1)
        self.register_buffer("cosine", phase.cos().half()[None, None])
        self.register_buffer("sine", phase.sin().half()[None, None])

    def forward(self, pixel_values):
        hidden = F.conv2d(pixel_values.half(), self.conv, stride=16).flatten(2).transpose(1, 2)
        hidden = self.norm(hidden)
        for block in self.blocks:
            hidden = block(hidden, self.cosine, self.sine)
        return self.project2(F.gelu(self.project1(hidden), approximate="none"))


class LanguageGraph(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Parameter(
            weights.matrix("language_model.model.embed_tokens", 131072, 5120), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [Block(weights, "language_model.model.layers." + str(i), True) for i in range(40)]
        )
        self.norm = RMSNorm(weights, "language_model.model.norm", 5120)
        self.head = Linear(weights, "language_model.lm_head", 5120, 131072)
        self.register_buffer("frequency", 1.0 / (1e9 ** (torch.arange(0, 128, 2).float() / 128)))

    def forward(self, input_ids, image_features, image_indices):
        hidden = F.embedding(input_ids.long(), self.embedding)
        replacements = image_features[:, image_indices[0].clamp_min(0).long(), :]
        hidden = torch.where((image_indices >= 0)[:, :, None], replacements, hidden)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).float()
        phase = positions[:, None] * self.frequency[None]
        phase = torch.cat((phase, phase), dim=1)
        cosine, sine = phase.cos()[None, None], phase.sin()[None, None]
        for block in self.blocks:
            hidden = block(hidden, cosine, sine)
        last = hidden[:, input_ids.shape[1] - 1, :]
        return self.head(self.norm(last)).float()


def export_plan(module, inputs, names, output, directory, language=False, verbose=False):
    import tensorrt as trt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cuda().eval(),
            tuple(value.cuda() for value in inputs),
            str(path),
            input_names=list(names),
            output_names=[output],
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
            dynamic_axes={"input_ids": {1: "sequence"}, "image_indices": {1: "sequence"}}
            if language
            else None,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "pixtral_mlx import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("pixtral_mlx graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if language:
        profile = builder.create_optimization_profile()
        for name in ("input_ids", "image_indices"):
            profile.set_shape(name, (1, 1059), (1, 1088), (1, 2048))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("pixtral_mlx TensorRT component build failed")
    return bytes(plan)
