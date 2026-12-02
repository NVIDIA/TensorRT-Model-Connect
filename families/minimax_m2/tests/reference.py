# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent streaming Torch evaluation of the published M2 equations.

Reference: MiniMaxAI/MiniMax-M2.5, revision
36f171c15db66576b4b40a4011eb77fe9ac770c2/modeling_minimax_m2.py.
Evaluates FP32 dequantized weights, not the checkpoint's dynamic FP8 GEMM path.
Only requested experts are read, avoiding a full expanded checkpoint in memory.
No builder, graph, runtime, or native result is imported by this oracle.
"""

import json
from pathlib import Path

from safetensors import safe_open
import torch
import torch.nn.functional as F


class Reference:
    def __init__(self, directory, device="cuda"):
        self.directory = Path(directory)
        self.index = json.loads((self.directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.config = json.loads((self.directory / "config.json").read_text())
        self.device = device

    def read(self, name):
        with safe_open(
            str(self.directory / self.index[name]), framework="pt", device="cpu"
        ) as reader:
            return reader.get_tensor(name)

    def weight(self, name):
        value = self.read(name)
        if value.dtype == torch.float8_e4m3fn:
            scales = self.read(name.removesuffix("weight") + "weight_scale_inv")
            rows, columns = value.shape
            expanded = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :columns]
            value = value.float() * expanded
        return value.to(device=self.device, dtype=torch.float32)

    def linear(self, x, prefix):
        return F.linear(x, self.weight(prefix + ".weight"))

    def norm(self, x, name):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config["rms_norm_eps"])
            * self.weight(name)
        )

    @torch.inference_mode()
    def logits(self, ids, captures=None):
        config = self.config
        heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
        width, rotary = config["head_dim"], config["rotary_dim"]
        sequence = len(ids)
        embedding = self.read("model.embed_tokens.weight")
        x = embedding[ids].float().to(self.device)
        del embedding
        frequency = 1.0 / (
            config["rope_theta"]
            ** (torch.arange(0, rotary, 2, device=self.device).float() / rotary)
        )
        angle = torch.arange(sequence, device=self.device).float()[:, None] * frequency[None, :]
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
        mask = torch.triu(
            torch.full((sequence, sequence), torch.finfo(torch.float32).min, device=self.device),
            diagonal=1,
        )

        def rotate(value):
            part, tail = value[..., :rotary], value[..., rotary:]
            first, second = part.chunk(2, dim=-1)
            shifted = torch.cat((-second, first), dim=-1)
            return torch.cat((part * cos + shifted * sin, tail), dim=-1)

        for layer in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normalized = self.norm(x, prefix + ".input_layernorm.weight")
            q = self.norm(
                self.linear(normalized, prefix + ".self_attn.q_proj"),
                prefix + ".self_attn.q_norm.weight",
            )
            k = self.norm(
                self.linear(normalized, prefix + ".self_attn.k_proj"),
                prefix + ".self_attn.k_norm.weight",
            )
            v = self.linear(normalized, prefix + ".self_attn.v_proj")
            q = rotate(q.view(sequence, heads, width)).transpose(0, 1)
            k = (
                rotate(k.view(sequence, kv_heads, width))
                .transpose(0, 1)
                .repeat_interleave(heads // kv_heads, dim=0)
            )
            v = (
                v.view(sequence, kv_heads, width)
                .transpose(0, 1)
                .repeat_interleave(heads // kv_heads, dim=0)
            )
            probabilities = torch.softmax(q @ k.transpose(-1, -2) * width**-0.5 + mask, dim=-1)
            context = (probabilities @ v).transpose(0, 1).contiguous().view(sequence, heads * width)
            x = x + self.linear(context, prefix + ".self_attn.o_proj")
            normalized = self.norm(x, prefix + ".post_attention_layernorm.weight")
            moe = prefix + ".block_sparse_moe"
            scores = torch.sigmoid(self.linear(normalized, moe + ".gate"))
            ids_for_experts = torch.topk(
                scores + self.weight(moe + ".e_score_correction_bias"),
                config["num_experts_per_tok"],
                dim=-1,
                sorted=False,
            ).indices
            weights = scores.gather(1, ids_for_experts)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            total = torch.zeros_like(normalized)
            for expert in ids_for_experts.unique(sorted=True).tolist():
                rows, slots = torch.where(ids_for_experts == expert)
                inputs = normalized[rows]
                owner = f"{moe}.experts.{expert}"
                gated = F.silu(self.linear(inputs, owner + ".w1")) * self.linear(
                    inputs, owner + ".w3"
                )
                values = self.linear(gated, owner + ".w2") * weights[rows, slots, None]
                total.index_add_(0, rows, values)
            x = x + total
            if captures is not None:
                destination = Path(captures)
                destination.mkdir(parents=True, exist_ok=True)
                x.cpu().numpy().tofile(destination / f"layer-{layer}.f32")
            print(f"reference layer {layer + 1}/{config['num_hidden_layers']}", flush=True)
        return self.linear(self.norm(x[-1:], "model.norm.weight"), "lm_head")[0].cpu().numpy()
