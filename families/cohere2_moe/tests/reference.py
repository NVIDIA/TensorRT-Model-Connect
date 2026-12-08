# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch full-prefix reference for the published North Mini Code weights."""

import json

import torch
from safetensors import safe_open
from torch.nn import functional as F


class NorthReference:
    def __init__(self, directory, device):
        self.cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.device = device
        index = directory / "model.safetensors.index.json"
        if index.exists():
            index = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            readers = {
                name: safe_open(directory / name, framework="pt") for name in set(index.values())
            }
            self.weights = {tensor: readers[shard] for tensor, shard in index.items()}
        else:
            reader = safe_open(directory / "model.safetensors", framework="pt")
            self.weights = dict.fromkeys(reader.keys(), reader)
        self.embedding = self.weight("model.embed_tokens.weight")

    def weight(self, name):
        return self.weights[name].get_tensor(name).to(device=self.device, dtype=torch.float32)

    def linear(self, x, name):
        return F.linear(x, self.weight(name + ".weight"))

    def norm(self, x, name):
        return F.rms_norm(
            x, (x.shape[-1],), self.weight(name + ".weight"), self.cfg["rms_norm_eps"]
        )

    def rope(self, x):
        depth = self.cfg["head_dim"]
        pairs = x.reshape(*x.shape[:-1], depth // 2, 2).contiguous()
        frequency = self.cfg["rope_theta"] ** (
            -torch.arange(0, depth, 2, dtype=torch.float32, device=x.device) / depth
        )
        phase = torch.arange(x.shape[-2], device=x.device)[:, None] * frequency[None, :]
        return torch.view_as_real(
            torch.view_as_complex(pairs) * torch.polar(torch.ones_like(phase), phase)
        ).flatten(-2)

    def attention(self, x, prefix, layer):
        depth = self.cfg["head_dim"]
        q, k, v = [
            self.linear(x, f"{prefix}.{kind}_proj").unflatten(-1, (-1, depth)).transpose(0, 1)
            for kind in "qkv"
        ]
        sliding = self.cfg["layer_types"][layer] == "sliding_attention"
        dense = layer < self.cfg["first_k_dense_replace"]
        if sliding or dense:
            q, k = self.rope(q), self.rope(k)
        positions = torch.arange(x.size(0), device=x.device)
        distance = positions[:, None] - positions
        allowed = distance >= 0
        if sliding:
            allowed = allowed & (distance < self.cfg["sliding_window"])
        repeat = q.shape[0] // k.shape[0]
        out = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, dim=0),
            v.repeat_interleave(repeat, dim=0),
            attn_mask=allowed,
        )
        return self.linear(out.transpose(0, 1).flatten(1), f"{prefix}.o_proj")

    def feed_forward(self, x, prefix):
        return self.linear(
            F.silu(self.linear(x, f"{prefix}.gate_proj")) * self.linear(x, f"{prefix}.up_proj"),
            f"{prefix}.down_proj",
        )

    def moe(self, x, prefix):
        scores, experts = torch.topk(
            self.linear(x, f"{prefix}.gate"), self.cfg["num_experts_per_tok"]
        )
        result = torch.zeros_like(x)
        for expert in experts.unique(sorted=True).tolist():
            rows, slots = torch.where(experts == expert)
            out = self.feed_forward(x[rows], f"{prefix}.experts.{expert}")
            result.index_add_(0, rows, scores[rows, slots].sigmoid().unsqueeze(-1) * out)
        return result

    @torch.inference_mode()
    def logits(self, ids):
        hidden = self.embedding[torch.tensor(ids, dtype=torch.int64, device=self.device)]
        for index in range(self.cfg["num_hidden_layers"]):
            layer = f"model.layers.{index}"
            normalized = self.norm(hidden, f"{layer}.input_layernorm")
            attn = self.attention(normalized, f"{layer}.self_attn", index)
            if index < self.cfg["first_k_dense_replace"]:
                mlp = self.feed_forward(normalized, f"{layer}.mlp")
            else:
                mlp = self.moe(normalized, f"{layer}.mlp")
            hidden = hidden + attn + mlp
        return F.linear(self.norm(hidden, "model.norm"), self.embedding) * self.cfg["logit_scale"]

    def generate(self, ids, new_tokens, vocabulary_size):
        tokens = list(ids)
        for _ in range(new_tokens):
            scores = self.logits(tokens)[-1]
            if not scores.isfinite().all():
                raise RuntimeError("nonfinite North Mini Code reference logits")
            tokens.append(int(scores[:vocabulary_size].argmax().item()))
            if tokens[-1] == self.cfg["eos_token_id"]:
                break
        return tokens[len(ids) :]
