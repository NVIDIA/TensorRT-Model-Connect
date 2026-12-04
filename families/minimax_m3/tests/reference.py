# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent precision-aware PyTorch equations from the pinned SGLang MiniMax M3 implementation.

Upstream: sgl-project/sglang b2568f706b5caa2daf800355b015b042d8dbb535,
python/sglang/srt/models/minimax_m3.py and layers/quantization/minimax_m3_nvfp4.py.
The <=128-token case is entirely covered by the mandatory local sparse block;
the index value path is disabled in all 60 checkpoint layers.
"""

import json
from pathlib import Path
import torch
from safetensors import safe_open


def quantize(x, mode):
    block = 32 if mode == "mx" else 16
    grouped = x.reshape(*x.shape[:-1], -1, block)
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    if mode == "mx":
        scale = torch.pow(2.0, torch.ceil(torch.log2(torch.clamp(maximum / 448, min=2.0**-126))))
        return ((grouped / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)
    scale = (maximum / 6).to(torch.float8_e4m3fn).float()
    normalized = torch.where(scale > 0, grouped / scale, 0)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=torch.float32)
    codes = torch.bucketize(normalized.abs().contiguous(), boundaries, right=False)
    for i in [1, 3, 5]:
        codes += (normalized.abs() == boundaries[i]).to(torch.int64)
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    return (table[codes] * normalized.sign() * scale).reshape_as(x)


def nv_input_quantize(x):
    grouped = x.reshape(x.shape[0], -1, 16)
    row_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    outer = row_max / 2688
    group_max = grouped.abs().amax(dim=-1, keepdim=True)
    scale = (group_max / (6 * outer[..., None])).to(torch.float8_e4m3fn).float()
    quantum = scale.double() * outer.double()[..., None]
    absolute = grouped.double().abs()
    codes = torch.zeros_like(grouped, dtype=torch.int64)
    for index, midpoint in enumerate([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]):
        boundary = quantum * midpoint
        codes += (absolute > boundary).long()
        if index % 2:
            codes += (absolute == boundary).long()
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    encoded = table[codes] * grouped.sign() * scale
    return encoded.reshape_as(x), outer


def norm(x, weight):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * (1 + weight)


def swiglu(gate, up):
    gate = gate.clamp(max=7)
    return gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)


def routing_scores(logits):
    return torch.sigmoid(logits.double()).float()


def routing_weights(selected):
    values = selected.double()
    return (2 * values / values.sum(dim=-1, keepdim=True)).float()


def weighted_expert_sum(values, weights):
    return (values.double() * weights.double()[..., None]).sum(dim=1).float()


class Reference:
    def __init__(self, directory, precision="bf16"):
        if precision not in {"bf16", "fp32"}:
            raise ValueError("Unsupported reference precision")
        self.precision = precision
        self.root = Path(directory)
        self.mapping = json.loads((self.root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.readers = {}

    def round(self, x):
        return x.to(torch.bfloat16).float() if self.precision == "bf16" else x

    def normalize(self, x, weight):
        if self.precision == "bf16":
            return self.round(norm(x.double(), weight.double()).float())
        return self.round(norm(x, weight))

    def tensor(self, name):
        shard = self.mapping[name]
        if shard not in self.readers:
            self.readers[shard] = safe_open(str(self.root / shard), framework="pt", device="cpu")
        return self.readers[shard].get_tensor(name)

    def weight(self, prefix):
        if prefix + ".weight_packed" in self.mapping:
            packed = self.tensor(prefix + ".weight_packed")
            codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
            table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
            scale = self.tensor(prefix + ".weight_scale").float()
            scale = scale / self.tensor(prefix + ".weight_global_scale").float()
            values = table[codes].reshape(packed.shape[0], -1, 16) * scale[..., None]
            return values.reshape(packed.shape[0], -1)
        values = self.tensor(prefix + ".weight").float()
        if prefix + ".weight_scale_inv" in self.mapping:
            scale = torch.pow(2.0, self.tensor(prefix + ".weight_scale_inv").float() - 127)
            return (values.reshape(values.shape[0], -1, 32) * scale[..., None]).reshape_as(values)
        return values

    def linear(self, x, prefix, output_scale=None):
        weight = self.weight(prefix)
        if prefix == "language_model.lm_head":
            return torch.nn.functional.linear(x, weight)
        if prefix.endswith(".block_sparse_moe.gate"):
            return torch.nn.functional.linear(x.double(), weight.double()).float()
        if self.precision == "bf16":
            # Establish the FP32 result before its BF16 boundary using a wider
            # independent reduction. FP32 accumulation noise can cross an exact
            # BF16 midpoint, even for the original dyadic MXFP8 projections.
            output = torch.nn.functional.linear(x.double(), weight.double()).float()
        else:
            output = torch.nn.functional.linear(x, weight)
        if output_scale is not None:
            output = output * output_scale
        return self.round(output)

    def ffn(self, x, prefix, mode):
        q, outer = nv_input_quantize(x) if mode == "nv" else (quantize(x, mode), None)
        gate_name, up_name, down_name = (
            ("w1", "w3", "w2") if mode == "nv" else ("gate_proj", "up_proj", "down_proj")
        )
        gate = self.linear(q, prefix + "." + gate_name, outer)
        up = self.linear(q, prefix + "." + up_name, outer)
        return self.linear(quantize(self.round(swiglu(gate, up)), mode), prefix + "." + down_name)

    @staticmethod
    def rope(x):
        sequence = x.shape[0]
        inverse = 1 / torch.pow(1e7, torch.arange(0, 64, 2, dtype=torch.float64) / 64)
        angles = torch.arange(sequence, dtype=torch.float64)[:, None] * inverse
        cosine, sine = (
            angles.cos().float().double()[:, None, :],
            angles.sin().float().double()[:, None, :],
        )
        x = x.double()
        left, right = x[..., :32], x[..., 32:64]
        return torch.cat(
            (left * cosine - right * sine, right * cosine + left * sine, x[..., 64:]), dim=-1
        ).float()

    def attention(self, x, prefix):
        qinput = quantize(
            self.normalize(x, self.tensor(prefix + ".input_layernorm.weight").float()), "mx"
        )
        key = prefix + ".self_attn"
        query = self.linear(qinput, key + ".q_proj").reshape(-1, 64, 128)
        keys = self.linear(qinput, key + ".k_proj").reshape(-1, 4, 128)
        values = self.linear(qinput, key + ".v_proj").reshape(-1, 4, 128)
        query = self.round(
            self.rope(self.normalize(query, self.tensor(key + ".q_norm.weight").float()))
        ).transpose(0, 1)
        keys = (
            self.round(self.rope(self.normalize(keys, self.tensor(key + ".k_norm.weight").float())))
            .transpose(0, 1)
            .repeat_interleave(16, dim=0)
        )
        values = values.transpose(0, 1).repeat_interleave(16, dim=0)
        scores = (query.double() @ keys.double().transpose(-2, -1)).float() * (128**-0.5)
        mask = torch.ones((x.shape[0], x.shape[0]), dtype=torch.bool).triu(1)
        scores.masked_fill_(mask, -1e9)
        probabilities = torch.softmax(scores.double(), dim=-1).float()
        attended = (probabilities.double() @ values.double()).float()
        attended = attended.transpose(0, 1).reshape(-1, 8192)
        return self.round(x + self.linear(quantize(self.round(attended), "mx"), key + ".o_proj"))

    @torch.no_grad()
    def logits(self, ids, progress=None):
        x = self.tensor("language_model.model.embed_tokens.weight")[torch.tensor(ids)].float()
        snapshots = {}
        for layer in range(60):
            prefix = f"language_model.model.layers.{layer}"
            x = self.attention(x, prefix)
            normalized = self.normalize(
                x, self.tensor(prefix + ".post_attention_layernorm.weight").float()
            )
            if layer < 3:
                x = self.round(x + self.ffn(normalized, prefix + ".mlp", "mx"))
            else:
                moe = prefix + ".block_sparse_moe"
                scores = routing_scores(self.linear(normalized, moe + ".gate"))
                bias = self.tensor(moe + ".e_score_correction_bias").float()
                selected = torch.topk(scores + bias, 4, dim=-1).indices
                weights = scores.gather(1, selected)
                weights = routing_weights(weights)
                expert_values = torch.empty((x.shape[0], 4, x.shape[1]), dtype=torch.float32)
                for expert in selected.unique().tolist():
                    positions = torch.nonzero(selected == expert, as_tuple=False)
                    rows, slots = positions[:, 0], positions[:, 1]
                    output = self.ffn(normalized[rows], moe + f".experts.{expert}", "nv")
                    expert_values[rows, slots] = output
                contribution = weighted_expert_sum(expert_values, weights)
                mixture = self.round(
                    self.ffn(normalized, moe + ".shared_experts", "mx") + self.round(contribution)
                )
                x = self.round(x + mixture)
            if progress:
                progress(layer, x)
            if layer in [0, 2, 3, 15, 31, 59]:
                snapshots[str(layer)] = x.numpy().copy()
        hidden = self.normalize(x[-1:], self.tensor("language_model.model.norm.weight").float())
        return self.linear(hidden, "language_model.lm_head")[0].numpy(), snapshots
