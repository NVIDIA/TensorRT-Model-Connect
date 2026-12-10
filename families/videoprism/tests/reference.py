# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent eager PyTorch oracle for the converted VideoPrism LvT checkpoint.

The Transformers VideoPrism implementation postdates the project's pinned
Transformers version. This oracle uses the published VideoPrism operations and
raw checkpoint tensors, without importing the native builder or its constants.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F


class Reference:
    def __init__(self, checkpoint):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        self.weights = load_file(str(checkpoint / "model.safetensors"))
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")

    def linear(self, x, name):
        return F.linear(x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"])

    def norm(self, x, name):
        return F.layer_norm(
            x, (768,), 1 + self.weights[f"{name}.weight"], self.weights[f"{name}.bias"], 1e-6
        )

    def attend(self, queries, states, name, mask=None, pool=False):
        def split(tensor):
            return tensor.unflatten(-1, (12, -1)).transpose(1, 2)

        q = split(self.linear(queries, f"{name}.q_proj"))
        k = split(self.linear(states, f"{name}.k_proj"))
        v = split(self.linear(states, f"{name}.v_proj"))
        scale = 1 / math.sqrt(q.shape[-1])
        if pool:
            q = q * (scale * 1.442695041) * F.softplus(self.weights[f"{name}.per_dim_scale"])
        logits = q @ k.transpose(-1, -2)
        if not pool:
            logits = 50 * torch.tanh(logits * scale / 50)
        if mask is not None:
            logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
        blended = (logits.softmax(-1) @ v).transpose(1, 2).flatten(-2)
        return self.linear(blended, f"{name}.o_proj")

    def blocks(self, x, base, count, *, mask=None, text=False):
        for index in range(count):
            path = f"{base}.{index}"
            normalized = self.norm(x, f"{path}.layernorm_before")
            x = x + self.attend(normalized, normalized, f"{path}.attention", mask)
            normalized = self.norm(x, f"{path}.layernorm_after")
            projected = self.linear(normalized, f"{path}.mlp.fc1")
            activated = F.relu(projected) if text else F.gelu(projected, approximate="none")
            x = x + self.linear(activated, f"{path}.mlp.fc2")
        return x

    @staticmethod
    def unit(x):
        return x * torch.rsqrt(torch.sum(x.square(), dim=-1, keepdim=True) + 1e-6)

    def video(self, frames):
        weights = self.weights
        prefix = "video_model.vision_model."
        spatial = prefix + "spatial_embeddings."
        projection = spatial + "patch_embeddings.projection."
        pixels = torch.as_tensor(np.array(frames)).float().permute(3, 0, 1, 2)[None] / 255
        patches = F.conv3d(
            pixels, weights[projection + "weight"], weights[projection + "bias"], (1, 18, 18)
        )
        rows = patches[0].permute(1, 2, 3, 0).reshape(16, 256, 768)
        rows = self.blocks(
            rows + weights[spatial + "position_embeddings"], prefix + "spatial_layers", 12
        )
        rows = self.norm(rows, prefix + "layernorm1").transpose(0, 1)
        rows = self.blocks(
            rows + weights[prefix + "temporal_embeddings.position_embeddings"],
            prefix + "temporal_layers",
            4,
        )
        rows = self.norm(rows, prefix + "layernorm2").transpose(0, 1).reshape(1, 4096, 768)
        rows = self.blocks(rows, "video_model.auxiliary_layers", 2)
        pooled = self.attend(
            weights["video_model.head.pooling_attention_query"], rows, "video_model.head", pool=True
        )
        return self.unit(self.norm(pooled, "video_model.head_layernorm"))[0, 0]

    def text(self, queries):
        weights = self.weights
        prefix = "text_model.embeddings."
        encoded = self.tokenizer.encode_batch(queries)
        ids = torch.tensor([item.ids for item in encoded])
        positions = weights[prefix + "position_ids"][0]
        text = F.embedding(ids, weights[prefix + "token_embedding.weight"]) * math.sqrt(768)
        text = text + weights[prefix + "position_embedding"][positions]
        cls = weights[prefix + "cls_emb"].expand(len(queries), -1, -1) * math.sqrt(768)
        states = torch.cat((text, cls), dim=1)
        invalid = torch.tensor(
            [[flag == 0 for flag in item.attention_mask] + [False] for item in encoded]
        )
        future = torch.ones((65, 65), dtype=torch.bool).triu(1)
        mask = invalid[:, None, None] | future
        states = self.blocks(states, "text_model.layers", 12, mask=mask, text=True)
        return self.unit(self.norm(states, "text_model.layernorm")[:, -1])

    @torch.inference_mode()
    def scores(self, frames, candidates, *, probabilities):
        scores = self.text(candidates) @ self.video(frames)
        return (scores.softmax(0) if probabilities else scores).numpy()
