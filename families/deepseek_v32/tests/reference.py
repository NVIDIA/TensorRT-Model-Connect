# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer-streamed Transformers oracle for the full FP8 checkpoint."""

import json

import torch
from safetensors import safe_open
from transformers import DeepseekV32Config
from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
    DeepseekV32Attention,
    DeepseekV32MLP,
    DeepseekV32RMSNorm,
    DeepseekV32RotaryEmbedding,
    DeepseekV32TopkRouter,
)

from .components.indexer import read_weight


class Reference:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        self.config = DeepseekV32Config.from_pretrained(checkpoint, local_files_only=True)
        self.config._attn_implementation = "eager"
        self.block = self.config.quantization_config["weight_block_size"]

    def weight(self, name, *, round_dequant=True):
        with safe_open(self.checkpoint / self.index[name], framework="pt") as reader:
            value = reader.get_tensor(name)
        if value.dtype == torch.float8_e4m3fn:
            scale_name = name + "_scale_inv"
            if self.index[scale_name] == self.index[name]:
                with safe_open(self.checkpoint / self.index[name], framework="pt") as reader:
                    value = read_weight(reader, name, self.block)
            else:
                with safe_open(self.checkpoint / self.index[scale_name], framework="pt") as reader:
                    scale = reader.get_tensor(scale_name).float()
                rows, cols = self.block
                value = value.float() * scale.repeat_interleave(rows, 0).repeat_interleave(cols, 1)[
                    :value.shape[0], :value.shape[1]
                ]
            if round_dequant:
                value = value.to(torch.bfloat16)
        return value

    def module(self, type_, prefix, *args):
        with torch.device("meta"):
            module = type_(*args).eval()
        module.load_state_dict(
            {key: self.weight(prefix + key).float() for key in module.state_dict()},
            strict=True, assign=True,
        )
        return module

    @torch.inference_mode()
    def logits(self, ids):
        cfg = self.config
        with safe_open(self.checkpoint / self.index["model.embed_tokens.weight"], framework="pt") as reader:
            table = reader.get_slice("model.embed_tokens.weight")
            hidden = torch.stack([table[token:token + 1][0] for token in ids])[None]
        positions = torch.arange(len(ids))[None]
        position_embeddings = DeepseekV32RotaryEmbedding(cfg)(hidden.float(), positions)
        mask = torch.full((1, 1, len(ids), len(ids)), float("-inf")).triu(1)
        for i in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{i}."
            norm = self.module(DeepseekV32RMSNorm, prefix + "input_layernorm.", cfg.hidden_size, cfg.rms_norm_eps)
            attn = self.module(DeepseekV32Attention, prefix + "self_attn.", cfg, i)
            x = norm(hidden.float())
            hidden = hidden + attn(x, position_embeddings, mask, position_ids=positions)[0].to(hidden.dtype)
            del attn
            norm = self.module(
                DeepseekV32RMSNorm, prefix + "post_attention_layernorm.", cfg.hidden_size, cfg.rms_norm_eps
            )
            x = norm(hidden.float()).to(hidden.dtype)
            if i < cfg.first_k_dense_replace:
                dense = self.module(DeepseekV32MLP, prefix + "mlp.", cfg)
                hidden = hidden + dense(x.float()).to(hidden.dtype)
                continue
            router = self.module(DeepseekV32TopkRouter, prefix + "mlp.gate.", cfg)
            _, probabilities, indices = router(x)
            mix = torch.zeros_like(x[0])
            for expert in indices.unique(sorted=True).tolist():
                rows, ranks = torch.where(indices == expert)
                expert_mlp = self.module(
                    DeepseekV32MLP, prefix + f"mlp.experts.{expert}.", cfg, cfg.moe_intermediate_size
                )
                y = expert_mlp(x[0, rows].float()).to(hidden.dtype) * probabilities[rows, ranks, None]
                mix.index_add_(0, rows, y.to(hidden.dtype))
            shared = self.module(
                DeepseekV32MLP, prefix + "mlp.shared_experts.", cfg,
                cfg.n_shared_experts * cfg.moe_intermediate_size,
            )
            hidden = hidden + (mix[None] + shared(x.float()).to(hidden.dtype))
        norm = self.module(DeepseekV32RMSNorm, "model.norm.", cfg.hidden_size, cfg.rms_norm_eps)
        head = self.weight("lm_head.weight").float()
        return torch.nn.functional.linear(norm(hidden[:, -1].float()).to(hidden.dtype).float(), head)[0]

    def greedy(self, ids, limit):
        generated = []
        for _ in range(limit):
            token = int(self.logits(ids + generated).argmax())
            if token == self.config.eos_token_id:
                break
            generated.append(token)
        return generated
