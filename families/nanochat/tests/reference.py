# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch reference for the published NanoChat causal decoder equations."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def next_logits(ids, weights, config):
    def rms(x):
        return F.rms_norm(x, (x.shape[-1],))

    def project(x, name):
        return F.linear(x, weights[name].to(x.dtype))

    def rotate(x):
        x = x.reshape(-1, config.heads, config.head_dim)
        low, high = x.chunk(2, dim=-1)
        return torch.cat((low * cos + high * sin, high * cos - low * sin), dim=-1)

    single = ids.numel() == 1
    if single:
        ids = torch.cat((ids, ids.new_tensor([config.bos])))
    length = ids.numel()
    cos = weights["cos"][0, :length]
    sin = weights["sin"][0, :length]
    x = rms(F.embedding(ids, weights["transformer.wte.weight"].bfloat16()))
    gate = weights["smear_lambda"].to(x.dtype) * project(x[1:, :24], "smear_gate.weight").sigmoid()
    initial = torch.cat((x[:1], x[1:] + gate * x[:-1]))
    x = initial
    saved = None
    for layer in range(config.layers):
        path = f"transformer.h.{layer}"
        x = weights["resid_lambdas"][layer].to(x.dtype) * x + (
            weights["x0_lambdas"][layer].to(x.dtype) * initial
        )
        n = rms(x)
        q, k = (
            (rms(rotate(project(n, f"{path}.attn.c_{suffix}.weight"))).to(x.dtype) * 1.2).transpose(
                0, 1
            )
            for suffix in ("q", "k")
        )
        v = project(n, f"{path}.attn.c_v.weight").reshape(-1, config.heads, config.head_dim)
        value_key = f"value_embeds.{layer}.weight"
        if value_key in weights:
            mixing = 3 * project(n[:, :12], f"{path}.attn.ve_gate.weight").sigmoid()
            value = F.embedding(ids, weights[value_key].to(x.dtype)).reshape_as(v)
            v = v + mixing.unsqueeze(-1) * value
        # Specify FP32 attention arithmetic before rounding the context back
        # to BF16. Fused SDPA backends can narrow the probabilities.
        with sdpa_kernel(SDPBackend.MATH):
            context = (
                F.scaled_dot_product_attention(
                    q.float().unsqueeze(0),
                    k.float().unsqueeze(0),
                    v.transpose(0, 1).float().unsqueeze(0),
                    is_causal=True,
                )[0]
                .transpose(0, 1)
                .to(v.dtype)
            )
        x = x + project(context.reshape(-1, config.width), f"{path}.attn.c_proj.weight")
        feed_forward = project(rms(x), f"{path}.mlp.c_fc.weight").relu().square()
        x = x + project(feed_forward, f"{path}.mlp.c_proj.weight")
        if layer == config.layers // 2:
            saved = x
    hidden = rms(x - saved * weights["backout_lambda"].to(x.dtype))
    logits = project(hidden[0 if single else -1], "lm_head.weight").float()
    return 15 * (logits / 15).tanh()


@torch.inference_mode()
def generate(prefix_ids, weights, config, count):
    device = weights["transformer.wte.weight"].device
    tokens = list(prefix_ids)
    for _ in range(count):
        logits = next_logits(torch.tensor(tokens, dtype=torch.long, device=device), weights, config)
        if logits.shape != (config.vocab,) or not torch.isfinite(logits).all().item():
            raise ValueError("NanoChat reference produced invalid logits")
        tokens.append(int(logits.argmax().item()))
        if tokens[-1] == config.bos:
            break
    return tokens[len(prefix_ids) :]
