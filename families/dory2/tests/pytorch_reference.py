# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch BF16 reference implementation of Dory2ForCausalLM.

Implements the exact NeMo Automodel Dory2.0 mathematical specification (NoPE GQA,
Gated DeltaProduct with m Householder steps, squared-ReLU MLP, sinusoidal loop
conditioning with LoRA adapters, loop seam entry/exit with input mixing, and
gated state update) with zero dependency on TensorRT or family builder code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer as HfTokenizer
import torch
import torch.nn.functional as F


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


def _sinusoidal(value: float, dim: int, device: torch.device) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
    args = torch.tensor(value, device=device, dtype=torch.float32) * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return F.linear(x, w, b)


def _load_safetensors(model_dir: Path, device: torch.device) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]
    tensors: dict[str, torch.Tensor] = {}
    for name in shard_names:
        shard = load_file(str(model_dir / name), device=str(device))
        tensors.update(shard)
    return tensors


class Dory2PyTorchReference:
    """Standalone PyTorch BF16 oracle for Dory2ForCausalLM."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.weights = _load_safetensors(self.model_dir, self.device)
        self.tokenizer = HfTokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.eps = float(self.cfg["rms_norm_eps"])
        self.n_input = int(self.cfg["n_input_layers"])
        self.n_rec = int(self.cfg["n_recurrent_layers"])
        self.n_out = int(self.cfg["n_output_layers"])
        self.max_loops = int(self.cfg["n_recurrent_loops"])
        self.cond_dim = int(self.cfg["loop_conditioning_hidden_size"])
        self.cond_max = int(self.cfg["loop_conditioning_max_loops"])
        self.adapter_rank = int(self.cfg["loop_adapter_rank"])
        self.input_mixing = bool(self.cfg["loop_input_mixing"])
        self.layer_types = list(self.cfg["layer_types"])

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name]

    def _loop_conditioner(self, progress: float, budget: float) -> torch.Tensor:
        emb = torch.cat(
            [
                _sinusoidal(progress, self.cond_dim, self.device),
                _sinusoidal(budget, self.cond_dim, self.device),
            ],
            dim=-1,
        ).to(torch.bfloat16)
        h = _linear(
            emb,
            self._w("model.loop_conditioner.mlp.0.weight"),
            self._w("model.loop_conditioner.mlp.0.bias"),
        )
        h = F.silu(h)
        return _linear(
            h,
            self._w("model.loop_conditioner.mlp.2.weight"),
            self._w("model.loop_conditioner.mlp.2.bias"),
        )

    def _full_attention(
        self,
        prefix: str,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        t = x.shape[0]
        hq = int(self.cfg["num_attention_heads"])
        hk = int(self.cfg["num_key_value_heads"])
        hd = int(self.cfg["head_dim"])
        q = _linear(x, self._w(f"{prefix}.q_proj.weight")).view(t, hq, hd).transpose(0, 1).unsqueeze(0)
        k = _linear(x, self._w(f"{prefix}.k_proj.weight")).view(t, hk, hd).transpose(0, 1).unsqueeze(0)
        v = _linear(x, self._w(f"{prefix}.v_proj.weight")).view(t, hk, hd).transpose(0, 1).unsqueeze(0)
        if cache["k"] is not None:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"] = k
        cache["v"] = v
        k_len = k.shape[2]
        past = k_len - t
        q_pos = torch.arange(past, k_len, device=self.device).unsqueeze(1)
        k_pos = torch.arange(k_len, device=self.device).unsqueeze(0)
        mask = k_pos <= q_pos
        k_rep = k.repeat_interleave(hq // hk, dim=1)
        v_rep = v.repeat_interleave(hq // hk, dim=1)
        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        out = out.squeeze(0).transpose(0, 1).reshape(t, hq * hd)
        return _linear(out, self._w(f"{prefix}.o_proj.weight"))

    def _linear_attention(
        self,
        prefix: str,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        t = x.shape[0]
        hk = int(self.cfg["linear_num_key_heads"])
        hv = int(self.cfg["linear_num_value_heads"])
        dk = int(self.cfg["linear_key_head_dim"])
        dv = int(self.cfg["linear_value_head_dim"])
        w = int(self.cfg["linear_conv_kernel_dim"])
        m = int(self.cfg["linear_num_householder"])

        z = _linear(x, self._w(f"{prefix}.z_proj.weight"))
        v_raw = _linear(x, self._w(f"{prefix}.v_proj.weight"))
        k_raw = _linear(x, self._w(f"{prefix}.k_proj.weight"))
        q_raw = _linear(x, self._w(f"{prefix}.q_proj.weight"))
        mixed = torch.cat([v_raw, k_raw, q_raw], dim=-1)  # [T, conv_width]
        b_raw = _linear(x, self._w(f"{prefix}.b_proj.weight"))  # [T, m * hv]
        a_raw = _linear(x, self._w(f"{prefix}.a_proj.weight"))  # [T, hv]

        conv_w = self._w(f"{prefix}.conv1d.weight")[:, 0, :].T  # [W, conv_width]
        conv_hist = cache["conv"]
        if conv_hist is None:
            conv_hist = torch.zeros((w - 1, mixed.shape[-1]), dtype=x.dtype, device=self.device)
        padded = torch.cat([conv_hist, mixed], dim=0)
        cache["conv"] = padded[-(w - 1) :].clone()

        conv_acc = torch.zeros((t, mixed.shape[-1]), dtype=torch.float32, device=self.device)
        for j in range(w):
            conv_acc = conv_acc + padded[j : j + t].float() * conv_w[j].float()
        mixed_act = F.silu(conv_acc).to(x.dtype)

        v_width = hv * dv
        k_width = hk * dk
        v_all = mixed_act[:, : m * v_width].view(t, m, hv, dv)
        k_all = mixed_act[:, m * v_width : m * v_width + m * k_width].view(t, m, hk, dk)
        q_all = mixed_act[:, m * v_width + m * k_width :].view(t, hk, dk)

        q_norm = _l2_normalize(q_all.float()) * (dk**-0.5)  # [T, hk, dk]
        k_norm = _l2_normalize(k_all.float())  # [T, m, hk, dk]
        groups = hv // hk
        q_exp = q_norm.repeat_interleave(groups, dim=1)  # [T, hv, dk]
        k_exp = k_norm.repeat_interleave(groups, dim=2)  # [T, m, hv, dk]

        a_log = self._w(f"{prefix}.A_log").float()
        dt_bias = self._w(f"{prefix}.dt_bias").float()
        g = -torch.exp(a_log) * F.softplus(a_raw.float() + dt_bias)  # [T, hv]
        beta = torch.sigmoid(b_raw).view(t, m, hv).float()  # [T, m, hv]

        state = cache["state"]
        if state is None:
            state = torch.zeros((hv, dk, dv), dtype=torch.float32, device=self.device)
        else:
            state = state.clone()

        outputs = []
        for ti in range(t):
            decay = torch.exp(g[ti]).view(hv, 1, 1)
            state = state * decay
            for s in range(m):
                kt = k_exp[ti, s]  # [hv, dk]
                vt = v_all[ti, s].float()  # [hv, dv]
                bt = beta[ti, s].view(hv, 1)  # [hv, 1]
                ks = torch.einsum("hk,hkv->hv", kt, state)
                delta = bt * (vt - ks)
                state = state + torch.einsum("hk,hv->hkv", kt, delta)
            ot = torch.einsum("hk,hkv->hv", q_exp[ti], state)
            outputs.append(ot.to(x.dtype))
        cache["state"] = state

        out = torch.stack(outputs, dim=0).reshape(t, v_width)  # [T, v_width]
        # Gated group RMSNorm: rms_norm(out * silu(z)) * norm.weight over hk groups.
        norm_w = self._w(f"{prefix}.norm.weight").float()
        gated = out.float() * F.silu(z.float())
        group_size = v_width // hk
        gated_g = gated.view(t, hk, group_size)
        normed_g = gated_g * torch.rsqrt(gated_g.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (normed_g.reshape(t, v_width) * norm_w).to(x.dtype)
        return _linear(normed, self._w(f"{prefix}.out_proj.weight"))

    def _mlp(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        up = _linear(x, self._w(f"{prefix}.up_proj.weight"))
        act = F.relu(up)
        return _linear(act * act, self._w(f"{prefix}.down_proj.weight"))

    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        cond: torch.Tensor | None,
        cache: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        p = f"model.layers.{layer_idx}"
        h = _rms_norm(x, self._w(f"{p}.norm.weight"), self.eps)
        gate = None
        if cond is not None:
            cp = f"{p}.loop_conditioning"
            gamma = _linear(cond, self._w(f"{cp}.gamma_head.weight"), self._w(f"{cp}.gamma_head.bias"))
            beta = _linear(cond, self._w(f"{cp}.beta_head.weight"), self._w(f"{cp}.beta_head.bias"))
            scale = (1.0 + gamma.float()).to(x.dtype)
            h = scale * h + beta
            if self.adapter_rank > 0:
                ag = _linear(cond, self._w(f"{cp}.adapter_gate.weight"), self._w(f"{cp}.adapter_gate.bias"))
                down = _linear(h, self._w(f"{cp}.down_proj.weight"))
                h = h + _linear(ag * down, self._w(f"{cp}.up_proj.weight"))
            gate_raw = _linear(cond, self._w(f"{cp}.gate_head.weight"), self._w(f"{cp}.gate_head.bias"))
            gate = (1.0 + gate_raw.float()).to(x.dtype)

        kind = self.layer_types[layer_idx]
        if kind == "full_attention":
            mixed = self._full_attention(f"{p}.mixer", h, cache)
        elif kind == "linear_attention":
            mixed = self._linear_attention(f"{p}.mixer", h, cache)
        else:
            mixed = self._mlp(f"{p}.mixer", h)

        if gate is not None:
            mixed = mixed * gate
        return x + mixed

    def init_caches(self, num_loops: int) -> dict:
        def make_layer_caches(layer_range: range) -> dict[int, dict[str, torch.Tensor | None]]:
            return {i: {"k": None, "v": None, "conv": None, "state": None} for i in layer_range}

        rec_begin = self.n_input
        rec_end = rec_begin + self.n_rec
        total = len(self.layer_types)
        return {
            "input": make_layer_caches(range(0, rec_begin)),
            "recurrent": [make_layer_caches(range(rec_begin, rec_end)) for _ in range(num_loops)],
            "output": make_layer_caches(range(rec_end, total)),
        }

    @torch.inference_mode()
    def forward_logits(
        self,
        token_ids: list[int],
        caches: dict,
        num_loops: int,
    ) -> torch.Tensor:
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        x = F.embedding(ids, self._w("model.embed_tokens.weight"))

        for layer in range(0, self.n_input):
            x = self._run_layer(layer, x, None, caches["input"][layer])

        input_h = x
        state = input_h
        budget = min(num_loops, self.cond_max) / float(self.cond_max)
        base_alpha = F.softplus(self._w("model.state_update.base_alpha_raw").float()).to(x.dtype)

        rec_begin = self.n_input
        rec_end = rec_begin + self.n_rec
        for loop in range(num_loops):
            progress = (loop + 1) / float(num_loops)
            cond = self._loop_conditioner(progress, budget)
            loop_input = state + input_h
            if loop > 0:
                normed = _rms_norm(loop_input, self._w("model.loop_seam.entry_norm.weight"), self.eps)
                eg = _linear(
                    cond,
                    self._w("model.loop_seam.entry_gamma.weight"),
                    self._w("model.loop_seam.entry_gamma.bias"),
                )
                eb = _linear(
                    cond,
                    self._w("model.loop_seam.entry_beta.weight"),
                    self._w("model.loop_seam.entry_beta.bias"),
                )
                lx = (1.0 + eg.float()).to(x.dtype) * normed + eb
                if self.input_mixing:
                    im = _linear(
                        cond,
                        self._w("model.loop_seam.input_mix.weight"),
                        self._w("model.loop_seam.input_mix.bias"),
                    )
                    lx = lx + im * input_h
            else:
                lx = loop_input

            for layer in range(rec_begin, rec_end):
                lx = self._run_layer(layer, lx, cond, caches["recurrent"][loop][layer])

            proj = _linear(
                loop_input,
                self._w("model.state_update.proj.weight"),
                self._w("model.state_update.proj.bias"),
            )
            step = torch.sigmoid(proj.float()).to(x.dtype) * base_alpha
            updated = state + step * (lx - state)

            ex = _linear(
                cond,
                self._w("model.loop_seam.exit_gate.weight"),
                self._w("model.loop_seam.exit_gate.bias"),
            )
            exit_gate = ((1.0 if loop == 0 else 0.0) + ex.float()).to(x.dtype)
            state = state + exit_gate * (updated - state)

        out_cond = self._loop_conditioner(1.0, budget)
        h = state
        for layer in range(rec_end, len(self.layer_types)):
            h = self._run_layer(layer, h, out_cond, caches["output"][layer])

        last = _rms_norm(h[-1:], self._w("model.norm_f.weight"), self.eps)
        return _linear(last, self._w("lm_head.weight")).float()

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt: str | list[int],
        max_new_tokens: int,
        num_loops: int | None = None,
        eos_token_ids: tuple[int, ...] | None = None,
    ) -> dict:
        loops = self.max_loops if num_loops is None else num_loops
        if eos_token_ids is None:
            raw_eos = None
            gen_path = self.model_dir / "generation_config.json"
            if gen_path.is_file():
                raw_eos = json.loads(gen_path.read_text(encoding="utf-8")).get("eos_token_id")
            if raw_eos is None:
                raw_eos = self.cfg.get("eos_token_id", 2)
            ids = raw_eos if isinstance(raw_eos, list) else [int(raw_eos)]
            eos_token_ids = tuple(dict.fromkeys(int(x) for x in ids))
        prompt_ids = (
            self.tokenizer.encode(prompt, add_special_tokens=False).ids
            if isinstance(prompt, str)
            else list(prompt)
        )
        caches = self.init_caches(loops)
        vocab_limit = self.tokenizer.get_vocab_size()
        logits = self.forward_logits(prompt_ids, caches, loops)[:, :vocab_limit]
        generated: list[int] = []
        step_logits: list[torch.Tensor] = [logits.squeeze(0).cpu()]
        for i in range(max_new_tokens):
            tok = int(logits.argmax(dim=-1).item())
            generated.append(tok)
            if tok in eos_token_ids or i + 1 == max_new_tokens:
                break
            logits = self.forward_logits([tok], caches, loops)[:, :vocab_limit]
            step_logits.append(logits.squeeze(0).cpu())
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return {"text": text, "token_ids": generated, "logits": step_logits}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("max_new_tokens", type=int)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    ref = Dory2PyTorchReference(args.model_dir, device=args.device)
    prompt = args.prompt_file.read_bytes().decode("utf-8")
    out = ref.generate_greedy(prompt, args.max_new_tokens, num_loops=args.num_loops)
    print(json.dumps({"text": out["text"], "token_ids": out["token_ids"]}))


if __name__ == "__main__":
    main()
