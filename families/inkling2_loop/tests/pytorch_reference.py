# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch reference implementation for Inkling2-Loop (thinkingmachines/Inkling-2-Mini)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from families.inkling2_loop.checkpoint import SafetensorsCheckpoint
from families.inkling2_loop.config import Inkling2LoopConfig


def _oracle_decode_fp4_nibble(nibble: int) -> float:
    """Decode one OCP FP4 E2M1 nibble from sign, 2-bit exponent (bias 1), and 1-bit mantissa."""
    sign = -1.0 if (nibble & 0x8) else 1.0
    exp = (nibble >> 1) & 0x3
    mant = nibble & 0x1
    mag = (0.5 * mant) if exp == 0 else (1.0 + 0.5 * mant) * (2.0 ** (exp - 1))
    return sign * mag


def _oracle_fp4_byte_lut() -> np.ndarray:
    """Independent lookup table mapping signed int8 (+128 offset) -> (low_nibble, high_nibble)."""
    lut = np.empty((256, 2), dtype=np.float32)
    for signed in range(-128, 128):
        u8 = signed & 0xFF
        lut[signed + 128, 0] = _oracle_decode_fp4_nibble(u8 & 0x0F)
        lut[signed + 128, 1] = _oracle_decode_fp4_nibble((u8 >> 4) & 0x0F)
    return lut


def _oracle_e8m0_lut() -> np.ndarray:
    """Independent lookup table mapping signed int8 (+128 offset) -> OCP E8M0 scale."""
    lut = np.empty((256,), dtype=np.float32)
    for signed in range(-128, 128):
        u8 = signed & 0xFF
        lut[signed + 128] = 0.0 if u8 == 255 else float(2.0 ** (u8 - 127))
    return lut


def _oracle_detect_expert_format(ckpt: SafetensorsCheckpoint, layer_idx: int) -> str:
    """Detect NVFP4 vs MXFP8 directly from checkpoint tensor metadata without production helpers."""
    prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
    w13_key = f"{prefix}.w13_weight"
    if not ckpt.has(w13_key):
        raise ValueError(f"Missing expert tensor {w13_key!r} in checkpoint")
    dtype_tag = ckpt.dtype_of(w13_key)
    if dtype_tag == "U8" and ckpt.has(f"{prefix}.w13_weight_amax"):
        return "nvfp4"
    if dtype_tag == "F8_E4M3":
        return "mxfp8"
    raise ValueError(f"Unsupported expert dtype {dtype_tag!r} for layer {layer_idx}")


def _oracle_deinterleave_w13(arr: np.ndarray) -> np.ndarray:
    """Split alternating (gate_i, up_i) rows into contiguous [all_gate; all_up]."""
    return np.ascontiguousarray(np.concatenate([arr[:, 0::2, :], arr[:, 1::2, :]], axis=1))


def _rms_norm_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return (_rms_norm_unweighted(x, eps) * weight.to(torch.float32)).to(torch.bfloat16)


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True))
    factor = torch.minimum(
        torch.full_like(norm, threshold) / (norm + 1.0e-6),
        torch.ones_like(norm),
    )
    return (xf * factor).to(torch.bfloat16)


def _scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    scaled = x.to(torch.float32) * scale.to(torch.float32)
    return _l2_clip(scaled, threshold)


def _log_scaled_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
    pos_ids: torch.Tensor,
    alpha: float,
    n_floor: int,
) -> torch.Tensor:
    clipped = _scaled_l2_clip(x, scale, threshold)
    ratio = torch.clamp((pos_ids.to(torch.float32) + 1.0) / float(n_floor), min=1.0)
    tau = 1.0 + alpha * torch.log(ratio)
    while tau.ndim < clipped.ndim:
        tau = tau.unsqueeze(-1)
    return (clipped.to(torch.float32) * tau).to(torch.bfloat16)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    return torch.stack((-x1, x0), dim=-1).flatten(-2)


def preprocess_image_reference(
    rgb_uint8: np.ndarray, cfg: Inkling2LoopConfig
) -> tuple[torch.Tensor, int, int]:
    """Match Inkling2ImageProcessor + Inkling2VisionModel 2x2 merge-block patch packing."""
    ip = cfg.image_processor
    height, width, channels = rgb_uint8.shape
    if channels != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {rgb_uint8.shape}")
    rows = math.ceil(height / ip.tile_height)
    cols = math.ceil(width / ip.tile_width)
    pad_h = rows * ip.tile_height - height
    pad_w = cols * ip.tile_width - width
    arr = rgb_uint8.astype(np.float32)
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=ip.pad_value)
    mean = np.asarray(ip.image_mean, dtype=np.float32)
    std = np.asarray(ip.image_std, dtype=np.float32)
    arr = (arr * np.float32(ip.rescale_factor) - mean) / std
    merge = ip.spatial_merge_size
    patch = ip.patch_size
    tiles = arr.reshape(rows, merge, patch, cols, merge, patch, 3)
    tiles = tiles.transpose(0, 3, 1, 4, 2, 5, 6)
    patches = tiles.reshape(-1, 3 * patch * patch)
    return torch.from_numpy(np.ascontiguousarray(patches)).to(torch.bfloat16), rows, cols


def encode_inkling2_chat_reference(
    tok,
    special_ids: dict[str, int],
    prompt: str,
    num_image_tokens: int,
    effort_literal: str = "0",
) -> list[int]:
    """Match thinkingmachines/Inkling-2-Mini chat_template.jinja for a single image + text user turn."""

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    return (
        [special_ids["message_system"], special_ids["content_text"]]
        + _enc(f"Thinking effort level: {effort_literal}")
        + [special_ids["end_message"]]
        + [special_ids["message_user"], special_ids["content_image"]]
        + [special_ids["image_token"]] * num_image_tokens
        + [special_ids["end_message"]]
        + [special_ids["message_user"], special_ids["content_text"]]
        + _enc(prompt)
        + [special_ids["end_message"]]
    )


class Inkling2LoopReference:
    """Standalone PyTorch BF16/FP32 reference for Inkling2-Loop."""

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        self.model_dir = Path(model_dir)
        self.cfg = Inkling2LoopConfig.from_dir(self.model_dir)
        self.device = torch.device(device)
        self.ckpt = SafetensorsCheckpoint(self.model_dir)
        self._fp4_lut_t = torch.from_numpy(_oracle_fp4_byte_lut()).to(self.device)
        self._e8m0_lut_t = torch.from_numpy(_oracle_e8m0_lut()).to(self.device)
        import ml_dtypes

        fp8_vals = (
            np.arange(256, dtype=np.uint8)
            .view(np.dtype(ml_dtypes.float8_e4m3fn))
            .astype(np.float32)
        )
        self._fp8_lut_t = torch.from_numpy(fp8_vals).to(self.device)
        self._layer_expert_fmt = [
            _oracle_detect_expert_format(self.ckpt, i)
            for i in range(self.cfg.text.num_hidden_layers)
        ]
        self._raw_layer_cache: dict[int, tuple] = {}
        self._tensor_cache: dict[tuple[str, str], torch.Tensor] = {}

    def close(self) -> None:
        self._raw_layer_cache.clear()
        self._tensor_cache.clear()
        self.ckpt.close()

    def __enter__(self) -> Inkling2LoopReference:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _bf16(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        key = ("bf16", name)
        cached = self._tensor_cache.get(key)
        if cached is not None:
            return cached
        arr = self.ckpt.bf16(name, shape).astype(np.float32)
        tensor = torch.from_numpy(arr).to(device=self.device, dtype=torch.bfloat16)
        self._tensor_cache[key] = tensor
        return tensor

    def _fp32(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        key = ("fp32", name)
        cached = self._tensor_cache.get(key)
        if cached is not None:
            return cached
        arr = self.ckpt.fp32(name, shape)
        tensor = torch.from_numpy(arr.copy()).to(device=self.device, dtype=torch.float32)
        self._tensor_cache[key] = tensor
        return tensor

    def _load_expert(self, layer_idx: int, expert_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.cfg.text
        fmt = self._layer_expert_fmt[layer_idx]
        prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
        e = t.n_routed_experts
        h = t.hidden_size
        inter = t.moe_intermediate_size

        if layer_idx not in self._raw_layer_cache:
            if fmt == "nvfp4":
                w13_q = _oracle_deinterleave_w13(
                    self.ckpt.raw_bytes_u8(
                        f"{prefix}.w13_weight", (e, 2 * inter, h // 2), allowed_dtypes=("U8",)
                    )
                )
                w13_s = _oracle_deinterleave_w13(
                    self.ckpt.raw_bytes_u8(
                        f"{prefix}.w13_weight_scale",
                        (e, 2 * inter, h // 16),
                        allowed_dtypes=("F8_E4M3",),
                    )
                )
                w13_f = self.ckpt.fp32(f"{prefix}.w13_weight_amax", (e,)) / float(
                    self.ckpt.fp32(f"{prefix}.w13_weight_outer_scale_denominator", (1,))[0]
                )
                w2_q = self.ckpt.raw_bytes_u8(
                    f"{prefix}.w2_weight", (e, h, inter // 2), allowed_dtypes=("U8",)
                )
                w2_s = self.ckpt.raw_bytes_u8(
                    f"{prefix}.w2_weight_scale", (e, h, inter // 16), allowed_dtypes=("F8_E4M3",)
                )
                w2_f = self.ckpt.fp32(f"{prefix}.w2_weight_amax", (e,)) / float(
                    self.ckpt.fp32(f"{prefix}.w2_weight_outer_scale_denominator", (1,))[0]
                )
                self._raw_layer_cache[layer_idx] = (
                    torch.from_numpy(w13_q.view(np.int8).copy()).to(self.device),
                    torch.from_numpy(w13_s.copy()).to(self.device),
                    torch.from_numpy(w13_f.astype(np.float32, copy=True)).to(self.device),
                    torch.from_numpy(w2_q.view(np.int8).copy()).to(self.device),
                    torch.from_numpy(w2_s.copy()).to(self.device),
                    torch.from_numpy(w2_f.astype(np.float32, copy=True)).to(self.device),
                )
            else:
                w13_q = _oracle_deinterleave_w13(
                    self.ckpt.raw_bytes_u8(
                        f"{prefix}.w13_weight", (e, 2 * inter, h), allowed_dtypes=("F8_E4M3",)
                    )
                )
                w13_s = _oracle_deinterleave_w13(
                    self.ckpt.raw_bytes_u8(
                        f"{prefix}.w13_weight_scale",
                        (e, 2 * inter, h // 32),
                        allowed_dtypes=("U8",),
                    )
                )
                w2_q = self.ckpt.raw_bytes_u8(
                    f"{prefix}.w2_weight", (e, h, inter), allowed_dtypes=("F8_E4M3",)
                )
                w2_s = self.ckpt.raw_bytes_u8(
                    f"{prefix}.w2_weight_scale", (e, h, inter // 32), allowed_dtypes=("U8",)
                )
                self._raw_layer_cache[layer_idx] = (
                    torch.from_numpy(w13_q.copy()).to(self.device),
                    torch.from_numpy(w13_s.view(np.int8).copy()).to(self.device),
                    torch.from_numpy(w2_q.copy()).to(self.device),
                    torch.from_numpy(w2_s.view(np.int8).copy()).to(self.device),
                )

        if fmt == "nvfp4":
            w13_q, w13_s, w13_f, w2_q, w2_s, w2_f = self._raw_layer_cache[layer_idx]
            u13 = self._fp4_lut_t[w13_q[expert_id].to(torch.long) + 128].reshape(
                2 * inter, h // 16, 16
            )
            s13 = self._fp8_lut_t[w13_s[expert_id].to(torch.long)].unsqueeze(-1)
            w13 = (u13 * s13 * w13_f[expert_id]).reshape(2 * inter, h).to(torch.bfloat16)

            u2 = self._fp4_lut_t[w2_q[expert_id].to(torch.long) + 128].reshape(h, inter // 16, 16)
            s2 = self._fp8_lut_t[w2_s[expert_id].to(torch.long)].unsqueeze(-1)
            w2 = (u2 * s2 * w2_f[expert_id]).reshape(h, inter).to(torch.bfloat16)
        else:
            w13_q, w13_s, w2_q, w2_s = self._raw_layer_cache[layer_idx]
            q13 = self._fp8_lut_t[w13_q[expert_id].to(torch.long)].reshape(2 * inter, h // 32, 32)
            s13 = self._e8m0_lut_t[w13_s[expert_id].to(torch.long) + 128].unsqueeze(-1)
            w13 = (q13 * s13).reshape(2 * inter, h).to(torch.bfloat16)

            q2 = self._fp8_lut_t[w2_q[expert_id].to(torch.long)].reshape(h, inter // 32, 32)
            s2 = self._e8m0_lut_t[w2_s[expert_id].to(torch.long) + 128].unsqueeze(-1)
            w2 = (q2 * s2).reshape(h, inter).to(torch.bfloat16)

        return w13, w2

    @torch.no_grad()
    def encode_visual(self, patches_bf16: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        v = self.cfg.vision
        h = v.hidden_size
        heads = v.num_attention_heads
        hd = v.head_dim
        merge = v.spatial_merge_size
        patch_h = rows * merge
        patch_w = cols * merge
        pos_n = v.posemb_grid_size * v.posemb_grid_size

        patches = patches_bf16.to(device=self.device, dtype=torch.bfloat16)
        w_patch = self._bf16(
            "model.visual.backbone.embeddings.patch_embedding.weight", (h, v.patch_features)
        )
        patch_emb = F.linear(patches.to(torch.float32), w_patch.to(torch.float32))

        posemb = (
            self._bf16("model.visual.backbone.embeddings.position_embedding", (pos_n, h))
            .to(torch.float32)
            .view(1, v.posemb_grid_size, v.posemb_grid_size, h)
            .permute(0, 3, 1, 2)
        )
        interp = F.interpolate(
            posemb, size=(patch_h, patch_w), mode="bilinear", align_corners=False
        )
        pos_flat = (
            interp.squeeze(0)
            .permute(1, 2, 0)
            .reshape(rows, merge, cols, merge, h)
            .permute(0, 2, 1, 3, 4)
            .reshape(-1, h)
        )
        # Single-rounding FP32 patch_emb + pos_emb -> BF16 (matching cls_vec and TRT vision.py).
        patch_emb = (patch_emb + pos_flat).to(torch.bfloat16)

        cls_vec = (
            (
                self._bf16("model.visual.backbone.embeddings.class_embedding", (h,)).to(
                    torch.float32
                )
                + self._bf16("model.visual.backbone.embeddings.cls_position_embedding", (h,)).to(
                    torch.float32
                )
            )
            .to(torch.bfloat16)
            .unsqueeze(0)
        )
        x = torch.cat([cls_vec, patch_emb], dim=0)
        x = F.layer_norm(
            x.to(torch.float32),
            (h,),
            self._bf16("model.visual.backbone.ln_pre.weight", (h,)).to(torch.float32),
            self._bf16("model.visual.backbone.ln_pre.bias", (h,)).to(torch.float32),
            v.layer_norm_eps,
        ).to(torch.bfloat16)

        # Axial 2D RoPE: 1-indexed (row + 1, col + 1), [freq_w, freq_h] repeated x2, CLS at (0, 0).
        spatial_dim = hd // 2
        inv_freq = 1.0 / (
            v.rope_theta
            ** (
                torch.arange(0, spatial_dim, 2, device=self.device, dtype=torch.float32)
                / spatial_dim
            )
        )
        pos_h_list = [0.0]
        pos_w_list = [0.0]
        for tr in range(rows):
            for tc in range(cols):
                for mr in range(merge):
                    for mc in range(merge):
                        pos_h_list.append(float(tr * merge + mr + 1))
                        pos_w_list.append(float(tc * merge + mc + 1))
        ph = torch.tensor(pos_h_list, device=self.device, dtype=torch.float32)
        pw = torch.tensor(pos_w_list, device=self.device, dtype=torch.float32)
        angles = torch.cat(
            [
                torch.outer(pw, inv_freq).repeat_interleave(2, dim=-1),
                torch.outer(ph, inv_freq).repeat_interleave(2, dim=-1),
            ],
            dim=-1,
        )
        cos = torch.cos(angles).unsqueeze(1)  # (S, 1, hd)
        sin = torch.sin(angles).unsqueeze(1)

        scale = 1.0 / math.sqrt(float(hd))
        for i in range(v.num_hidden_layers):
            p = f"model.visual.backbone.layers.{i}"
            res = x
            ln1 = F.layer_norm(
                x.to(torch.float32),
                (h,),
                self._bf16(f"{p}.ln_1.weight", (h,)).to(torch.float32),
                self._bf16(f"{p}.ln_1.bias", (h,)).to(torch.float32),
                v.layer_norm_eps,
            ).to(torch.bfloat16)
            q = F.linear(
                ln1,
                self._bf16(f"{p}.self_attn.q_proj.weight", (h, h)),
                self._bf16(f"{p}.self_attn.q_proj.bias", (h,)),
            ).view(-1, heads, hd)
            k = F.linear(
                ln1,
                self._bf16(f"{p}.self_attn.k_proj.weight", (h, h)),
                self._bf16(f"{p}.self_attn.k_proj.bias", (h,)),
            ).view(-1, heads, hd)
            val = F.linear(
                ln1,
                self._bf16(f"{p}.self_attn.v_proj.weight", (h, h)),
                self._bf16(f"{p}.self_attn.v_proj.bias", (h,)),
            ).view(-1, heads, hd)

            qf = q.to(torch.float32)
            kf = k.to(torch.float32)
            q = (qf * cos + _rotate_pairwise(qf) * sin).to(torch.bfloat16)
            k = (kf * cos + _rotate_pairwise(kf) * sin).to(torch.bfloat16)

            qh = q.permute(1, 0, 2).to(torch.float32)
            kh = k.permute(1, 0, 2).to(torch.float32)
            vh = val.permute(1, 0, 2).to(torch.float32)
            probs = torch.softmax(torch.matmul(qh, kh.transpose(-1, -2)) * scale, dim=-1)
            attn_out = torch.matmul(probs, vh).to(torch.bfloat16).permute(1, 0, 2).reshape(-1, h)
            attn_proj = F.linear(
                attn_out,
                self._bf16(f"{p}.self_attn.out_proj.weight", (h, h)),
                self._bf16(f"{p}.self_attn.out_proj.bias", (h,)),
            )
            ls1 = self._bf16(f"{p}.ls_1.gamma", (h,)).to(torch.float32)
            x = (res.to(torch.float32) + ls1 * attn_proj.to(torch.float32)).to(torch.bfloat16)

            res = x
            ln2 = F.layer_norm(
                x.to(torch.float32),
                (h,),
                self._bf16(f"{p}.ln_2.weight", (h,)).to(torch.float32),
                self._bf16(f"{p}.ln_2.bias", (h,)).to(torch.float32),
                v.layer_norm_eps,
            ).to(torch.bfloat16)
            mlp = F.linear(
                ln2,
                self._bf16(f"{p}.mlp.c_fc.weight", (v.intermediate_size, h)),
                self._bf16(f"{p}.mlp.c_fc.bias", (v.intermediate_size,)),
            )
            mlp = F.gelu(mlp.to(torch.float32), approximate="none").to(torch.bfloat16)
            mlp = F.linear(
                mlp,
                self._bf16(f"{p}.mlp.c_proj.weight", (h, v.intermediate_size)),
                self._bf16(f"{p}.mlp.c_proj.bias", (h,)),
            )
            ls2 = self._bf16(f"{p}.ls_2.gamma", (h,)).to(torch.float32)
            x = (res.to(torch.float32) + ls2 * mlp.to(torch.float32)).to(torch.bfloat16)

        patch_states = x[1:].reshape(-1, v.merge_unit * h)
        m1 = F.linear(
            patch_states,
            self._bf16("model.visual.proj_in.weight", (v.projection_hidden_dim, v.merge_unit * h)),
        )
        m1 = F.gelu(m1.to(torch.float32), approximate="none").to(torch.bfloat16)
        return F.linear(
            m1,
            self._bf16(
                "model.visual.proj_out.weight", (v.text_hidden_size, v.projection_hidden_dim)
            ),
        )

    def _block_attn_res(
        self, blocks: list[torch.Tensor], partial: torch.Tensor, query_fp32: torch.Tensor
    ) -> torch.Tensor:
        h = partial.shape[-1]
        stacked = (
            torch.stack([*[b.to(torch.float32) for b in blocks], partial.to(torch.float32)], dim=1)
            if blocks
            else partial.to(torch.float32).unsqueeze(1)
        )  # (T, B+1, H)
        normed = _rms_norm_unweighted(stacked, 1.0e-6)
        q = query_fp32.reshape(-1, h)  # (Q, H)
        scores = torch.einsum("qh,tbh->tqb", q, normed) / math.sqrt(float(h))
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("tqb,tbh->tqh", probs, normed)  # (T, Q, H) FP32

    def _message_gate(
        self,
        h_fp32: torch.Tensor,
        msg_fp32: torch.Tensor,
        down_w: torch.Tensor,
        forget_w: torch.Tensor,
        gain_w: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.cfg.text.rms_norm_eps
        hn = _rms_norm_unweighted(h_fp32, eps)
        mn = _rms_norm_unweighted(msg_fp32, eps)
        cat = torch.cat([hn, mn], dim=-1).to(torch.bfloat16)
        low = (
            F.linear(cat.to(torch.float32), down_w.to(torch.float32))
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        forget = torch.tanh(F.linear(low, forget_w))
        gain = torch.tanh(F.linear(low, gain_w))
        return (1.0 - forget) * h_fp32 + gain * msg_fp32

    def _static_sconv(self, x: torch.Tensor, weight_c_k: torch.Tensor, k: int) -> torch.Tensor:
        xf = x.to(torch.float32)
        full = F.pad(xf, (0, 0, k - 1, 0))
        acc = torch.zeros_like(xf)
        for idx in range(k):
            acc = acc + full[idx : idx + xf.shape[0]] * weight_c_k[:, idx].unsqueeze(0)
        return ((acc + xf) / math.sqrt(float(k + 1))).to(torch.bfloat16)

    def _dynamic_sconv(
        self,
        x: torch.Tensor,
        dyn_in: torch.Tensor,
        static_k_c: torch.Tensor,
        proj_hk_in: torch.Tensor,
        num_heads: int,
        k: int,
    ) -> torch.Tensor:
        c = x.shape[1]
        hd = c // num_heads
        dyn_raw = (
            F.linear(dyn_in.to(torch.float32), proj_hk_in.to(torch.float32))
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        dyn = dyn_raw.view(-1, num_heads, 1, k)
        stat = static_k_c.to(torch.float32).T.view(1, num_heads, hd, k)
        weights = (stat + dyn).reshape(-1, c, k)

        xf = x.to(torch.float32)
        full = F.pad(xf, (0, 0, k - 1, 0))
        acc = torch.zeros_like(xf)
        for lag in range(k):
            start = k - 1 - lag
            acc = acc + full[start : start + xf.shape[0]] * weights[:, :, lag]
        return ((acc + xf) / math.sqrt(float(2 * k + 1))).to(torch.bfloat16)

    def _run_layer(
        self,
        layer_idx: int,
        hidden_in: torch.Tensor,
        blocks: list[torch.Tensor],
        layer_msg: torch.Tensor | None,
    ) -> torch.Tensor:
        t = self.cfg.text
        h = t.hidden_size
        t_len = hidden_in.shape[0]
        is_sliding = t.is_sliding_layer(layer_idx)
        is_loop = t.is_loop_layer(layer_idx)
        is_boundary = t.is_block_boundary(layer_idx)
        heads = t.layer_num_heads(layer_idx)
        kv_heads = t.layer_num_kv_heads(layer_idx)
        hd = t.layer_head_dim(layer_idx)
        n_rep = heads // kv_heads
        kv_dim = kv_heads * hd
        rel_ext = t.layer_rel_extent(layer_idx)
        p = f"model.llm.layers.{layer_idx}"
        pos = torch.arange(t_len, device=self.device, dtype=torch.int32)

        # 1. Attention residual input
        if layer_idx == 0:
            q_h = k_h = v_h = hidden_in.to(torch.float32)
        elif is_sliding:
            aq = self._fp32(f"model.llm.attn_res.attn_queries.{layer_idx - 1}", (h,))
            q_h = k_h = v_h = self._block_attn_res(blocks, hidden_in, aq)[:, 0, :]
        else:
            aq = self._fp32(f"model.llm.attn_res.attn_queries.{layer_idx - 1}", (3, h))
            qkv_res = self._block_attn_res(blocks, hidden_in, aq)
            q_h, k_h, v_h = qkv_res[:, 0, :], qkv_res[:, 1, :], qkv_res[:, 2, :]

        # 2. Optional loop message gates
        if is_loop and layer_msg is not None:
            r = t.loop_gate_rank
            q_h = self._message_gate(
                q_h,
                layer_msg[:, 0, :],
                self._bf16(f"{p}.controllers.attn.down_weight", (r, 2 * h)),
                self._fp32(f"{p}.controllers.attn.forget_weight", (h, r)),
                self._fp32(f"{p}.controllers.attn.gain_weight", (h, r)),
            )
            k_h = self._message_gate(
                k_h,
                layer_msg[:, 1, :],
                self._bf16(f"{p}.controllers.k.down_weight", (r, 2 * h)),
                self._fp32(f"{p}.controllers.k.forget_weight", (h, r)),
                self._fp32(f"{p}.controllers.k.gain_weight", (h, r)),
            )
            v_h = self._message_gate(
                v_h,
                layer_msg[:, 2, :],
                self._bf16(f"{p}.controllers.v.down_weight", (r, 2 * h)),
                self._fp32(f"{p}.controllers.v.forget_weight", (h, r)),
                self._fp32(f"{p}.controllers.v.gain_weight", (h, r)),
            )

        # 3. Pre-attention RMSNorm
        if is_sliding:
            in_norm = self._bf16(f"{p}.attn_norm.weight", (h,))
            q_in = _rms_norm(q_h, in_norm, t.rms_norm_eps)
            k_in = (
                _rms_norm(k_h, in_norm, t.rms_norm_eps)
                if (is_loop and layer_msg is not None)
                else q_in
            )
            v_in = (
                _rms_norm(v_h, in_norm, t.rms_norm_eps)
                if (is_loop and layer_msg is not None)
                else q_in
            )
        else:
            q_in = _rms_norm(q_h, self._bf16(f"{p}.q_input_norm.weight", (h,)), t.rms_norm_eps)
            k_in = _rms_norm(k_h, self._bf16(f"{p}.k_input_norm.weight", (h,)), t.rms_norm_eps)
            v_in = _rms_norm(v_h, self._bf16(f"{p}.v_input_norm.weight", (h,)), t.rms_norm_eps)

        # 4. Q/K/V + sconv + L2 clip / RMSNorm
        q_raw = (
            F.linear(
                q_in.to(torch.float32),
                self._bf16(f"{p}.attn.wq_du.weight", (heads * hd, h)).to(torch.float32),
            )
            .to(torch.bfloat16)
            .view(t_len, heads, hd)
        )
        q_clip_s = self._bf16(f"{p}.attn.q_l2_clip.scale", (heads, hd))
        q_normed = (
            _scaled_l2_clip(q_raw, q_clip_s, t.qk_l2_clip_threshold)
            if is_sliding
            else _log_scaled_l2_clip(
                q_raw,
                q_clip_s,
                t.qk_l2_clip_threshold,
                pos,
                t.log_scaling_alpha,
                t.log_scaling_n_floor,
            )
        )
        q_states = q_normed.permute(1, 0, 2)

        k_lin = F.linear(
            k_in.to(torch.float32),
            self._bf16(f"{p}.attn.wk_dv.weight", (kv_dim, h)).to(torch.float32),
        ).to(torch.bfloat16)
        v_lin = F.linear(
            v_in.to(torch.float32),
            self._bf16(f"{p}.attn.wv_dv.weight", (kv_dim, h)).to(torch.float32),
        ).to(torch.bfloat16)
        if is_sliding:
            kw = self._fp32(f"{p}.attn.k_sconv.weight", (kv_dim, 1, t.sconv_kernel_size)).reshape(
                kv_dim, t.sconv_kernel_size
            )
            vw = self._fp32(f"{p}.attn.v_sconv.weight", (kv_dim, 1, t.sconv_kernel_size)).reshape(
                kv_dim, t.sconv_kernel_size
            )
            k_conv = self._static_sconv(k_lin, kw, t.sconv_kernel_size)
            v_conv = self._static_sconv(v_lin, vw, t.sconv_kernel_size)
        else:
            k_conv = self._dynamic_sconv(
                k_lin,
                k_in,
                self._bf16(f"{p}.attn.k_sconv.static_w", (t.sconv_kernel_size, kv_dim)),
                self._bf16(f"{p}.attn.k_sconv.weight_proj", (kv_heads * t.sconv_kernel_size, h)),
                kv_heads,
                t.sconv_kernel_size,
            )
            v_conv = self._dynamic_sconv(
                v_lin,
                v_in,
                self._bf16(f"{p}.attn.v_sconv.static_w", (t.sconv_kernel_size, kv_dim)),
                self._bf16(f"{p}.attn.v_sconv.weight_proj", (kv_heads * t.sconv_kernel_size, h)),
                kv_heads,
                t.sconv_kernel_size,
            )
        k_states = _l2_clip(k_conv.view(t_len, kv_heads, hd), t.qk_l2_clip_threshold).permute(
            1, 0, 2
        )
        v_states = (
            _rms_norm_unweighted(v_conv.view(t_len, kv_heads, hd), t.rms_norm_eps)
            .to(torch.bfloat16)
            .permute(1, 0, 2)
        )

        k_rep = k_states.repeat_interleave(n_rep, dim=0)
        v_rep = v_states.repeat_interleave(n_rep, dim=0)

        # 5. Relative position bias
        rel_raw = (
            F.linear(
                q_in.to(torch.float32),
                self._bf16(f"{p}.attn.wr_du.weight", (heads * t.d_rel, h)).to(torch.float32),
            )
            .to(torch.bfloat16)
            .view(t_len, heads, t.d_rel)
        )
        rel_clip_s = self._bf16(f"{p}.attn.rel_l2_clip.scale", (heads, t.d_rel))
        rel_states = (
            _scaled_l2_clip(rel_raw, rel_clip_s, t.rel_l2_clip_threshold)
            if is_sliding
            else _log_scaled_l2_clip(
                rel_raw,
                rel_clip_s,
                t.rel_l2_clip_threshold,
                pos,
                t.log_scaling_alpha,
                t.log_scaling_n_floor,
            )
        )
        rel_proj = self._bf16(f"{p}.attn.rel_logits_proj.proj", (t.d_rel, rel_ext)).to(
            torch.float32
        )
        rel_logits = torch.matmul(rel_states.to(torch.float32), rel_proj).permute(
            1, 0, 2
        )  # (heads, T, rel_ext)

        dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # (T, T)
        valid_rel = (dist >= 0) & (dist < rel_ext)
        clamped = dist.clamp(0, rel_ext - 1).to(torch.long).unsqueeze(0).expand(heads, t_len, t_len)
        pos_bias = torch.gather(rel_logits, 2, clamped)
        pos_bias = torch.where(valid_rel.unsqueeze(0), pos_bias, torch.zeros_like(pos_bias))

        # 6. Attention scores + mask + per-token sink softmax
        visible = dist >= 0
        if is_sliding:
            visible = visible & (dist < t.sliding_window_size)
        mask = torch.where(
            visible,
            torch.zeros((t_len, t_len), device=self.device),
            torch.full((t_len, t_len), -1.0e30, device=self.device),
        )
        scores = torch.matmul(
            q_states.to(torch.float32), k_rep.to(torch.float32).transpose(-1, -2)
        ) / math.sqrt(float(hd))
        scores = scores + pos_bias + mask.unsqueeze(0)
        sinks = (
            F.linear(
                q_in.to(torch.float32),
                self._bf16(f"{p}.attn.attn_sink_proj.weight", (heads, h)).to(torch.float32),
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        combined = torch.cat([scores, sinks.T.unsqueeze(-1)], dim=2)
        probs = torch.softmax(combined, dim=2)[:, :, :t_len].to(torch.bfloat16)

        attn_out = (
            torch.matmul(probs.to(torch.float32), v_rep.to(torch.float32))
            .permute(1, 0, 2)
            .reshape(t_len, heads * hd)
        )
        gate = torch.sigmoid(
            F.linear(
                q_in.to(torch.float32),
                self._bf16(f"{p}.attn.gate_attn.weight", (heads * hd, h)).to(torch.float32),
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        o_out = F.linear(
            (attn_out * gate).to(torch.bfloat16).to(torch.float32),
            self._bf16(f"{p}.attn.wo_ud.weight", (h, heads * hd)).to(torch.float32),
        ).to(torch.bfloat16)

        # 7. Post-attention conv + block boundary residual
        post_attn_w = self._fp32(f"{p}.attn_sconv.weight", (h, 1, t.conv_kernel_size)).reshape(
            h, t.conv_kernel_size
        )
        post_attn = self._static_sconv(o_out, post_attn_w, t.conv_kernel_size).to(torch.float32)
        if is_boundary:
            residual = post_attn
            mlp_blocks = [*blocks, hidden_in]
        else:
            residual = hidden_in.to(torch.float32) + post_attn
            mlp_blocks = blocks

        # 8. MLP attention-residual + optional loop message gate + router + routed experts
        mlp_q = self._fp32(f"model.llm.attn_res.mlp_queries.{layer_idx}", (h,))
        mlp_h = self._block_attn_res(mlp_blocks, residual, mlp_q)[:, 0, :]
        if is_loop and layer_msg is not None:
            r = t.loop_gate_rank
            mlp_h = self._message_gate(
                mlp_h,
                layer_msg[:, 3, :],
                self._bf16(f"{p}.controllers.mlp.down_weight", (r, 2 * h)),
                self._fp32(f"{p}.controllers.mlp.forget_weight", (h, r)),
                self._fp32(f"{p}.controllers.mlp.gain_weight", (h, r)),
            )
        mlp_tokens = _rms_norm(mlp_h, self._bf16(f"{p}.mlp_norm.weight", (h,)), t.rms_norm_eps)

        router_w = self._fp32(f"{p}.mlp.gate.weight", (t.n_routed_experts, h))
        router_b = self._fp32(f"{p}.mlp.gate.bias", (t.n_routed_experts,))
        scores_r = torch.sigmoid(F.linear(mlp_tokens.to(torch.float32), router_w))
        _, topk_idx = torch.topk(scores_r + router_b.unsqueeze(0), t.num_experts_per_tok, dim=-1)
        topk_w = torch.gather(scores_r, 1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1.0e-20)) * t.routed_scaling_factor

        moe_sum = torch.zeros((t_len, h), device=self.device, dtype=torch.float32)
        idx_cpu = topk_idx.detach().cpu().numpy()
        groups: dict[int, tuple[list[int], list[int]]] = {}
        for ti in range(t_len):
            for ki in range(t.num_experts_per_tok):
                eid = int(idx_cpu[ti, ki])
                entry = groups.get(eid)
                if entry is None:
                    groups[eid] = ([ti], [ki])
                else:
                    entry[0].append(ti)
                    entry[1].append(ki)
        for eid, (tok_list, k_list) in groups.items():
            tok_idx = torch.tensor(tok_list, device=self.device, dtype=torch.long)
            k_idx = torch.tensor(k_list, device=self.device, dtype=torch.long)
            xs = mlp_tokens.index_select(0, tok_idx).to(torch.float32)
            w13, w2 = self._load_expert(layer_idx, eid)
            gu = F.linear(xs, w13.to(torch.float32)).to(torch.bfloat16)
            g_part = gu[:, : t.moe_intermediate_size].to(torch.float32)
            u_part = gu[:, t.moe_intermediate_size :].to(torch.float32)
            act = (
                _softcap(g_part, t.mlp_gate_softcap)
                * torch.sigmoid(g_part)
                * _softcap(u_part, t.mlp_up_softcap)
            ).to(torch.bfloat16)
            ye = (
                F.linear(act.to(torch.float32), w2.to(torch.float32))
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            moe_sum.index_add_(0, tok_idx, topk_w[tok_idx, k_idx].unsqueeze(-1) * ye)

        post_mlp_w = self._fp32(f"{p}.mlp_sconv.weight", (h, 1, t.conv_kernel_size)).reshape(
            h, t.conv_kernel_size
        )
        post_mlp = self._static_sconv(
            moe_sum.to(torch.bfloat16), post_mlp_w, t.conv_kernel_size
        ).to(torch.float32)
        return (residual + post_mlp).to(torch.bfloat16)

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: list[int],
        media_mask: list[int] | None = None,
        media_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = self.cfg.text
        h_dim = t.hidden_size
        ids_t = torch.tensor(input_ids, device=self.device, dtype=torch.long)
        embed_w = self._bf16("model.llm.embed.weight", (t.vocab_size, h_dim))
        h = F.embedding(ids_t, embed_w)
        h = _rms_norm(h, self._bf16("model.llm.embed_norm.weight", (h_dim,)), t.rms_norm_eps)
        if media_mask is not None and media_features is not None and any(media_mask):
            mask_t = torch.tensor(media_mask, device=self.device, dtype=torch.bool)
            h = h.clone()
            h[mask_t] = media_features.to(device=self.device, dtype=torch.bfloat16)

        blocks: list[torch.Tensor] = []
        for i in range(0, t.loop_layer_index_start):
            next_h = self._run_layer(i, h, blocks, None)
            if t.is_block_boundary(i):
                blocks.append(h)
            h = next_h

        pre_loop_h = h
        pre_loop_blocks = list(blocks)
        num_pre_blocks = len(pre_loop_blocks)
        n_loop = t.num_loop_layers

        for i in range(t.loop_layer_index_start, t.loop_layer_index_end):
            next_h = self._run_layer(i, h, blocks, None)
            if t.is_block_boundary(i):
                blocks.append(h)
            h = next_h

        q_raw = self._fp32("model.llm.middle_cycle_cross_pass_queries", (2 * n_loop, h_dim)).view(
            n_loop, 2, h_dim
        )
        kv_raw = self._fp32(
            "model.llm.middle_cycle_cross_pass_kv_queries", (2 * n_loop, h_dim)
        ).view(n_loop, 2, h_dim)
        flat_q = torch.cat([q_raw[:, :1], kv_raw, q_raw[:, 1:]], dim=1).reshape(n_loop * 4, h_dim)

        for _ in range(1, t.loop_num_passes):
            msgs = self._block_attn_res(blocks[num_pre_blocks + 1 :], h, flat_q).view(
                -1, n_loop, 4, h_dim
            )
            h = pre_loop_h
            blocks = list(pre_loop_blocks)
            for j, layer_idx in enumerate(range(t.loop_layer_index_start, t.loop_layer_index_end)):
                next_h = self._run_layer(layer_idx, h, blocks, msgs[:, j, :, :])
                if t.is_block_boundary(layer_idx):
                    blocks.append(h)
                h = next_h

        for i in range(t.loop_layer_index_end, t.num_hidden_layers):
            next_h = self._run_layer(i, h, blocks, None)
            if t.is_block_boundary(i):
                blocks.append(h)
            h = next_h

        out_q = self._fp32("model.llm.attn_res.output_query", (h_dim,))
        final_h = self._block_attn_res(blocks, h, out_q)[-1:, 0, :]
        final_norm = _rms_norm(
            final_h, self._bf16("model.llm.norm.weight", (h_dim,)), t.rms_norm_eps
        )
        unembed = self._bf16("model.llm.unembed.weight", (t.vocab_size, h_dim))[
            : t.unpadded_vocab_size
        ]
        raw_logits = F.linear(final_norm.to(torch.float32), unembed.to(torch.float32)).squeeze(0)
        return _softcap(raw_logits, t.final_logit_softcapping)

    @torch.no_grad()
    def greedy_generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        media_mask: list[int] | None = None,
        media_features: torch.Tensor | None = None,
    ) -> list[int]:
        ids = list(prompt_ids)
        mask = list(media_mask) if media_mask is not None else None
        eos_set = set(self.cfg.text.eos_token_ids)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward_logits(ids, mask, media_features)
            if (
                logits.ndim != 1
                or logits.shape[0] != self.cfg.text.unpadded_vocab_size
                or not bool(torch.isfinite(logits).all().item())
            ):
                raise RuntimeError(
                    f"Reference produced invalid logits: shape={tuple(logits.shape)}"
                )
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
            if next_id in eos_set:
                break
            ids.append(next_id)
            if mask is not None:
                mask.append(0)
        return generated
