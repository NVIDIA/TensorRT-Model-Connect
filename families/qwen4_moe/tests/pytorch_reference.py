# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent, low-VRAM layer-lazy PyTorch reference for Qwen4MoeForConditionalGeneration.

Implements the exact mathematical specification of Qwen4-MoE directly on BF16 safetensors
checkpoints (compatible with transformers 5.2.0 offline CI environments without modifying pins).
Only non-expert weights stay resident on the execution device; routed experts are read on demand
from the safetensors mmap and PLE n-gram rows are gathered on the host.
"""

from __future__ import annotations

import math
from pathlib import Path
import re

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

from families.qwen4_moe.checkpoint import SafetensorsCheckpoint
from families.qwen4_moe.config import Qwen4MoeConfig, load_config


def _bf16_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    # View as int16 so torch.from_numpy works across torch>=2.0 (including PyTorch 2.2.x).
    raw = np.ascontiguousarray(arr).view(np.int16)
    return torch.from_numpy(raw.copy()).view(torch.bfloat16).to(device=device)


def _rmsnorm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    orig_dtype = x.dtype
    fp = x.float()
    if group_size is not None:
        fp = fp.reshape(*fp.shape[:-1], -1, group_size)
    out = fp * torch.rsqrt(fp.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    return (out * (1.0 + weight.float())).to(orig_dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    x_rope, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
    orig_dtype = x.dtype
    rotated = (x_rope.float() * cos.float()) + (_rotate_half(x_rope.float()) * sin.float())
    return torch.cat((rotated.to(orig_dtype), x_nope), dim=-1)


def compute_mrope_cos_sin(
    positions: list[tuple[int, int, int]],
    theta: float,
    mrope_section: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute interleaved M-RoPE cos/sin tensors of shape ``[T, rotary_dim]`` in FP32."""
    half_rot = sum(mrope_section)
    pos = torch.tensor(positions, dtype=torch.float32, device=device)  # [T, 3]
    inv_freq = 1.0 / (theta ** (torch.arange(0, half_rot, dtype=torch.float32, device=device) / half_rot))
    freqs = pos[:, :, None] * inv_freq[None, None, :]  # [T, 3, half_rot]
    cos_all = freqs.cos()
    sin_all = freqs.sin()
    cos_t = cos_all[:, 0, :].clone()
    sin_t = sin_all[:, 0, :].clone()
    for axis, offset in ((1, 1), (2, 2)):
        limit = mrope_section[axis] * 3
        sl = slice(offset, limit, 3)
        cos_t[:, sl] = cos_all[:, axis, sl]
        sin_t[:, sl] = sin_all[:, axis, sl]
    return torch.cat((cos_t, cos_t), dim=-1), torch.cat((sin_t, sin_t), dim=-1)


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
    t_bar: int = 1,
) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Aspect ratio exceeds 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def preprocess_frames_reference(
    frames_rgb: list[np.ndarray],
    cfg: Qwen4MoeConfig,
    *,
    video: bool,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Preprocess RGB uint8 HWC frames into Qwen4 visual patches ``[N_patches, patch_width]``."""
    vis = cfg.vision
    vp = cfg.visual_processor
    factor = vis.patch_size * vis.spatial_merge_size
    src_h, src_w = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
    t_bar = (
        ((len(frames_rgb) + vis.temporal_patch_size - 1) // vis.temporal_patch_size)
        * vis.temporal_patch_size
        if video
        else 1
    )
    dst_h, dst_w = smart_resize(
        src_h,
        src_w,
        factor=factor,
        min_pixels=vp.video_min_pixels if video else vp.image_min_pixels,
        max_pixels=vp.video_max_pixels if video else vp.image_max_pixels,
        t_bar=t_bar,
    )
    mean = torch.tensor(vp.image_mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(vp.image_std, dtype=torch.float32).view(3, 1, 1)

    from PIL import Image

    if dtype is None:
        dtype = torch.float16 if cfg.mixed_nvfp4 else torch.bfloat16
    resized: list[torch.Tensor] = []
    for frame in frames_rgb:
        pil_img = Image.fromarray(np.array(frame, dtype=np.uint8, copy=True), mode="RGB")
        pil_res = pil_img.resize((dst_w, dst_h), Image.Resampling.BICUBIC)
        t = torch.from_numpy(np.array(pil_res, dtype=np.float32, copy=True)).permute(2, 0, 1) / 255.0
        r = ((t - mean) / std).to(dtype)
        resized.append(r)
    while len(resized) % vis.temporal_patch_size != 0:
        resized.append(resized[-1])
    video_t = torch.stack(resized, dim=0)  # [T_pad, 3, H, W]
    grid_t = video_t.shape[0] // vis.temporal_patch_size
    grid_h = dst_h // vis.patch_size
    grid_w = dst_w // vis.patch_size
    m = vis.spatial_merge_size
    p = vis.patch_size
    tp = vis.temporal_patch_size
    patches = video_t.reshape(grid_t, tp, 3, grid_h // m, m, p, grid_w // m, m, p)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = patches.reshape(grid_t * grid_h * grid_w, 3 * tp * p * p)
    return patches, (grid_t, grid_h, grid_w)


class Qwen4MoeReference:
    """Layer-lazy PyTorch reference for Qwen4MoeForConditionalGeneration."""

    def __init__(self, model_dir: Path, device: str | torch.device = "cuda", *,
                 precision: str | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = load_config(self.model_dir)
        if precision is None:
            precision = "fp16" if self.cfg.mixed_nvfp4 else "bf16"
        self.compute_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        self.device = torch.device(device)
        self._ckpt = SafetensorsCheckpoint(self.model_dir)
        self._ckpt.__enter__()
        self._ple_shards: list[tuple[np.ndarray, int]] = []
        self._ple_meta: dict[str, np.ndarray] = {}
        self._load_ple_metadata()

    def close(self) -> None:
        self._ckpt.__exit__(None, None, None)

    def __enter__(self) -> Qwen4MoeReference:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _w(self, key: str) -> torch.Tensor:
        return _bf16_tensor(self._ckpt.array(key), self.device).to(self.compute_dtype)

    def _mixed_projection(self, x: torch.Tensor, key: str) -> torch.Tensor:
        """Independent W4A4 reference: unpack weight levels and round activations in Torch."""
        def raw(name: str) -> torch.Tensor:
            return torch.from_numpy(self._ckpt.array(key + name).view(np.uint8).copy()).to(self.device)

        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=self.device)
        packed = raw("weight")
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        weights = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        block_scales = raw("weight_scale").view(torch.float8_e4m3fn).float()
        alpha = float(self._ckpt.array(key + "weight_scale_2").item())
        weights = (weights.unflatten(-1, (-1, 16)) * (block_scales * alpha).unsqueeze(-1)).flatten(-2).half()

        beta = float(self._ckpt.array(key + "input_scale").item())
        blocks = x.half().float().unflatten(-1, (-1, 16))
        per_block = blocks.abs().amax(dim=-1, keepdim=True) / (6 * beta)
        per_block = torch.where(per_block == 0, 1, per_block)
        effective = per_block.clamp(2 ** -9, 448).to(torch.float8_e4m3fn).float() * beta
        magnitude = (blocks / effective).abs()
        mids = (levels[:-1] + levels[1:]) / 2
        rounded = torch.bucketize(magnitude, mids)
        # At a midpoint E2M1 round-to-nearest chooses the even code.
        rounded += (magnitude.unsqueeze(-1) == mids[1::2]).any(dim=-1)
        inputs = (levels[rounded] * blocks.sign() * effective).flatten(-2).half()
        return F.linear(inputs.float(), weights.float()).half()

    def _load_ple_metadata(self) -> None:
        if not self.cfg.text.ple_layer_ids:
            return
        layer_idx = self.cfg.text.ple_layer_ids[0] - 1
        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
        shard_re = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight")
        shards = sorted(
            (int(m.group(1)), key)
            for key in self._ckpt.keys_to_files
            if (m := shard_re.fullmatch(key)) is not None
        )
        keys = [k for _, k in shards] if shards else [prefix + "ngram_embedding.weight"]
        for key in keys:
            arr = self._ckpt.array(key)
            self._ple_shards.append((arr, int(arr.shape[0])))
        self._ple_meta["multipliers"] = self._ckpt.array(prefix + "layer_multipliers").astype(np.int64)
        self._ple_meta["sizes"] = self._ckpt.array(prefix + "ngram_heads_vocab_sizes").astype(np.int64)
        self._ple_meta["offsets"] = self._ckpt.array(prefix + "ngram_heads_offsets").astype(np.int64)

    def _gather_ple_rows(self, token_ids: list[int]) -> torch.Tensor:
        """Exact PyTorch n-gram hashing + host mmap gather -> BF16 ``[T, ple_embed_dim]``."""
        eos = self.cfg.text.ngram_eos_token_id
        mults = torch.tensor(self._ple_meta["multipliers"], dtype=torch.int64)
        sizes = torch.tensor(self._ple_meta["sizes"], dtype=torch.int64)
        offsets = torch.tensor(self._ple_meta["offsets"], dtype=torch.int64)
        hpn = self.cfg.text.heads_per_ngram
        hist = [eos, eos] + list(token_ids)
        seq = torch.tensor(hist, dtype=torch.int64).unsqueeze(0)

        def _shift(shift: int) -> torch.Tensor:
            if shift == 0:
                return seq
            positions = torch.arange(seq.shape[1], dtype=torch.int64)
            eos_pos = torch.where(seq == eos, positions, -1)
            prev_eos_inc = torch.cummax(eos_pos, dim=1).values
            prev_eos = torch.cat((torch.full((1, 1), -1, dtype=torch.int64), prev_eos_inc[:, :-1]), dim=1)
            seg_start = prev_eos + 1
            pos_in_seg = positions.unsqueeze(0) - seg_start
            src_pos = positions - shift
            gathered = seq.gather(1, src_pos.clamp_min(0).unsqueeze(0))
            valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
            return torch.where(valid, gathered, torch.full_like(seq, eos))

        s0, s1, s2 = _shift(0), _shift(1), _shift(2)
        bigram = (s0 * mults[0]) ^ (s1 * mults[1])
        trigram = bigram ^ (s2 * mults[2])
        b_ids = torch.remainder(bigram.unsqueeze(-1), sizes[:hpn].view(1, 1, -1)) + offsets[:hpn].view(1, 1, -1)
        t_ids = torch.remainder(trigram.unsqueeze(-1), sizes[hpn:].view(1, 1, -1)) + offsets[hpn:].view(1, 1, -1)
        row_ids = torch.cat((b_ids, t_ids), dim=-1)[0, 2:].reshape(-1).tolist()

        head_dim = self.cfg.text.ple_head_dim
        shard_bounds = []
        base = 0
        for arr, rows in self._ple_shards:
            shard_bounds.append((base, base + rows, arr))
            base += rows

        mixed = self.cfg.mixed_nvfp4
        out = np.empty((len(row_ids), head_dim), dtype=ml_dtypes.float8_e4m3fn if mixed else ml_dtypes.bfloat16)
        for i, rid in enumerate(row_ids):
            for lo, hi, arr in shard_bounds:
                if lo <= rid < hi:
                    out[i] = arr[rid - lo]
                    break
        shaped = out.reshape(len(token_ids), self.cfg.text.ple_embed_dim)
        if mixed:
            rows = torch.from_numpy(shaped.view(np.uint8)).to(self.device).view(torch.float8_e4m3fn)
            prefix = f"model.language_model.layers.{self.cfg.text.ple_layer_ids[0] - 1}.ple.ple_embedding."
            scale = float(self._ckpt.array(prefix + "ngram_embedding.weight_scale").item())
            return rows.half() * torch.tensor(scale, dtype=torch.float16, device=self.device)
        return _bf16_tensor(shaped, self.device).to(self.compute_dtype)

    @torch.no_grad()
    def encode_visual(self, patches: torch.Tensor, grid_thw: tuple[int, int, int]) -> torch.Tensor:
        """Run Qwen4MoeVisionModel on one image or video patch grid -> BF16 ``[N_merged, out_h]``."""
        vis = self.cfg.vision
        prefix = "model.visual."
        grid_t, grid_h, grid_w = grid_thw
        m = vis.spatial_merge_size
        side = vis.grid_side

        x = patches.to(device=self.device, dtype=self.compute_dtype)
        proj_w = self._w(prefix + "patch_embed.proj.weight").reshape(vis.hidden_size, vis.patch_width)
        proj_b = self._w(prefix + "patch_embed.proj.bias")
        hidden = F.linear(x.float(), proj_w.float(), proj_b.float()).to(self.compute_dtype)

        # Bilinear pos_embed interpolation + 2D axial RoPE per spatial grid.
        pos_w = self._w(prefix + "pos_embed.weight").float()
        idx_list, wt_list, h_coords, w_coords = [], [], [], []
        for _ in range(grid_t):
            for by in range(0, grid_h, m):
                for bx in range(0, grid_w, m):
                    for dy in range(m):
                        for dx in range(m):
                            y, x_c = by + dy, bx + dx
                            h_coords.append(y)
                            w_coords.append(x_c)
                            fy = 0.0 if grid_h == 1 else (side - 1) * y / (grid_h - 1)
                            fx = 0.0 if grid_w == 1 else (side - 1) * x_c / (grid_w - 1)
                            iy, ix = int(fy), int(fx)
                            ry, rx = fy - iy, fx - ix
                            ids4, wts4 = [], []
                            for k in range(4):
                                ny = min(iy + k // 2, side - 1)
                                nx = min(ix + k % 2, side - 1)
                                ids4.append(ny * side + nx)
                                wts4.append((ry if k // 2 else 1.0 - ry) * (rx if k % 2 else 1.0 - rx))
                            idx_list.append(ids4)
                            wt_list.append(wts4)

        idx_t = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        wt_t = torch.tensor(wt_list, dtype=torch.float32, device=self.device)
        pos_emb = (pos_w[idx_t] * wt_t.unsqueeze(-1)).sum(dim=1).to(self.compute_dtype)
        hidden = (hidden.float() + pos_emb.float()).to(self.compute_dtype)

        dim = vis.head_dim
        inv_freq = 1.0 / (vis.rope_theta ** (torch.arange(0, dim // 2, 2, dtype=torch.float32, device=self.device) / (dim // 2)))
        hc = torch.tensor(h_coords, dtype=torch.float32, device=self.device)[:, None] * inv_freq[None, :]
        wc = torch.tensor(w_coords, dtype=torch.float32, device=self.device)[:, None] * inv_freq[None, :]
        angles = torch.cat((hc, wc), dim=-1)
        phase = torch.cat((angles, angles), dim=-1)
        cos = phase.cos().unsqueeze(1)
        sin = phase.sin().unsqueeze(1)

        per_frame = grid_h * grid_w
        approx = "tanh" if vis.hidden_act != "gelu" else "none"
        for i in range(vis.depth):
            bp = f"{prefix}blocks.{i}."
            n1 = F.layer_norm(hidden.float(), (vis.hidden_size,), self._w(bp + "norm1.weight").float(), self._w(bp + "norm1.bias").float(), 1e-6).to(self.compute_dtype)
            qkv = F.linear(n1.float(), self._w(bp + "attn.qkv.weight").float(), self._w(bp + "attn.qkv.bias").float()).to(self.compute_dtype)
            qkv = qkv.reshape(-1, 3, vis.num_heads, dim)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)

            frame_outs = []
            for f in range(grid_t):
                sl = slice(f * per_frame, (f + 1) * per_frame)
                qf = q[sl].transpose(0, 1).float()
                kf = k[sl].transpose(0, 1).float()
                vf = v[sl].transpose(0, 1).float()
                scores = torch.matmul(qf, kf.transpose(-1, -2)) * (dim**-0.5)
                probs = F.softmax(scores, dim=-1)
                ao = torch.matmul(probs, vf).transpose(0, 1).reshape(per_frame, vis.hidden_size)
                frame_outs.append(ao.to(self.compute_dtype))
            attn_out = torch.cat(frame_outs, dim=0)
            proj = F.linear(attn_out.float(), self._w(bp + "attn.proj.weight").float(), self._w(bp + "attn.proj.bias").float())
            hidden = (hidden.float() + proj).to(self.compute_dtype)

            n2 = F.layer_norm(hidden.float(), (vis.hidden_size,), self._w(bp + "norm2.weight").float(), self._w(bp + "norm2.bias").float(), 1e-6).to(self.compute_dtype)
            fc1 = F.linear(n2.float(), self._w(bp + "mlp.linear_fc1.weight").float(), self._w(bp + "mlp.linear_fc1.bias").float())
            fc1 = F.gelu(fc1, approximate=approx).to(self.compute_dtype)
            fc2 = F.linear(fc1.float(), self._w(bp + "mlp.linear_fc2.weight").float(), self._w(bp + "mlp.linear_fc2.bias").float())
            hidden = (hidden.float() + fc2).to(self.compute_dtype)

        mn = F.layer_norm(hidden.float(), (vis.hidden_size,), self._w(prefix + "merger.norm.weight").float(), self._w(prefix + "merger.norm.bias").float(), 1e-6).to(self.compute_dtype)
        merged = mn.reshape(-1, vis.hidden_size * vis.merge_unit)
        m1 = F.linear(merged.float(), self._w(prefix + "merger.linear_fc1.weight").float(), self._w(prefix + "merger.linear_fc1.bias").float())
        m1 = F.gelu(m1, approximate="none").to(self.compute_dtype)
        m2 = F.linear(m1.float(), self._w(prefix + "merger.linear_fc2.weight").float(), self._w(prefix + "merger.linear_fc2.bias").float())
        return m2.to(self.compute_dtype)

    def _hyper_read(self, hyper: torch.Tensor, prefix: str, *, inject: bool):
        tc = self.cfg.text
        normed = _rmsnorm_zero_centered(
            hyper, self._w(prefix + ".hc_norm.weight"), tc.rms_norm_eps, group_size=tc.hidden_size
        )
        low = F.silu(F.linear(normed.float(), self._w(prefix + ".input_mix_weight_down.weight").float()) / tc.hc_count).to(self.compute_dtype)
        mix = torch.sigmoid(F.linear(low.float(), self._w(prefix + ".input_mix_weight_up.weight").float())).to(self.compute_dtype)
        mixed = (mix.unflatten(-1, (tc.hc_count, tc.hidden_size)).float() * normed.unflatten(-1, (tc.hc_count, tc.hidden_size)).float()).mean(dim=-2).to(self.compute_dtype)
        if not inject:
            return mixed, None
        inj = 2.0 * torch.sigmoid(F.linear(normed.float(), self._w(prefix + ".block_inject_weight.weight").float()) / tc.hc_count)
        return mixed, inj.to(self.compute_dtype)

    def _inject(self, hyper: torch.Tensor, block_out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        delta = (block_out.float().unsqueeze(-2) * weights.float().unsqueeze(-1)).flatten(-2)
        return (hyper.float() + delta).to(self.compute_dtype)

    @torch.no_grad()
    def forward_full(
        self,
        input_ids: list[int],
        positions: list[tuple[int, int, int]],
        media_mask: list[int] | None = None,
        media_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full sequence forward returning FP32 logits ``[T, vocab_size]``."""
        tc = self.cfg.text
        seq_len = len(input_ids)
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        emb_w = self._w("model.language_model.embed_tokens.weight")
        x = emb_w[ids_t]
        if media_mask is not None and media_features is not None:
            mask_t = torch.tensor(media_mask, dtype=torch.bool, device=self.device)
            x = x.clone()
            x[mask_t] = media_features.to(device=self.device, dtype=self.compute_dtype)
        hyper = x.repeat(1, tc.hc_count)
        cos, sin = compute_mrope_cos_sin(positions, tc.rope_theta, tc.mrope_section, self.device)

        for layer_idx in range(tc.num_hidden_layers):
            lp = f"model.language_model.layers.{layer_idx}"
            if layer_idx + 1 in tc.ple_layer_ids:
                pp = f"{lp}.ple."
                ple_emb = self._gather_ple_rows(input_ids)
                k = _rmsnorm_zero_centered(
                    F.linear(ple_emb.float(), self._w(pp + "key_proj.weight").float()).to(self.compute_dtype),
                    self._w(pp + "norm_key.weight"),
                    tc.rms_norm_eps,
                    group_size=tc.hidden_size,
                ).unflatten(-1, (tc.hc_count, tc.hidden_size))
                q = _rmsnorm_zero_centered(
                    hyper, self._w(pp + "norm_query.weight"), tc.rms_norm_eps, group_size=tc.hidden_size
                ).unflatten(-1, (tc.hc_count, tc.hidden_size))
                v = F.linear(ple_emb.float(), self._w(pp + "value_proj.weight").float()).to(self.compute_dtype)
                gate = (k.float() * q.float()).sum(dim=-1, keepdim=True) / math.sqrt(tc.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                shared = (torch.sigmoid(gate) * v.float().unsqueeze(-2)).to(self.compute_dtype).flatten(-2)
                norm_c = _rmsnorm_zero_centered(
                    shared, self._w(pp + "norm_conv.weight"), tc.rms_norm_eps, group_size=tc.hidden_size
                )
                cw = self._w(pp + "conv1d.weight").float()
                pad = (tc.ple_conv_kernel_size - 1) * tc.ngram_size
                conv = F.conv1d(
                    norm_c.float().T.unsqueeze(0),
                    cw,
                    padding=pad,
                    dilation=tc.ngram_size,
                    groups=tc.hc_hidden_size,
                )[:, :, :seq_len]
                conv = F.silu(conv).squeeze(0).T.to(self.compute_dtype)
                hyper = (hyper.float() + shared.float() + conv.float()).to(self.compute_dtype)

            mixed, inj = self._hyper_read(hyper, f"{lp}.attn_hyper_connection", inject=True)
            if tc.layer_types[layer_idx] == "linear_attention":
                ap = f"{lp}.linear_attn."
                qkv = F.linear(mixed.float(), self._w(ap + "in_proj_qkv.weight").float()).to(self.compute_dtype)
                cw = self._w(ap + "conv1d.weight").float()
                conv = F.conv1d(
                    qkv.float().T.unsqueeze(0),
                    cw,
                    padding=tc.linear_conv_kernel_dim - 1,
                    groups=tc.linear_conv_dim,
                )[:, :, :seq_len].squeeze(0).T.to(self.compute_dtype)
                conv = F.silu(conv.float()).to(self.compute_dtype)
                q_p, k_p, v_p = torch.split(conv, [tc.linear_key_dim, tc.linear_key_dim, tc.linear_value_dim], dim=-1)
                rep = tc.linear_num_value_heads // tc.linear_num_key_heads
                q_t = _l2norm(q_p.reshape(seq_len, tc.linear_num_key_heads, tc.linear_key_head_dim).float()).repeat_interleave(rep, dim=1) * (tc.linear_key_head_dim**-0.5)
                k_t = _l2norm(k_p.reshape(seq_len, tc.linear_num_key_heads, tc.linear_key_head_dim).float()).repeat_interleave(rep, dim=1)
                v_t = v_p.reshape(seq_len, tc.linear_num_value_heads, tc.linear_value_head_dim).float()
                beta = torch.sigmoid(F.linear(mixed.float(), self._w(ap + "in_proj_b.weight").float()))
                a_raw = F.linear(mixed.float(), self._w(ap + "in_proj_a.weight").float()) + self._w(ap + "dt_bias").float()
                decay = (-self._w(ap + "A_log").float().exp() * F.softplus(a_raw)).exp()
                state = torch.zeros(tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim, dtype=torch.float32, device=self.device)
                outs = []
                for t_idx in range(seq_len):
                    state = state * decay[t_idx, :, None, None]
                    prev = (state * k_t[t_idx, :, :, None]).sum(dim=1)
                    delta = (v_t[t_idx] - prev) * beta[t_idx, :, None]
                    state = state + k_t[t_idx, :, :, None] * delta[:, None, :]
                    outs.append((state * q_t[t_idx, :, :, None]).sum(dim=1))
                y = torch.stack(outs, dim=0).to(self.compute_dtype).float()
                y_norm = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + tc.rms_norm_eps) * self._w(ap + "norm.weight").float()
                z = F.linear(mixed.float(), self._w(ap + "in_proj_z.weight").float()).reshape(seq_len, tc.linear_num_value_heads, tc.linear_value_head_dim)
                z_act = torch.sigmoid(z) if tc.output_gate_type == "sigmoid" else F.silu(z)
                gated = (y_norm * z_act).to(self.compute_dtype).reshape(seq_len, tc.linear_value_dim)
                attn_out = F.linear(gated.float(), self._w(ap + "out_proj.weight").float()).to(self.compute_dtype)
            else:
                ap = f"{lp}.self_attn."
                q_proj = F.linear(mixed.float(), self._w(ap + "q_proj.weight").float()).to(self.compute_dtype)
                q_raw, gate = q_proj.reshape(seq_len, tc.num_attention_heads, tc.head_dim * 2).chunk(2, dim=-1)
                gate = gate.reshape(seq_len, tc.num_attention_heads * tc.head_dim)
                q_s = _apply_rotary(
                    _rmsnorm_zero_centered(q_raw, self._w(ap + "q_norm.weight"), tc.rms_norm_eps),
                    cos.unsqueeze(1),
                    sin.unsqueeze(1),
                )
                k_raw = F.linear(mixed.float(), self._w(ap + "k_proj.weight").float()).to(self.compute_dtype).reshape(seq_len, tc.num_key_value_heads, tc.head_dim)
                k_s = _apply_rotary(
                    _rmsnorm_zero_centered(k_raw, self._w(ap + "k_norm.weight"), tc.rms_norm_eps),
                    cos.unsqueeze(1),
                    sin.unsqueeze(1),
                )
                v_s = F.linear(mixed.float(), self._w(ap + "v_proj.weight").float()).to(self.compute_dtype).reshape(seq_len, tc.num_key_value_heads, tc.head_dim)

                # QSA indexer selection
                gs = tc.indexer_compress_ratio
                idx_qk = F.linear(mixed.float(), self._w(ap + "indexer.index_qk_proj.weight").float()).to(self.compute_dtype)
                iq_raw, ik_raw = idx_qk.split([tc.indexer_n_heads * tc.indexer_head_dim, tc.indexer_head_dim], dim=-1)
                iq = _apply_rotary(
                    _rmsnorm_zero_centered(iq_raw.reshape(seq_len, tc.indexer_n_heads, tc.indexer_head_dim), self._w(ap + "indexer.q_layernorm.weight"), tc.rms_norm_eps),
                    cos.unsqueeze(1),
                    sin.unsqueeze(1),
                )
                num_complete = seq_len // gs
                mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=self.device)
                if num_complete > 0:
                    pooled = ik_raw[: num_complete * gs].reshape(num_complete, gs, tc.indexer_head_dim).float().mean(dim=1).to(self.compute_dtype)
                    bk = _apply_rotary(
                        _rmsnorm_zero_centered(pooled, self._w(ap + "indexer.k_layernorm.weight"), tc.rms_norm_eps).unsqueeze(1),
                        cos[0 : num_complete * gs : gs].unsqueeze(1),
                        sin[0 : num_complete * gs : gs].unsqueeze(1),
                    ).squeeze(1)
                    scores = torch.matmul(iq.float(), bk.float().T.unsqueeze(0)).relu().sum(dim=1) / math.sqrt(tc.indexer_head_dim)
                    block_budget = tc.indexer_budget // gs
                    for qi in range(seq_len):
                        vis_g = (qi + 1) // gs
                        if vis_g > 0:
                            if vis_g <= block_budget:
                                mask[qi, : vis_g * gs] = True
                            else:
                                top_g = torch.topk(scores[qi, :vis_g], block_budget).indices
                                for g_id in top_g.tolist():
                                    mask[qi, g_id * gs : (g_id + 1) * gs] = True
                        tail_start = vis_g * gs
                        if tail_start <= qi:
                            mask[qi, tail_start : qi + 1] = True
                else:
                    for qi in range(seq_len):
                        mask[qi, : qi + 1] = True

                rep = tc.num_attention_heads // tc.num_key_value_heads
                k_rep = k_s.repeat_interleave(rep, dim=1).transpose(0, 1).float()
                v_rep = v_s.repeat_interleave(rep, dim=1).transpose(0, 1).float()
                q_h = q_s.transpose(0, 1).float()
                att_logits = torch.matmul(q_h, k_rep.transpose(-1, -2)) * (tc.head_dim**-0.5)
                att_logits = att_logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
                att_probs = F.softmax(att_logits, dim=-1)
                ctx = torch.matmul(att_probs, v_rep).transpose(0, 1).reshape(seq_len, tc.num_attention_heads * tc.head_dim)
                gated = (ctx * torch.sigmoid(gate.float())).to(self.compute_dtype)
                attn_out = F.linear(gated.float(), self._w(ap + "o_proj.weight").float()).to(self.compute_dtype)

            hyper = self._inject(hyper, attn_out, inj)

            # Sparse MoE + shared expert (reads only hit experts from safetensors mmap).
            mlp_in, mlp_inj = self._hyper_read(hyper, f"{lp}.mlp_hyper_connection", inject=True)
            mp = f"{lp}.mlp."
            router_logits = F.linear(mlp_in.float(), self._w(mp + "gate.weight").float())
            router_probs = F.softmax(router_logits, dim=-1)
            top_vals, top_ids = torch.topk(router_probs, tc.num_experts_per_tok, dim=-1)
            if tc.norm_topk_prob:
                top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
            top_vals = top_vals.to(self.compute_dtype)

            routed_out = torch.zeros_like(mlp_in, dtype=torch.float32)
            if not self.cfg.mixed_nvfp4:
                gu_mmap = self._ckpt.array(mp + "experts.gate_up_proj")
                dn_mmap = self._ckpt.array(mp + "experts.down_proj")
            unique_ids = sorted(set(top_ids.reshape(-1).tolist()))
            for eid in unique_ids:
                hits = (top_ids == eid).nonzero(as_tuple=False)
                t_idx = hits[:, 0]
                k_idx = hits[:, 1]
                tok_x = mlp_in[t_idx].float()
                if self.cfg.mixed_nvfp4:
                    prefix = mp + f"experts.{eid}."
                    gate = self._mixed_projection(tok_x, prefix + "gate_proj.")
                    up = self._mixed_projection(tok_x, prefix + "up_proj.")
                    act = F.silu(gate.float()).half() * up
                    e_out = self._mixed_projection(act, prefix + "down_proj.").float()
                else:
                    gu_w = _bf16_tensor(gu_mmap[eid], self.device).to(self.compute_dtype).float()
                    dn_w = _bf16_tensor(dn_mmap[eid], self.device).to(self.compute_dtype).float()
                    g_val, u_val = F.linear(tok_x, gu_w).chunk(2, dim=-1)
                    act = (F.silu(g_val) * u_val).to(self.compute_dtype).float()
                    e_out = F.linear(act, dn_w).to(self.compute_dtype).float()
                routed_out.index_add_(0, t_idx, e_out * top_vals[t_idx, k_idx, None].float())

            sh_up = F.linear(mlp_in.float(), self._w(mp + "shared_expert.up_proj.weight").float())
            sh_gate = F.silu(F.linear(mlp_in.float(), self._w(mp + "shared_expert.gate_proj.weight").float()))
            sh_out = F.linear((sh_gate * sh_up).to(self.compute_dtype).float(), self._w(mp + "shared_expert.down_proj.weight").float())
            sh_scale = torch.sigmoid(F.linear(mlp_in.float(), self._w(mp + "shared_expert_gate.weight").float()))
            mlp_out = (routed_out + sh_out * sh_scale).to(self.compute_dtype)
            hyper = self._inject(hyper, mlp_out, mlp_inj)

        final_h, _ = self._hyper_read(hyper, "model.language_model.hyper_connection_mixer", inject=False)
        head_key = (
            "model.language_model.embed_tokens.weight"
            if tc.tie_word_embeddings
            else "lm_head.weight"
        )
        return F.linear(final_h.float(), self._w(head_key).float())

    @torch.no_grad()
    def greedy_generate(
        self,
        prompt_ids: list[int],
        positions: list[tuple[int, int, int]],
        next_pos: int,
        *,
        max_new_tokens: int,
        media_mask: list[int] | None = None,
        media_features: torch.Tensor | None = None,
        sample_vocab_size: int | None = None,
    ) -> list[int]:
        """Autoregressive greedy generation matching the native decoder contract."""
        ids = list(prompt_ids)
        pos = list(positions)
        mask = list(media_mask) if media_mask is not None else None
        eos_set = set(self.cfg.eos_token_ids)
        generated: list[int] = []
        for step in range(max_new_tokens):
            logits = self.forward_full(ids, pos, mask, media_features)
            row = logits[-1, :sample_vocab_size] if sample_vocab_size is not None else logits[-1]
            next_id = int(torch.argmax(row).item())
            generated.append(next_id)
            if next_id in eos_set or step + 1 == max_new_tokens:
                break
            ids.append(next_id)
            p = next_pos + step
            pos.append((p, p, p))
            if mask is not None:
                mask.append(0)
        return generated
