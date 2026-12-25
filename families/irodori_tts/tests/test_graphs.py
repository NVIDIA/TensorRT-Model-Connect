# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic TensorRT graph parity tests for Irodori-TTS v5 Small (FP32)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

from .. import config as cfg_mod
from .. import graphs as graphs_mod


class _DictReader:
    """In-memory CheckpointReader stub backed by a dict of NumPy arrays."""

    def __init__(self, tensors: dict[str, np.ndarray]) -> None:
        self._tensors = tensors

    def has(self, key: str) -> bool:
        return key in self._tensors

    def get_f32(self, key: str) -> np.ndarray:
        return np.ascontiguousarray(self._tensors[key], dtype=np.float32)

    def get_i8(self, key: str) -> np.ndarray:
        return np.ascontiguousarray(self._tensors[key], dtype=np.int8)


def _run_trt_engine(plan: bytes, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    buffers: dict[str, torch.Tensor] = {}
    outputs: list[str] = []
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = np.ascontiguousarray(inputs[name])
            context.set_input_shape(name, tuple(arr.shape))
            t = torch.from_numpy(arr).cuda()
            buffers[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))
        else:
            outputs.append(name)

    dtype_map = {
        trt.float32: torch.float32,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
    }
    for name in outputs:
        shape = tuple(context.get_tensor_shape(name))
        t = torch.empty(shape, dtype=dtype_map[engine.get_tensor_dtype(name)], device="cuda")
        buffers[name] = t
        context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()
    return {name: buffers[name].detach().cpu().numpy() for name in outputs}


def _tiny_configs() -> tuple[cfg_mod.IrodoriModelConfig, cfg_mod.ModernBertBackboneConfig]:
    mcfg = cfg_mod.IrodoriModelConfig(
        flow_parameterization="rf_velocity",
        latent_dim=8,
        model_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2.0,
        text_vocab_size=16,
        text_special_tokens=("<whisper>", "</whisper>"),
        text_add_bos=True,
        pretrained_projector_hidden_ratio=1.0,
        text_dim=32,
        caption_dim=32,
        speaker_dim=32,
        timestep_embed_dim=16,
        adaln_rank=8,
        norm_eps=1e-5,
        use_duration_predictor=True,
        duration_hidden_dim=32,
        duration_layers=1,
        max_text_len=16,
        max_voice_len=16,
        max_style_len=16,
        max_clip_frames=64,
        min_frames=8,
    )
    bcfg = cfg_mod.ModernBertBackboneConfig(
        vocab_size=18,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        norm_eps=1e-5,
        local_attention=4,
        layer_types=("full_attention", "sliding_attention"),
        full_rope_theta=160000.0,
        sliding_rope_theta=10000.0,
        bos_token_id=1,
        pad_token_id=3,
    )
    return mcfg, bcfg


def _make_synthetic_weights(
    mcfg: cfg_mod.IrodoriModelConfig,
    bcfg: cfg_mod.ModernBertBackboneConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    def w(*shape: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def ones(*shape: int) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    tensors: dict[str, np.ndarray] = {}
    d = bcfg.hidden_size
    inter = bcfg.intermediate_size
    for prefix in ("pretrained_text_backbone.backbone", "pretrained_caption_backbone.backbone"):
        tensors[f"{prefix}.embeddings.tok_embeddings.weight"] = w(bcfg.vocab_size, d)
        tensors[f"{prefix}.embeddings.norm.weight"] = ones(d)
        for idx in range(bcfg.num_hidden_layers):
            lp = f"{prefix}.layers.{idx}"
            if idx > 0:
                tensors[f"{lp}.attn_norm.weight"] = ones(d)
            tensors[f"{lp}.attn.Wqkv.weight"] = w(3 * d, d)
            tensors[f"{lp}.attn.Wo.weight"] = w(d, d)
            tensors[f"{lp}.mlp_norm.weight"] = ones(d)
            tensors[f"{lp}.mlp.Wi.weight"] = w(2 * inter, d)
            tensors[f"{lp}.mlp.Wo.weight"] = w(d, inter)
        tensors[f"{prefix}.final_norm.weight"] = ones(d)

    for proj, norm, out_dim in (
        ("text_encoder", "text_norm", mcfg.text_dim),
        ("caption_encoder", "caption_norm", mcfg.caption_dim),
        ("style_encoder", "style_norm", mcfg.caption_dim),
    ):
        res_h = int(d * mcfg.pretrained_projector_hidden_ratio)
        tensors[f"{proj}.projector.weight"] = w(out_dim, d)
        tensors[f"{proj}.projector.bias"] = w(out_dim)
        tensors[f"{proj}.residual_norm.weight"] = ones(d)
        tensors[f"{proj}.residual_up.weight"] = w(res_h, d)
        tensors[f"{proj}.residual_up.bias"] = w(res_h)
        tensors[f"{proj}.residual_down.weight"] = w(out_dim, res_h)
        tensors[f"{proj}.residual_down.bias"] = w(out_dim)
        tensors[f"{norm}.weight"] = ones(out_dim)

    dp = "duration_predictor"
    dh = mcfg.duration_hidden_dim
    dmlp = dh
    tensors[f"{dp}.bracket_codes"] = np.zeros((mcfg.vocab_size_resolved,), dtype=np.int8)
    tensors[f"{dp}.null_speaker"] = w(mcfg.speaker_dim)
    tensors[f"{dp}.token_input_proj.weight"] = w(dh, mcfg.text_dim)
    tensors[f"{dp}.token_input_proj.bias"] = w(dh)
    for idx in range(mcfg.duration_layers):
        bp = f"{dp}.token_blocks.{idx}"
        tensors[f"{bp}.norm.weight"] = ones(dh)
        tensors[f"{bp}.modulation.weight"] = w(3 * dh, mcfg.speaker_dim)
        tensors[f"{bp}.modulation.bias"] = w(3 * dh)
        tensors[f"{bp}.voice_modulation.weight"] = w(3 * dh, mcfg.caption_dim)
        tensors[f"{bp}.style_modulation.weight"] = w(3 * dh, mcfg.caption_dim)
        tensors[f"{bp}.mlp.w1.weight"] = w(dmlp, dh)
        tensors[f"{bp}.mlp.w2.weight"] = w(dh, dmlp)
        tensors[f"{bp}.mlp.w3.weight"] = w(dmlp, dh)
    tensors[f"{dp}.token_out_norm.weight"] = ones(dh)
    tensors[f"{dp}.token_out_proj.weight"] = w(1, dh)
    tensors[f"{dp}.token_out_proj.bias"] = w(1)
    tensors[f"{dp}.unit_out_norm.weight"] = ones(dh)
    tensors[f"{dp}.unit_out_proj.weight"] = w(1, dh)
    tensors[f"{dp}.unit_out_proj.bias"] = w(1)
    tensors[f"{dp}.scope_rate_norm.weight"] = ones(dh)
    tensors[f"{dp}.scope_rate_out_proj.weight"] = w(1, dh)
    tensors[f"{dp}.scope_rate_out_proj.bias"] = w(1)

    md = mcfg.model_dim
    hd = mcfg.head_dim
    mmlp = mcfg.mlp_hidden_dim
    r = mcfg.adaln_rank
    tensors["cond_module.0.weight"] = w(md, mcfg.timestep_embed_dim)
    tensors["cond_module.2.weight"] = w(md, md)
    tensors["cond_module.4.weight"] = w(3 * md, md)
    tensors["in_proj.weight"] = w(md, mcfg.latent_dim)
    tensors["in_proj.bias"] = w(md)
    tensors["out_norm.weight"] = ones(md)
    tensors["out_proj.weight"] = w(mcfg.latent_dim, md)
    tensors["out_proj.bias"] = w(mcfg.latent_dim)
    for idx in range(mcfg.num_layers):
        bp = f"blocks.{idx}"
        ap = f"{bp}.attention"
        for adaln in ("attention_adaln", "mlp_adaln"):
            for kind in ("shift", "scale", "gate"):
                tensors[f"{bp}.{adaln}.{kind}_down.weight"] = w(r, md)
                tensors[f"{bp}.{adaln}.{kind}_up.weight"] = w(md, r)
                bias_scale = 1.2 if kind == "gate" else 0.08
                tensors[f"{bp}.{adaln}.{kind}_up.bias"] = w(md, scale=bias_scale)
        tensors[f"{ap}.wq.weight"] = w(md, md)
        tensors[f"{ap}.wk.weight"] = w(md, md)
        tensors[f"{ap}.wv.weight"] = w(md, md)
        tensors[f"{ap}.wo.weight"] = w(md, md)
        tensors[f"{ap}.gate.weight"] = w(md, md)
        tensors[f"{ap}.q_norm.weight"] = ones(mcfg.num_heads, hd)
        tensors[f"{ap}.k_norm.weight"] = ones(mcfg.num_heads, hd)
        for cond, cdim in (
            ("text", mcfg.text_dim),
            ("voice", mcfg.caption_dim),
            ("style", mcfg.caption_dim),
        ):
            tensors[f"{ap}.wk_{cond}.weight"] = w(md, cdim)
            tensors[f"{ap}.wv_{cond}.weight"] = w(md, cdim)
        tensors[f"{bp}.mlp.w1.weight"] = w(mmlp, md)
        tensors[f"{bp}.mlp.w2.weight"] = w(md, mmlp)
        tensors[f"{bp}.mlp.w3.weight"] = w(mmlp, md)
    return tensors


def _make_synthetic_dacvae(
    rng: np.random.Generator,
) -> tuple[cfg_mod.DacvaeCodecConfig, dict[str, np.ndarray]]:
    cfg = cfg_mod.DacvaeCodecConfig(
        codebook_dim=8,
        latent_dim=16,
        decoder_dim=32,
        decoder_rates=(4, 2),
        encoder_rates=(2, 4),
        sample_rate=48000,
    )

    def w(*shape: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights: dict[str, np.ndarray] = {
        "out_proj.weight": w(cfg.latent_dim, cfg.codebook_dim, 1),
        "out_proj.bias": w(cfg.latent_dim),
        "model.0.weight": w(cfg.decoder_dim, cfg.latent_dim, 7),
        "model.0.bias": w(cfg.decoder_dim),
    }
    ch = cfg.decoder_dim
    for stage_idx, stride in enumerate(cfg.decoder_rates, start=1):
        out_ch = ch // 2
        weights[f"stage.{stage_idx}.snake.alpha"] = np.full((1, ch, 1), 1.2, dtype=np.float32)
        weights[f"stage.{stage_idx}.up.weight"] = w(ch, out_ch, 2 * stride)
        weights[f"stage.{stage_idx}.up.bias"] = w(out_ch)
        for ru_idx in (4, 5, 8):
            weights[f"stage.{stage_idx}.ru.{ru_idx}.snake0.alpha"] = np.full(
                (1, out_ch, 1), 0.9, dtype=np.float32
            )
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.weight"] = w(out_ch, out_ch, 7)
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.bias"] = w(out_ch)
            weights[f"stage.{stage_idx}.ru.{ru_idx}.snake2.alpha"] = np.full(
                (1, out_ch, 1), 1.1, dtype=np.float32
            )
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.weight"] = w(out_ch, out_ch, 1)
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.bias"] = w(out_ch)
        ch = out_ch
    weights["head.snake.alpha"] = np.full((1, ch, 1), 1.0, dtype=np.float32)
    weights["head.conv.weight"] = w(1, ch, 7)
    weights["head.conv.bias"] = w(1)
    return cfg, weights


def _reference_modernbert_backbone(
    tensors: dict[str, np.ndarray],
    bcfg: cfg_mod.ModernBertBackboneConfig,
    prefix: str,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    *,
    apply_has_valid: bool = True,
    return_unmasked: bool = False,
):
    """Pure-PyTorch oracle for ModernBERT (including sliding window)."""
    import torch
    import torch.nn.functional as F

    def _ln(x: torch.Tensor, w: np.ndarray, eps: float) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + eps) * torch.from_numpy(w)

    ids = torch.from_numpy(input_ids.astype(np.int64))
    mask = torch.from_numpy(attention_mask.astype(np.bool_))
    seq = ids.shape[1]
    x = F.embedding(ids, torch.from_numpy(tensors[f"{prefix}.embeddings.tok_embeddings.weight"]))
    x = _ln(x, tensors[f"{prefix}.embeddings.norm.weight"], bcfg.norm_eps)

    heads = bcfg.num_attention_heads
    hd = bcfg.head_dim
    pos = torch.arange(seq, dtype=torch.float32)
    half = hd // 2

    for idx, layer_type in enumerate(bcfg.layer_types):
        lp = f"{prefix}.layers.{idx}"
        h = x if idx == 0 else _ln(x, tensors[f"{lp}.attn_norm.weight"], bcfg.norm_eps)
        qkv = F.linear(h, torch.from_numpy(tensors[f"{lp}.attn.Wqkv.weight"])).reshape(
            1, seq, 3, heads, hd
        )
        q, k, v = (
            qkv[:, :, 0].transpose(1, 2),
            qkv[:, :, 1].transpose(1, 2),
            qkv[:, :, 2].transpose(1, 2),
        )

        is_sliding = layer_type in ("sliding_attention", "local_attention")
        theta = bcfg.sliding_rope_theta if is_sliding else bcfg.full_rope_theta
        inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        angles = pos[:, None] * inv[None, :]
        cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1)[None, None, :, :]
        sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1)[None, None, :, :]

        def _rot(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([-t[..., half:], t[..., :half]], dim=-1)

        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        key_valid = mask[:, None, None, :]
        if is_sliding:
            dist = (torch.arange(seq)[:, None] - torch.arange(seq)[None, :]).abs()
            allowed = key_valid & (dist <= (bcfg.local_attention // 2))[None, None, :, :]
        else:
            allowed = key_valid
        scores = scores.masked_fill(~allowed, -1e9)
        probs = torch.softmax(scores, dim=-1)
        if apply_has_valid:
            has_valid = allowed.any(dim=-1, keepdim=True).float()
            probs = probs * has_valid
        attn = torch.matmul(probs, v).transpose(1, 2).reshape(1, seq, -1)
        x = x + F.linear(attn, torch.from_numpy(tensors[f"{lp}.attn.Wo.weight"]))

        hm = _ln(x, tensors[f"{lp}.mlp_norm.weight"], bcfg.norm_eps)
        wi = F.linear(hm, torch.from_numpy(tensors[f"{lp}.mlp.Wi.weight"]))
        a, b = wi.chunk(2, dim=-1)
        mlp = F.linear(F.gelu(a) * b, torch.from_numpy(tensors[f"{lp}.mlp.Wo.weight"]))
        x = x + mlp

    x = _ln(x, tensors[f"{prefix}.final_norm.weight"], bcfg.norm_eps)
    m3 = mask[:, :, None].float()
    if return_unmasked:
        return x, m3
    return x * m3, m3


def _reference_condition_head(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    proj_prefix: str,
    norm_prefix: str,
    x,
    m3,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    def _rms(t: torch.Tensor, w: np.ndarray, eps: float) -> torch.Tensor:
        return t * torch.rsqrt((t * t).mean(dim=-1, keepdim=True) + eps) * torch.from_numpy(w)

    proj = F.linear(
        x,
        torch.from_numpy(tensors[f"{proj_prefix}.projector.weight"]),
        torch.from_numpy(tensors[f"{proj_prefix}.projector.bias"]),
    )
    res_h = _rms(x, tensors[f"{proj_prefix}.residual_norm.weight"], mcfg.norm_eps)
    res_h = F.silu(
        F.linear(
            res_h,
            torch.from_numpy(tensors[f"{proj_prefix}.residual_up.weight"]),
            torch.from_numpy(tensors[f"{proj_prefix}.residual_up.bias"]),
        )
    )
    res = F.linear(
        res_h,
        torch.from_numpy(tensors[f"{proj_prefix}.residual_down.weight"]),
        torch.from_numpy(tensors[f"{proj_prefix}.residual_down.bias"]),
    )
    out = _rms((proj + res) * m3, tensors[f"{norm_prefix}.weight"], mcfg.norm_eps)
    return out.numpy().astype(np.float32)


def _reference_text_encoder(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    bcfg: cfg_mod.ModernBertBackboneConfig,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Pure-PyTorch oracle for ModernBERT (including sliding window) + condition projector."""
    x, m3 = _reference_modernbert_backbone(
        tensors, bcfg, "pretrained_text_backbone.backbone", input_ids, attention_mask
    )
    return _reference_condition_head(tensors, mcfg, "text_encoder", "text_norm", x, m3)


def _reference_caption_encoder(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    bcfg: cfg_mod.ModernBertBackboneConfig,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-PyTorch oracle for ModernBERT caption backbone + voice & style projector heads."""
    x, m3 = _reference_modernbert_backbone(
        tensors, bcfg, "pretrained_caption_backbone.backbone", input_ids, attention_mask
    )
    voice = _reference_condition_head(tensors, mcfg, "caption_encoder", "caption_norm", x, m3)
    style = _reference_condition_head(tensors, mcfg, "style_encoder", "style_norm", x, m3)
    return voice, style


def _reference_duration_predictor(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    text_states: np.ndarray,
    voice_vec: np.ndarray,
    style_vec: np.ndarray,
    *,
    apply_cond_silu: bool = True,
    apply_gate_tanh: bool = True,
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    def _rms(x: torch.Tensor, w: np.ndarray) -> torch.Tensor:
        return (
            x
            * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + mcfg.norm_eps)
            * torch.from_numpy(w)
        )

    dp = "duration_predictor"
    x = F.linear(
        torch.from_numpy(text_states),
        torch.from_numpy(tensors[f"{dp}.token_input_proj.weight"]),
        torch.from_numpy(tensors[f"{dp}.token_input_proj.bias"]),
    )
    sp = torch.from_numpy(tensors[f"{dp}.null_speaker"]).unsqueeze(0)
    vv = torch.from_numpy(voice_vec)
    sv = torch.from_numpy(style_vec)
    if apply_cond_silu:
        sp = F.silu(sp)
        vv = F.silu(vv)
        sv = F.silu(sv)
    for idx in range(mcfg.duration_layers):
        bp = f"{dp}.token_blocks.{idx}"
        mod = (
            F.linear(
                sp,
                torch.from_numpy(tensors[f"{bp}.modulation.weight"]),
                torch.from_numpy(tensors[f"{bp}.modulation.bias"]),
            )
            + F.linear(vv, torch.from_numpy(tensors[f"{bp}.voice_modulation.weight"]))
            + F.linear(sv, torch.from_numpy(tensors[f"{bp}.style_modulation.weight"]))
        )
        shift, scale, gate = mod.chunk(3, dim=-1)
        h = _rms(x, tensors[f"{bp}.norm.weight"]) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        w1 = F.linear(h, torch.from_numpy(tensors[f"{bp}.mlp.w1.weight"]))
        w3 = F.linear(h, torch.from_numpy(tensors[f"{bp}.mlp.w3.weight"]))
        mlp = F.linear(F.silu(w1) * w3, torch.from_numpy(tensors[f"{bp}.mlp.w2.weight"]))
        eff_gate = torch.tanh(gate) if apply_gate_tanh else gate
        x = x + eff_gate[:, None, :] * mlp
    tok_h = _rms(x, tensors[f"{dp}.token_out_norm.weight"])
    tok_logits = F.linear(
        tok_h,
        torch.from_numpy(tensors[f"{dp}.token_out_proj.weight"]),
        torch.from_numpy(tensors[f"{dp}.token_out_proj.bias"]),
    ).squeeze(-1)
    sc_h = _rms(x, tensors[f"{dp}.scope_rate_norm.weight"])
    sc_alpha = F.linear(
        sc_h,
        torch.from_numpy(tensors[f"{dp}.scope_rate_out_proj.weight"]),
        torch.from_numpy(tensors[f"{dp}.scope_rate_out_proj.bias"]),
    ).squeeze(-1)
    return {
        "hidden": x.numpy().astype(np.float32),
        "token_logits": tok_logits.numpy().astype(np.float32),
        "scope_alpha": sc_alpha.numpy().astype(np.float32),
    }


def _reference_context_proj(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    text_states: np.ndarray,
    voice_states: np.ndarray,
    style_states: np.ndarray,
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    out: dict[str, np.ndarray] = {}
    for cond, arr in (
        ("text", text_states),
        ("voice", voice_states),
        ("style", style_states),
    ):
        x = torch.from_numpy(arr)
        ks, vs = [], []
        for idx in range(mcfg.num_layers):
            ap = f"blocks.{idx}.attention"
            k = F.linear(x, torch.from_numpy(tensors[f"{ap}.wk_{cond}.weight"]))
            v = F.linear(x, torch.from_numpy(tensors[f"{ap}.wv_{cond}.weight"]))
            k = k.reshape(1, -1, mcfg.num_heads, mcfg.head_dim).transpose(1, 2)
            v = v.reshape(1, -1, mcfg.num_heads, mcfg.head_dim).transpose(1, 2)
            kw = torch.from_numpy(tensors[f"{ap}.k_norm.weight"])[None, :, None, :]
            k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + mcfg.norm_eps) * kw
            ks.append(k[0])
            vs.append(v[0])
        out[f"{cond}_k"] = torch.stack(ks, dim=0).numpy().astype(np.float32)
        out[f"{cond}_v"] = torch.stack(vs, dim=0).numpy().astype(np.float32)
    return out


def _reference_dit(
    tensors: dict[str, np.ndarray],
    mcfg: cfg_mod.IrodoriModelConfig,
    x_t: np.ndarray,
    t: np.ndarray,
    ctx_k: np.ndarray,
    ctx_v: np.ndarray,
    attn_mask: np.ndarray,
    *,
    timestep_scale: float = 1000.0,
    half_rope: bool = True,
    apply_gate_tanh: bool = True,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    def _rms(x: torch.Tensor, w: np.ndarray) -> torch.Tensor:
        return (
            x
            * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + mcfg.norm_eps)
            * torch.from_numpy(w)
        )

    xt = torch.from_numpy(x_t)
    tv = torch.from_numpy(t)
    ck = torch.from_numpy(ctx_k)
    cv = torch.from_numpy(ctx_v)
    am = torch.from_numpy(attn_mask)
    B, T, _ = xt.shape
    half_t = mcfg.timestep_embed_dim // 2
    freqs = (
        timestep_scale
        * torch.exp(-math.log(10000.0) * torch.arange(half_t, dtype=torch.float64) / half_t)
    ).float()
    args = tv[:, None] * freqs[None, :]
    t_emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    c = F.silu(F.linear(t_emb, torch.from_numpy(tensors["cond_module.0.weight"])))
    c = F.silu(F.linear(c, torch.from_numpy(tensors["cond_module.2.weight"])))
    base_mod = F.linear(c, torch.from_numpy(tensors["cond_module.4.weight"]))
    base_shift, base_scale, base_gate = base_mod.chunk(3, dim=-1)

    x = F.linear(
        xt,
        torch.from_numpy(tensors["in_proj.weight"]),
        torch.from_numpy(tensors["in_proj.bias"]),
    )
    hd = mcfg.head_dim
    half_heads = mcfg.num_heads // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    angles = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    cos = torch.cos(angles).float()[None, None, :, :]
    sin = torch.sin(angles).float()[None, None, :, :]

    def _apply_rope(z: torch.Tensor) -> torch.Tensor:
        target = z[:, :half_heads, :, :] if half_rope else z
        e = target[..., 0::2]
        o = target[..., 1::2]
        re = e * cos - o * sin
        ro = e * sin + o * cos
        rotated = torch.stack([re, ro], dim=-1).reshape(target.shape)
        if not half_rope:
            return rotated
        return torch.cat([rotated, z[:, half_heads:, :, :]], dim=1)

    def _adaln(bp: str, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = []
        for kind, base in (("shift", base_shift), ("scale", base_scale), ("gate", base_gate)):
            d = F.linear(F.silu(base), torch.from_numpy(tensors[f"{bp}.{name}.{kind}_down.weight"]))
            u = F.linear(
                d,
                torch.from_numpy(tensors[f"{bp}.{name}.{kind}_up.weight"]),
                torch.from_numpy(tensors[f"{bp}.{name}.{kind}_up.bias"]),
            )
            out.append(base + u)
        gate_out = torch.tanh(out[2]) if apply_gate_tanh else out[2]
        return out[0], out[1], gate_out

    for idx in range(mcfg.num_layers):
        bp = f"blocks.{idx}"
        ap = f"{bp}.attention"
        a_shift, a_scale, a_gate = _adaln(bp, "attention_adaln")
        h = (
            x
            * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + mcfg.norm_eps)
            * (1.0 + a_scale[:, None, :])
            + a_shift[:, None, :]
        )
        q = (
            F.linear(h, torch.from_numpy(tensors[f"{ap}.wq.weight"]))
            .reshape(B, T, mcfg.num_heads, hd)
            .transpose(1, 2)
        )
        k = (
            F.linear(h, torch.from_numpy(tensors[f"{ap}.wk.weight"]))
            .reshape(B, T, mcfg.num_heads, hd)
            .transpose(1, 2)
        )
        v = (
            F.linear(h, torch.from_numpy(tensors[f"{ap}.wv.weight"]))
            .reshape(B, T, mcfg.num_heads, hd)
            .transpose(1, 2)
        )
        qw = torch.from_numpy(tensors[f"{ap}.q_norm.weight"])[None, :, None, :]
        kw = torch.from_numpy(tensors[f"{ap}.k_norm.weight"])[None, :, None, :]
        q = _apply_rope(q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + mcfg.norm_eps) * qw)
        k = _apply_rope(k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + mcfg.norm_eps) * kw)
        k_all = torch.cat([k, ck[idx]], dim=2)
        v_all = torch.cat([v, cv[idx]], dim=2)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(hd) + am
        attn = torch.matmul(torch.softmax(scores, dim=-1), v_all).transpose(1, 2).reshape(B, T, -1)
        gate_attn = torch.sigmoid(F.linear(h, torch.from_numpy(tensors[f"{ap}.gate.weight"])))
        x = x + a_gate[:, None, :] * F.linear(
            attn * gate_attn, torch.from_numpy(tensors[f"{ap}.wo.weight"])
        )

        m_shift, m_scale, m_gate = _adaln(bp, "mlp_adaln")
        hm = (
            x
            * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + mcfg.norm_eps)
            * (1.0 + m_scale[:, None, :])
            + m_shift[:, None, :]
        )
        w1 = F.linear(hm, torch.from_numpy(tensors[f"{bp}.mlp.w1.weight"]))
        w3 = F.linear(hm, torch.from_numpy(tensors[f"{bp}.mlp.w3.weight"]))
        mlp = F.linear(F.silu(w1) * w3, torch.from_numpy(tensors[f"{bp}.mlp.w2.weight"]))
        x = x + m_gate[:, None, :] * mlp

    x = _rms(x, tensors["out_norm.weight"])
    vel = F.linear(
        x,
        torch.from_numpy(tensors["out_proj.weight"]),
        torch.from_numpy(tensors["out_proj.bias"]),
    )
    return vel.numpy().astype(np.float32)


def _reference_dacvae(
    codec_cfg: cfg_mod.DacvaeCodecConfig,
    weights: dict[str, np.ndarray],
    latents: np.ndarray,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    def _snake(x: torch.Tensor, alpha: np.ndarray) -> torch.Tensor:
        a = torch.from_numpy(alpha)
        s = torch.sin(a * x)
        return x + (s * s) / (a + 1e-9)

    x = torch.from_numpy(latents)
    x = F.conv1d(
        x, torch.from_numpy(weights["out_proj.weight"]), torch.from_numpy(weights["out_proj.bias"])
    )
    x = F.conv1d(
        x,
        torch.from_numpy(weights["model.0.weight"]),
        torch.from_numpy(weights["model.0.bias"]),
        padding=3,
    )
    for stage_idx, stride in enumerate(codec_cfg.decoder_rates, start=1):
        x = _snake(x, weights[f"stage.{stage_idx}.snake.alpha"])
        x = F.conv_transpose1d(
            x,
            torch.from_numpy(weights[f"stage.{stage_idx}.up.weight"]),
            torch.from_numpy(weights[f"stage.{stage_idx}.up.bias"]),
            stride=stride,
            padding=(stride + 1) // 2,
        )
        for ru_idx, dilation in ((4, 1), (5, 3), (8, 9)):
            y = _snake(x, weights[f"stage.{stage_idx}.ru.{ru_idx}.snake0.alpha"])
            y = F.conv1d(
                y,
                torch.from_numpy(weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.weight"]),
                torch.from_numpy(weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.bias"]),
                padding=3 * dilation,
                dilation=dilation,
            )
            y = _snake(y, weights[f"stage.{stage_idx}.ru.{ru_idx}.snake2.alpha"])
            y = F.conv1d(
                y,
                torch.from_numpy(weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.weight"]),
                torch.from_numpy(weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.bias"]),
            )
            x = x + y
    x = _snake(x, weights["head.snake.alpha"])
    x = F.conv1d(
        x,
        torch.from_numpy(weights["head.conv.weight"]),
        torch.from_numpy(weights["head.conv.bias"]),
        padding=3,
    )
    return torch.tanh(x).numpy().astype(np.float32)


def test_synthetic_checkpoint_header_validation(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    from ..weights import CheckpointReader

    rng = np.random.default_rng(77)
    mcfg, bcfg = _tiny_configs()
    synth = _make_synthetic_weights(mcfg, bcfg, rng)
    ckpt = tmp_path / "valid.safetensors"
    save_file(synth, str(ckpt))
    with CheckpointReader(ckpt) as reader:
        reader.validate_checkpoint_tensors(mcfg, bcfg)

    # Mutating duration SwiGLU intermediate width to 2 * duration_hidden_dim must fail header validation.
    bad = dict(synth)
    dh = mcfg.duration_hidden_dim
    bad["duration_predictor.token_blocks.0.mlp.w1.weight"] = np.zeros(
        (2 * dh, dh), dtype=np.float32
    )
    bad_ckpt = tmp_path / "bad_shape.safetensors"
    save_file(bad, str(bad_ckpt))
    with CheckpointReader(bad_ckpt) as reader:
        with pytest.raises(ValueError, match="duration_predictor.token_blocks.0.mlp.w1.weight"):
            reader.validate_checkpoint_tensors(mcfg, bcfg)

    # Extra layer-0 attn_norm.weight (even a singleton broadcast shape) must be rejected for both backbones.
    for prefix in ("pretrained_text_backbone.backbone", "pretrained_caption_backbone.backbone"):
        extra = dict(synth)
        extra[f"{prefix}.layers.0.attn_norm.weight"] = np.ones((1,), dtype=np.float32)
        extra_ckpt = tmp_path / f"extra_l0_{prefix.split('.')[0]}.safetensors"
        save_file(extra, str(extra_ckpt))
        with CheckpointReader(extra_ckpt) as reader:
            with pytest.raises(ValueError, match="layers.0.attn_norm.weight"):
                reader.validate_checkpoint_tensors(mcfg, bcfg)


@pytest.mark.trt
@covers_variant(precision="fp32")
def test_synthetic_fp32_engines_build_and_execute() -> None:
    rng = np.random.default_rng(1234)
    mcfg, bcfg = _tiny_configs()
    synth_weights = _make_synthetic_weights(mcfg, bcfg, rng)
    reader = _DictReader(synth_weights)

    # 1. Text encoder + caption encoder (seq=6 > local_attention//2=2 exercises sliding-window mask)
    text_plan = graphs_mod.build_text_encoder_engine(reader, mcfg, bcfg, max_text_len=16)
    cap_plan = graphs_mod.build_caption_encoder_engine(reader, mcfg, bcfg, max_caption_len=16)

    text_ids = np.array([[1, 16, 4, 5, 17, 2]], dtype=np.int32)
    text_mask = np.ones_like(text_ids, dtype=np.int32)
    text_out = _run_trt_engine(
        text_plan,
        {"input_ids": text_ids, "attention_mask": text_mask},
    )
    text_states = text_out["text_states"]
    assert text_states.shape == (1, 6, mcfg.text_dim)
    assert np.isfinite(text_states).all()
    expected_text_states = _reference_text_encoder(synth_weights, mcfg, bcfg, text_ids, text_mask)
    np.testing.assert_allclose(text_states, expected_text_states, rtol=1e-4, atol=1e-4)

    # Verify left-padded local-attention rows (row 0 has zero valid keys in its sliding window),
    # including inspecting the backbone output BEFORE the final padding mask so removing the
    # zero-valid-keys attention guard fails this test.
    pad_ids = np.array([[3, 3, 3, 1, 4, 2]], dtype=np.int32)
    pad_mask = np.array([[0, 0, 0, 1, 1, 1]], dtype=np.int32)
    pad_out = _run_trt_engine(text_plan, {"input_ids": pad_ids, "attention_mask": pad_mask})
    exp_pad_text = _reference_text_encoder(synth_weights, mcfg, bcfg, pad_ids, pad_mask)
    np.testing.assert_allclose(pad_out["text_states"], exp_pad_text, rtol=1e-4, atol=1e-4)

    trt = pytest.importorskip("tensorrt")
    g_probe = graphs_mod._Graph(verbose=False)
    p_ids = g_probe.net.add_input("input_ids", trt.int32, (1, -1))
    p_mask = g_probe.net.add_input("attention_mask", trt.int32, (1, -1))
    graphs_mod._add_modernbert_backbone(
        g_probe,
        reader.get_f32,
        reader.has,
        "pretrained_text_backbone.backbone",
        bcfg,
        p_ids,
        p_mask,
        16,
    )
    unmasked_h = g_probe.net.get_layer(g_probe.net.num_layers - 1).get_input(0)
    unmasked_h.name = "unmasked_h"
    g_probe.net.mark_output(unmasked_h)
    probe_plan = g_probe.build(
        {"input_ids": ((1, 1), (1, 6), (1, 16)), "attention_mask": ((1, 1), (1, 6), (1, 16))},
        opt_level=1,
    )
    probe_out = _run_trt_engine(probe_plan, {"input_ids": pad_ids, "attention_mask": pad_mask})[
        "unmasked_h"
    ]
    exp_unmasked_guarded, _ = _reference_modernbert_backbone(
        synth_weights,
        bcfg,
        "pretrained_text_backbone.backbone",
        pad_ids,
        pad_mask,
        apply_has_valid=True,
        return_unmasked=True,
    )
    exp_unmasked_unguarded, _ = _reference_modernbert_backbone(
        synth_weights,
        bcfg,
        "pretrained_text_backbone.backbone",
        pad_ids,
        pad_mask,
        apply_has_valid=False,
        return_unmasked=True,
    )
    np.testing.assert_allclose(
        probe_out, exp_unmasked_guarded.numpy().astype(np.float32), rtol=1e-4, atol=1e-4
    )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            probe_out, exp_unmasked_unguarded.numpy().astype(np.float32), rtol=1e-4, atol=1e-4
        )

    # Verify max profile execution against numerical oracle as well.
    max_ids = np.arange(16, dtype=np.int32).reshape(1, 16)
    max_mask = np.ones_like(max_ids, dtype=np.int32)
    max_text_out = _run_trt_engine(text_plan, {"input_ids": max_ids, "attention_mask": max_mask})
    expected_max_text = _reference_text_encoder(synth_weights, mcfg, bcfg, max_ids, max_mask)
    np.testing.assert_allclose(max_text_out["text_states"], expected_max_text, rtol=1e-4, atol=1e-4)

    cap_ids = np.array([[1, 3, 4, 2]], dtype=np.int32)
    cap_mask = np.ones_like(cap_ids, dtype=np.int32)
    cap_out = _run_trt_engine(cap_plan, {"input_ids": cap_ids, "attention_mask": cap_mask})
    voice_states = cap_out["voice_states"]
    style_states = cap_out["style_states"]
    assert voice_states.shape == (1, 4, mcfg.caption_dim)
    assert style_states.shape == (1, 4, mcfg.caption_dim)
    exp_voice, exp_style = _reference_caption_encoder(synth_weights, mcfg, bcfg, cap_ids, cap_mask)
    np.testing.assert_allclose(voice_states, exp_voice, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(style_states, exp_style, rtol=1e-4, atol=1e-4)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(voice_states, exp_style, rtol=1e-4, atol=1e-4)

    max_cap_out = _run_trt_engine(cap_plan, {"input_ids": max_ids, "attention_mask": max_mask})
    exp_max_voice, exp_max_style = _reference_caption_encoder(
        synth_weights, mcfg, bcfg, max_ids, max_mask
    )
    np.testing.assert_allclose(max_cap_out["voice_states"], exp_max_voice, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(max_cap_out["style_states"], exp_max_style, rtol=1e-4, atol=1e-4)

    # 2. Duration predictor (nonzero conditioning vectors that expose SiLU + tanh differences)
    dur_plan = graphs_mod.build_duration_predictor_engine(reader, mcfg, max_text_len=16)
    voice_vec = rng.standard_normal((1, mcfg.caption_dim)).astype(np.float32) * 1.5
    style_vec = rng.standard_normal((1, mcfg.caption_dim)).astype(np.float32) * 1.5
    dur_out = _run_trt_engine(
        dur_plan,
        {"text_states": text_states, "voice_vec": voice_vec, "style_vec": style_vec},
    )
    exp_dur = _reference_duration_predictor(synth_weights, mcfg, text_states, voice_vec, style_vec)
    for k in ("hidden", "token_logits", "scope_alpha"):
        np.testing.assert_allclose(dur_out[k], exp_dur[k], rtol=1e-4, atol=1e-4)
    # Verify oracle detects dropping conditioning SiLU or gate tanh.
    for kw in ({"apply_cond_silu": False}, {"apply_gate_tanh": False}):
        wrong_dur = _reference_duration_predictor(
            synth_weights, mcfg, text_states, voice_vec, style_vec, **kw
        )
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(dur_out["hidden"], wrong_dur["hidden"], rtol=1e-4, atol=1e-4)

    max_dur_out = _run_trt_engine(
        dur_plan,
        {
            "text_states": max_text_out["text_states"],
            "voice_vec": voice_vec,
            "style_vec": style_vec,
        },
    )
    exp_max_dur = _reference_duration_predictor(
        synth_weights, mcfg, max_text_out["text_states"], voice_vec, style_vec
    )
    for k in ("hidden", "token_logits", "scope_alpha"):
        np.testing.assert_allclose(max_dur_out[k], exp_max_dur[k], rtol=1e-4, atol=1e-4)

    # 3. Context KV projection (asymmetric voice/style max limits) + RF-DiT step
    ctx_plan = graphs_mod.build_context_proj_engine(
        reader, mcfg, max_text_len=16, max_voice_len=12, max_style_len=16
    )
    ctx_out = _run_trt_engine(
        ctx_plan,
        {
            "text_states": text_states,
            "voice_states": voice_states,
            "style_states": style_states,
        },
    )
    max_voice_states = max_cap_out["voice_states"][:, :12, :].copy()
    max_ctx_out = _run_trt_engine(
        ctx_plan,
        {
            "text_states": max_text_out["text_states"],
            "voice_states": max_voice_states,
            "style_states": max_cap_out["style_states"],
        },
    )
    exp_max_ctx = _reference_context_proj(
        synth_weights,
        mcfg,
        max_text_out["text_states"],
        max_voice_states,
        max_cap_out["style_states"],
    )
    for k in ("text_k", "text_v", "voice_k", "voice_v", "style_k", "style_v"):
        np.testing.assert_allclose(max_ctx_out[k], exp_max_ctx[k], rtol=1e-4, atol=1e-4)

    ctx_k = np.concatenate([ctx_out["text_k"], ctx_out["voice_k"], ctx_out["style_k"]], axis=2)
    ctx_v = np.concatenate([ctx_out["text_v"], ctx_out["voice_v"], ctx_out["style_v"]], axis=2)
    # Add batch dimension B=2: [L, B, H, S_ctx, D]
    ctx_k_b = np.repeat(ctx_k[:, None, :, :, :], 2, axis=1)
    ctx_v_b = np.repeat(ctx_v[:, None, :, :, :], 2, axis=1)

    dit_plan = graphs_mod.build_dit_engine(
        reader, mcfg, max_latent_frames=16, max_ctx_len=24, max_cfg_batch=3
    )
    t_lat = 5
    s_ctx = ctx_k_b.shape[3]
    x_t_in = rng.standard_normal((2, t_lat, mcfg.latent_dim)).astype(np.float32)
    t_in = np.array([1.0, 1.0], dtype=np.float32)
    am_in = np.zeros((2, 1, 1, t_lat + s_ctx), dtype=np.float32)
    am_in[1, 0, 0, t_lat + s_ctx // 2 :] = -1e9
    dit_out = _run_trt_engine(
        dit_plan,
        {"x_t": x_t_in, "t": t_in, "ctx_k": ctx_k_b, "ctx_v": ctx_v_b, "attn_mask": am_in},
    )
    exp_vel = _reference_dit(synth_weights, mcfg, x_t_in, t_in, ctx_k_b, ctx_v_b, am_in)
    np.testing.assert_allclose(dit_out["velocity"], exp_vel, rtol=1e-3, atol=1e-3)
    # Perturbing masked context slots in batch 1 must not leak into batch 1's output.
    masked_ck = ctx_k_b.copy()
    masked_cv = ctx_v_b.copy()
    masked_ck[:, 1, :, s_ctx // 2 :, :] += 10.0
    masked_cv[:, 1, :, s_ctx // 2 :, :] -= 10.0
    masked_dit_out = _run_trt_engine(
        dit_plan,
        {"x_t": x_t_in, "t": t_in, "ctx_k": masked_ck, "ctx_v": masked_cv, "attn_mask": am_in},
    )
    np.testing.assert_allclose(
        masked_dit_out["velocity"][1], dit_out["velocity"][1], rtol=1e-5, atol=1e-5
    )
    # Perturbing unmasked context slots in batch 1 must change batch 1's output.
    unmasked_ck = ctx_k_b.copy()
    unmasked_cv = ctx_v_b.copy()
    unmasked_ck[:, 1, :, : s_ctx // 2, :] += 10.0
    unmasked_cv[:, 1, :, : s_ctx // 2, :] -= 10.0
    unmasked_dit_out = _run_trt_engine(
        dit_plan,
        {"x_t": x_t_in, "t": t_in, "ctx_k": unmasked_ck, "ctx_v": unmasked_cv, "attn_mask": am_in},
    )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            unmasked_dit_out["velocity"][1], dit_out["velocity"][1], rtol=1e-3, atol=1e-3
        )

    max_xt = rng.standard_normal((3, 16, mcfg.latent_dim)).astype(np.float32)
    max_t = np.array([0.9, 0.5, 0.1], dtype=np.float32)
    max_ck = rng.standard_normal((mcfg.num_layers, 3, mcfg.num_heads, 24, mcfg.head_dim)).astype(
        np.float32
    )
    max_cv = rng.standard_normal((mcfg.num_layers, 3, mcfg.num_heads, 24, mcfg.head_dim)).astype(
        np.float32
    )
    max_am = np.zeros((3, 1, 1, 16 + 24), dtype=np.float32)
    max_am[1, 0, 0, 16 + 12 :] = -1e9
    max_am[2, 0, 0, 16 : 16 + 12] = -1e9
    max_dit_out = _run_trt_engine(
        dit_plan,
        {"x_t": max_xt, "t": max_t, "ctx_k": max_ck, "ctx_v": max_cv, "attn_mask": max_am},
    )
    exp_max_vel = _reference_dit(synth_weights, mcfg, max_xt, max_t, max_ck, max_cv, max_am)
    np.testing.assert_allclose(max_dit_out["velocity"], exp_max_vel, rtol=1e-3, atol=1e-3)
    max_masked_ck = max_ck.copy()
    max_masked_cv = max_cv.copy()
    max_masked_ck[:, 1, :, 12:, :] += 10.0
    max_masked_cv[:, 1, :, 12:, :] -= 10.0
    max_masked_ck[:, 2, :, :12, :] -= 10.0
    max_masked_cv[:, 2, :, :12, :] += 10.0
    max_masked_out = _run_trt_engine(
        dit_plan,
        {
            "x_t": max_xt,
            "t": max_t,
            "ctx_k": max_masked_ck,
            "ctx_v": max_masked_cv,
            "attn_mask": max_am,
        },
    )
    np.testing.assert_allclose(
        max_masked_out["velocity"][1:], max_dit_out["velocity"][1:], rtol=1e-5, atol=1e-5
    )
    # Verify inputs separately detect regressions in timestep scaling, half-head RoPE, and gate tanh.
    for kw in ({"timestep_scale": 1.0}, {"half_rope": False}, {"apply_gate_tanh": False}):
        wrong_vel = _reference_dit(synth_weights, mcfg, max_xt, max_t, max_ck, max_cv, max_am, **kw)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(max_dit_out["velocity"], wrong_vel, rtol=1e-3, atol=1e-3)
    mutated_vel = max_dit_out["velocity"].copy()
    mutated_vel[-1, -1, :] = 0.0
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(mutated_vel, exp_max_vel, rtol=1e-3, atol=1e-3)

    # 4. DACVAE decoder
    codec_cfg, codec_w = _make_synthetic_dacvae(rng)
    dec_plan = graphs_mod.build_dacvae_decoder_engine(codec_cfg, codec_w, max_latent_frames=16)
    lat_in = rng.standard_normal((1, codec_cfg.codebook_dim, t_lat)).astype(np.float32)
    dec_out = _run_trt_engine(dec_plan, {"latents": lat_in})
    exp_pcm = _reference_dacvae(codec_cfg, codec_w, lat_in)
    np.testing.assert_allclose(dec_out["pcm"], exp_pcm, rtol=1e-3, atol=1e-3)

    max_lat_in = rng.standard_normal((1, codec_cfg.codebook_dim, 16)).astype(np.float32)
    max_dec_out = _run_trt_engine(dec_plan, {"latents": max_lat_in})
    exp_max_pcm = _reference_dacvae(codec_cfg, codec_w, max_lat_in)
    np.testing.assert_allclose(max_dec_out["pcm"], exp_max_pcm, rtol=1e-3, atol=1e-3)
    mutated_pcm = max_dec_out["pcm"].copy()
    mutated_pcm[:, :, -codec_cfg.hop_length :] = 0.0
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(mutated_pcm, exp_max_pcm, rtol=1e-3, atol=1e-3)


@pytest.mark.trt
@covers_variant(precision="fp16")
def test_synthetic_fp16_dit_keeps_fp32_io_and_tracks_fp32_reference() -> None:
    rng = np.random.default_rng(4321)
    mcfg, bcfg = _tiny_configs()
    synth_weights = _make_synthetic_weights(mcfg, bcfg, rng)
    reader = _DictReader(synth_weights)
    plan = graphs_mod.build_dit_engine(
        reader, mcfg, max_latent_frames=16, max_ctx_len=24, max_cfg_batch=3, precision="fp16"
    )
    t_lat, s_ctx = 5, 7
    shape = (mcfg.num_layers, 2, mcfg.num_heads, s_ctx, mcfg.head_dim)
    ctx_k = rng.standard_normal(shape).astype(np.float32)
    ctx_v = rng.standard_normal(shape).astype(np.float32)
    x_t = rng.standard_normal((2, t_lat, mcfg.latent_dim)).astype(np.float32)
    t = np.array([0.3, 0.9], dtype=np.float32)
    mask = np.zeros((2, 1, 1, t_lat + s_ctx), dtype=np.float32)
    mask[1, 0, 0, t_lat + 3 :] = -1e9
    out = _run_trt_engine(
        plan, {"x_t": x_t, "t": t, "ctx_k": ctx_k, "ctx_v": ctx_v, "attn_mask": mask}
    )["velocity"]
    expected = _reference_dit(synth_weights, mcfg, x_t, t, ctx_k, ctx_v, mask)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    error = np.linalg.norm(out - expected) / np.linalg.norm(expected)
    assert 0 < error < 1e-2, error
