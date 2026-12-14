# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict safetensors header validation, weight loading, and Conv-BatchNorm folding."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy as np

from .config import EdgeTamVideoFamilyConfig, make_divisible

FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
BATCHNORM_EPS = 1e-5


def _add_conv_norm(
    spec: dict[str, tuple[str, tuple[int, ...]]],
    prefix: str,
    in_ch: int,
    out_ch: int,
    ks: int,
    *,
    groups: int = 1,
) -> None:
    spec[f"{prefix}.c.weight"] = ("FLOAT", (out_ch, in_ch // groups, ks, ks))
    spec[f"{prefix}.bn.weight"] = ("FLOAT", (out_ch,))
    spec[f"{prefix}.bn.bias"] = ("FLOAT", (out_ch,))
    spec[f"{prefix}.bn.running_mean"] = ("FLOAT", (out_ch,))
    spec[f"{prefix}.bn.running_var"] = ("FLOAT", (out_ch,))
    spec[f"{prefix}.bn.num_batches_tracked"] = ("I64", ())


def _add_repvit_block(
    spec: dict[str, tuple[str, tuple[int, ...]]],
    prefix: str,
    dim: int,
    *,
    use_se: bool,
    legacy: bool,
) -> None:
    _add_conv_norm(spec, f"{prefix}.token_mixer.conv", dim, dim, 3, groups=dim)
    if legacy:
        _add_conv_norm(spec, f"{prefix}.token_mixer.conv1", dim, dim, 1, groups=dim)
    else:
        spec[f"{prefix}.token_mixer.conv1.weight"] = ("FLOAT", (dim, 1, 1, 1))
        spec[f"{prefix}.token_mixer.conv1.bias"] = ("FLOAT", (dim,))
        spec[f"{prefix}.token_mixer.bn.weight"] = ("FLOAT", (dim,))
        spec[f"{prefix}.token_mixer.bn.bias"] = ("FLOAT", (dim,))
        spec[f"{prefix}.token_mixer.bn.running_mean"] = ("FLOAT", (dim,))
        spec[f"{prefix}.token_mixer.bn.running_var"] = ("FLOAT", (dim,))
        spec[f"{prefix}.token_mixer.bn.num_batches_tracked"] = ("I64", ())
    if use_se:
        rd_ch = make_divisible(dim * 0.25, 8)
        spec[f"{prefix}.se.fc1.weight"] = ("FLOAT", (rd_ch, dim, 1, 1))
        spec[f"{prefix}.se.fc1.bias"] = ("FLOAT", (rd_ch,))
        spec[f"{prefix}.se.fc2.weight"] = ("FLOAT", (dim, rd_ch, 1, 1))
        spec[f"{prefix}.se.fc2.bias"] = ("FLOAT", (dim,))
    hidden = dim * 2
    _add_conv_norm(spec, f"{prefix}.channel_mixer.conv1", dim, hidden, 1)
    _add_conv_norm(spec, f"{prefix}.channel_mixer.conv2", hidden, dim, 1)


def _add_ffn(
    spec: dict[str, tuple[str, tuple[int, ...]]],
    prefix: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int,
) -> None:
    spec[f"{prefix}.proj_in.weight"] = ("FLOAT", (hidden_dim, in_dim))
    spec[f"{prefix}.proj_in.bias"] = ("FLOAT", (hidden_dim,))
    for idx in range(num_layers - 2):
        spec[f"{prefix}.layers.{idx}.weight"] = ("FLOAT", (hidden_dim, hidden_dim))
        spec[f"{prefix}.layers.{idx}.bias"] = ("FLOAT", (hidden_dim,))
    spec[f"{prefix}.proj_out.weight"] = ("FLOAT", (out_dim, hidden_dim))
    spec[f"{prefix}.proj_out.bias"] = ("FLOAT", (out_dim,))


def _add_linear(
    spec: dict[str, tuple[str, tuple[int, ...]]],
    prefix: str,
    in_dim: int,
    out_dim: int,
    *,
    bias: bool = True,
) -> None:
    spec[f"{prefix}.weight"] = ("FLOAT", (out_dim, in_dim))
    if bias:
        spec[f"{prefix}.bias"] = ("FLOAT", (out_dim,))


def _add_layer_norm(spec: dict[str, tuple[str, tuple[int, ...]]], prefix: str, dim: int) -> None:
    spec[f"{prefix}.weight"] = ("FLOAT", (dim,))
    spec[f"{prefix}.bias"] = ("FLOAT", (dim,))


def expected_tensor_specs(
    cfg: EdgeTamVideoFamilyConfig,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    spec: dict[str, tuple[str, tuple[int, ...]]] = {}

    bb = "vision_encoder.backbone.timm_model"
    c0 = cfg.backbone_embed_dims[0]
    _add_conv_norm(spec, f"{bb}.stem.conv1", 3, c0 // 2, 3)
    _add_conv_norm(spec, f"{bb}.stem.conv2", c0 // 2, c0, 3)

    in_dim = c0
    for stage_idx, (out_dim, depth) in enumerate(zip(cfg.backbone_embed_dims, cfg.backbone_depths)):
        sp = f"{bb}.stages_{stage_idx}"
        if stage_idx != 0:
            dp = f"{sp}.downsample"
            _add_repvit_block(
                spec, f"{dp}.pre_block", in_dim, use_se=False, legacy=cfg.backbone_legacy
            )
            _add_conv_norm(spec, f"{dp}.spatial_downsample", in_dim, in_dim, 3, groups=in_dim)
            _add_conv_norm(spec, f"{dp}.channel_downsample", in_dim, out_dim, 1)
            _add_conv_norm(spec, f"{dp}.ffn.conv1", out_dim, out_dim * 2, 1)
            _add_conv_norm(spec, f"{dp}.ffn.conv2", out_dim * 2, out_dim, 1)
        use_se = True
        for blk_idx in range(depth):
            _add_repvit_block(
                spec,
                f"{sp}.blocks.{blk_idx}",
                out_dim,
                use_se=use_se,
                legacy=cfg.backbone_legacy,
            )
            use_se = not use_se
        in_dim = out_dim

    for idx, ch in enumerate(cfg.backbone_channel_list):
        spec[f"vision_encoder.neck.convs.{idx}.weight"] = (
            "FLOAT",
            (cfg.fpn_hidden_size, ch, cfg.fpn_kernel_size, cfg.fpn_kernel_size),
        )
        spec[f"vision_encoder.neck.convs.{idx}.bias"] = ("FLOAT", (cfg.fpn_hidden_size,))

    spec["shared_image_embedding.positional_embedding"] = (
        "FLOAT",
        (2, cfg.prompt_hidden_size // 2),
    )
    spec["prompt_encoder.shared_embedding.positional_embedding"] = (
        "FLOAT",
        (2, cfg.prompt_hidden_size // 2),
    )
    mid_ch = cfg.prompt_mask_input_channels // 4
    spec["prompt_encoder.mask_embed.conv1.weight"] = ("FLOAT", (mid_ch, 1, 2, 2))
    spec["prompt_encoder.mask_embed.conv1.bias"] = ("FLOAT", (mid_ch,))
    _add_layer_norm(spec, "prompt_encoder.mask_embed.layer_norm1", mid_ch)
    spec["prompt_encoder.mask_embed.conv2.weight"] = (
        "FLOAT",
        (cfg.prompt_mask_input_channels, mid_ch, 2, 2),
    )
    spec["prompt_encoder.mask_embed.conv2.bias"] = ("FLOAT", (cfg.prompt_mask_input_channels,))
    _add_layer_norm(spec, "prompt_encoder.mask_embed.layer_norm2", mid_ch * 4)
    spec["prompt_encoder.mask_embed.conv3.weight"] = (
        "FLOAT",
        (cfg.prompt_hidden_size, cfg.prompt_mask_input_channels, 1, 1),
    )
    spec["prompt_encoder.mask_embed.conv3.bias"] = ("FLOAT", (cfg.prompt_hidden_size,))
    spec["prompt_encoder.no_mask_embed.weight"] = ("FLOAT", (1, cfg.prompt_hidden_size))
    spec["prompt_encoder.point_embed.weight"] = (
        "FLOAT",
        (cfg.prompt_num_point_embeddings, cfg.prompt_hidden_size),
    )
    spec["prompt_encoder.not_a_point_embed.weight"] = ("FLOAT", (1, cfg.prompt_hidden_size))

    dh = cfg.decoder_hidden_size
    d_inner = dh // cfg.decoder_attention_downsample_rate
    spec["mask_decoder.iou_token.weight"] = ("FLOAT", (1, dh))
    spec["mask_decoder.mask_tokens.weight"] = ("FLOAT", (cfg.num_mask_tokens, dh))
    spec["mask_decoder.obj_score_token.weight"] = ("FLOAT", (1, dh))
    for layer_idx in range(cfg.decoder_num_hidden_layers):
        lp = f"mask_decoder.transformer.layers.{layer_idx}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _add_linear(spec, f"{lp}.self_attn.{proj}", dh, dh)
        for attn_name in ("cross_attn_token_to_image", "cross_attn_image_to_token"):
            for proj in ("q_proj", "k_proj", "v_proj"):
                _add_linear(spec, f"{lp}.{attn_name}.{proj}", dh, d_inner)
            _add_linear(spec, f"{lp}.{attn_name}.o_proj", d_inner, dh)
        for ln_idx in range(1, 5):
            _add_layer_norm(spec, f"{lp}.layer_norm{ln_idx}", dh)
        _add_ffn(spec, f"{lp}.mlp", dh, cfg.decoder_mlp_dim, dh, cfg.decoder_num_hidden_layers)

    for proj in ("q_proj", "k_proj", "v_proj"):
        _add_linear(spec, f"mask_decoder.transformer.final_attn_token_to_image.{proj}", dh, d_inner)
    _add_linear(spec, "mask_decoder.transformer.final_attn_token_to_image.o_proj", d_inner, dh)
    _add_layer_norm(spec, "mask_decoder.transformer.layer_norm_final_attn", dh)

    spec["mask_decoder.upscale_conv1.weight"] = ("FLOAT", (dh, dh // 4, 2, 2))
    spec["mask_decoder.upscale_conv1.bias"] = ("FLOAT", (dh // 4,))
    _add_layer_norm(spec, "mask_decoder.upscale_layer_norm", dh // 4)
    spec["mask_decoder.upscale_conv2.weight"] = ("FLOAT", (dh // 4, dh // 8, 2, 2))
    spec["mask_decoder.upscale_conv2.bias"] = ("FLOAT", (dh // 8,))
    spec["mask_decoder.conv_s0.weight"] = ("FLOAT", (dh // 8, dh, 1, 1))
    spec["mask_decoder.conv_s0.bias"] = ("FLOAT", (dh // 8,))
    spec["mask_decoder.conv_s1.weight"] = ("FLOAT", (dh // 4, dh, 1, 1))
    spec["mask_decoder.conv_s1.bias"] = ("FLOAT", (dh // 4,))

    for idx in range(cfg.num_mask_tokens):
        _add_ffn(spec, f"mask_decoder.output_hypernetworks_mlps.{idx}", dh, dh, dh // 8, 3)
    _add_ffn(
        spec,
        "mask_decoder.iou_prediction_head",
        dh,
        cfg.decoder_iou_head_hidden_dim,
        cfg.num_mask_tokens,
        cfg.decoder_iou_head_depth,
    )
    _add_ffn(spec, "mask_decoder.pred_obj_score_head", dh, dh, 1, 3)

    spec["no_memory_embedding"] = ("FLOAT", (1, 1, cfg.fpn_hidden_size))
    spec["no_memory_positional_encoding"] = ("FLOAT", (1, 1, cfg.fpn_hidden_size))
    spec["memory_temporal_positional_encoding"] = (
        "FLOAT",
        (cfg.num_maskmem, 1, 1, cfg.memory_encoder_output_channels),
    )
    spec["no_object_pointer"] = ("FLOAT", (1, cfg.fpn_hidden_size))
    spec["mask_downsample.weight"] = ("FLOAT", (1, 1, 4, 4))
    spec["mask_downsample.bias"] = ("FLOAT", (1,))
    _add_ffn(
        spec,
        "object_pointer_proj",
        cfg.fpn_hidden_size,
        cfg.fpn_hidden_size,
        cfg.fpn_hidden_size,
        3,
    )

    if cfg.enable_temporal_pos_encoding_for_object_pointers:
        _add_linear(
            spec,
            "temporal_positional_encoding_projection_layer",
            cfg.fpn_hidden_size,
            cfg.memory_encoder_output_channels,
        )
    if cfg.enable_occlusion_spatial_embedding:
        spec["occlusion_spatial_embedding_parameter"] = (
            "FLOAT",
            (1, cfg.memory_encoder_output_channels),
        )

    mh = cfg.memory_attention_hidden_size
    m_inner = mh // cfg.memory_attention_downsample_rate
    kv_in = cfg.memory_encoder_output_channels
    for layer_idx in range(cfg.memory_attention_num_layers):
        lp = f"memory_attention.layers.{layer_idx}"
        for proj in ("q_proj", "k_proj", "v_proj"):
            _add_linear(spec, f"{lp}.self_attn.{proj}", mh, m_inner)
        _add_linear(spec, f"{lp}.self_attn.o_proj", m_inner, mh)
        _add_linear(spec, f"{lp}.cross_attn_image.q_proj", mh, m_inner)
        _add_linear(spec, f"{lp}.cross_attn_image.k_proj", kv_in, m_inner)
        _add_linear(spec, f"{lp}.cross_attn_image.v_proj", kv_in, m_inner)
        _add_linear(spec, f"{lp}.cross_attn_image.o_proj", m_inner, mh)
        _add_linear(spec, f"{lp}.mlp.up_proj", mh, cfg.memory_attention_mlp_hidden_size)
        _add_linear(spec, f"{lp}.mlp.down_proj", cfg.memory_attention_mlp_hidden_size, mh)
        for ln_idx in range(1, 4):
            _add_layer_norm(spec, f"{lp}.layer_norm{ln_idx}", mh)
    _add_layer_norm(spec, "memory_attention.layer_norm", mh)

    num_md_layers = int(
        math.log2(cfg.mask_downsampler_total_stride) // math.log2(cfg.mask_downsampler_stride)
    )
    m_in = 1
    for layer_idx in range(num_md_layers):
        m_out = m_in * (cfg.mask_downsampler_stride**2)
        lp = f"memory_encoder.mask_downsampler.layers.{layer_idx}"
        spec[f"{lp}.conv.weight"] = (
            "FLOAT",
            (m_out, m_in, cfg.mask_downsampler_kernel_size, cfg.mask_downsampler_kernel_size),
        )
        spec[f"{lp}.conv.bias"] = ("FLOAT", (m_out,))
        _add_layer_norm(spec, f"{lp}.layer_norm", m_out)
        m_in = m_out
    spec["memory_encoder.mask_downsampler.final_conv.weight"] = (
        "FLOAT",
        (cfg.mask_downsampler_embed_dim, m_in, 1, 1),
    )
    spec["memory_encoder.mask_downsampler.final_conv.bias"] = (
        "FLOAT",
        (cfg.mask_downsampler_embed_dim,),
    )
    meh = cfg.memory_encoder_hidden_size
    spec["memory_encoder.feature_projection.weight"] = ("FLOAT", (meh, meh, 1, 1))
    spec["memory_encoder.feature_projection.bias"] = ("FLOAT", (meh,))
    for layer_idx in range(cfg.memory_fuser_num_layers):
        lp = f"memory_encoder.memory_fuser.layers.{layer_idx}"
        ks = cfg.memory_fuser_kernel_size
        fdim = cfg.memory_fuser_embed_dim
        spec[f"{lp}.depthwise_conv.weight"] = ("FLOAT", (fdim, 1, ks, ks))
        spec[f"{lp}.depthwise_conv.bias"] = ("FLOAT", (fdim,))
        _add_layer_norm(spec, f"{lp}.layer_norm", fdim)
        _add_linear(spec, f"{lp}.pointwise_conv1", fdim, cfg.memory_fuser_intermediate_dim)
        _add_linear(spec, f"{lp}.pointwise_conv2", cfg.memory_fuser_intermediate_dim, fdim)
        spec[f"{lp}.scale"] = ("FLOAT", (fdim,))
    spec["memory_encoder.projection.weight"] = (
        "FLOAT",
        (cfg.memory_encoder_output_channels, meh, 1, 1),
    )
    spec["memory_encoder.projection.bias"] = ("FLOAT", (cfg.memory_encoder_output_channels,))

    ph = cfg.perceiver_hidden_size
    p_inner = cfg.perceiver_num_attention_heads * cfg.perceiver_attention_head_dim
    if cfg.perceiver_num_latents > 0:
        spec["spatial_perceiver.latents_1d"] = ("FLOAT", (cfg.perceiver_num_latents, ph))
    if cfg.perceiver_num_latents_2d > 0:
        spec["spatial_perceiver.latents_2d"] = ("FLOAT", (cfg.perceiver_num_latents_2d, ph))
    for layer_idx in range(cfg.perceiver_num_layers):
        lp = f"spatial_perceiver.layers.{layer_idx}"
        for attn_name in ("cross_attention", "self_attention"):
            for proj in ("q_proj", "k_proj", "v_proj"):
                _add_linear(spec, f"{lp}.{attn_name}.{proj}", ph, p_inner, bias=False)
            _add_linear(spec, f"{lp}.{attn_name}.o_proj", p_inner, ph, bias=False)
        for mlp_name in ("mlp", "self_mlp"):
            _add_layer_norm(spec, f"{lp}.{mlp_name}.layer_norm", ph)
            _add_linear(
                spec,
                f"{lp}.{mlp_name}.up_proj",
                ph,
                cfg.perceiver_mlp_intermediate_size,
                bias=False,
            )
            _add_linear(
                spec,
                f"{lp}.{mlp_name}.down_proj",
                cfg.perceiver_mlp_intermediate_size,
                ph,
                bias=False,
            )
        for ln_name in ("layer_norm_input", "layer_norm_latents", "layer_norm_self"):
            _add_layer_norm(spec, f"{lp}.{ln_name}", ph)
    _add_layer_norm(spec, "spatial_perceiver.layer_norm", ph)

    return spec


def validate_header_metadata(
    headers: dict[str, tuple[str, tuple[int, ...]]], cfg: EdgeTamVideoFamilyConfig
) -> None:
    expected = expected_tensor_specs(cfg)
    actual_keys = set(headers.keys())
    expected_keys = set(expected.keys())
    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValueError(
            f"edgetam_video checkpoint is missing {len(missing)} tensor(s), e.g. {missing[:5]}"
        )
    extra = sorted(actual_keys - expected_keys)
    if extra:
        raise ValueError(
            f"edgetam_video checkpoint has {len(extra)} unexpected tensor(s), e.g. {extra[:5]}"
        )
    for key, (kind, exp_shape) in expected.items():
        dtype, shape = headers[key]
        if kind == "I64":
            if dtype != "I64":
                raise ValueError(f"edgetam_video tensor {key} must have dtype I64, got {dtype}")
        else:
            if dtype not in FLOAT_DTYPES:
                raise ValueError(
                    f"edgetam_video tensor {key} must be floating-point {sorted(FLOAT_DTYPES)}, got {dtype}"
                )
        if tuple(shape) != exp_shape:
            raise ValueError(
                f"edgetam_video tensor {key} has shape {tuple(shape)}, expected {exp_shape}"
            )


def _checkpoint_file(model_dir: Path) -> Path:
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file() or path.stat().st_size < 16:
        raise FileNotFoundError(f"edgetam_video requires non-empty model.safetensors: {path}")
    return path


def _unique_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"edgetam_video safetensors header repeats key {k!r}")
        out[k] = v
    return out


_DTYPE_ELEM_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8}


def _parse_safetensors_handle(
    handle,
    path: Path,
    expected: dict[str, tuple[str, tuple[int, ...]]] | None = None,
) -> tuple[
    dict[str, tuple[str, tuple[int, ...]]], dict[str, tuple[str, tuple[int, ...], int, int]], int
]:
    file_size = os.fstat(handle.fileno()).st_size
    if file_size < 16:
        raise FileNotFoundError(f"edgetam_video requires non-empty model.safetensors: {path}")
    hdr_len_bytes = handle.read(8)
    if len(hdr_len_bytes) != 8:
        raise ValueError(f"edgetam_video truncated safetensors header: {path}")
    (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
    if hdr_len == 0 or hdr_len > (64 << 20) or 8 + hdr_len > file_size:
        raise ValueError(f"edgetam_video invalid safetensors header length in {path}")
    raw_hdr = handle.read(hdr_len)
    if len(raw_hdr) != hdr_len or b"\x00" in raw_hdr:
        raise ValueError(f"edgetam_video corrupt safetensors header in {path}")
    hdr = json.loads(raw_hdr.decode("utf-8"), object_pairs_hook=_unique_json_pairs)
    if not isinstance(hdr, dict):
        raise ValueError("edgetam_video safetensors header must be a JSON object")

    data_base = 8 + hdr_len
    payload_size = file_size - data_base
    headers: dict[str, tuple[str, tuple[int, ...]]] = {}
    layout: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
    spans: list[tuple[int, int]] = []
    for key, entry in hdr.items():
        if key == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"edgetam_video invalid safetensors entry for {key!r}")
        dtype = entry.get("dtype")
        shape_raw = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape_raw, list)
            or len(shape_raw) > 8
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape_raw)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
        ):
            raise ValueError(f"edgetam_video malformed safetensors descriptor for {key!r}")
        shape = tuple(shape_raw)
        if expected is not None and key in expected and shape != expected[key][1]:
            raise ValueError(
                f"edgetam_video tensor {key!r} has shape {shape}, expected {expected[key][1]}"
            )
        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > payload_size:
            raise ValueError(f"edgetam_video out-of-bounds safetensors offsets for {key!r}")
        byte_span = end - start
        elem_sz = _DTYPE_ELEM_BYTES.get(dtype)
        if elem_sz is not None:
            if 0 in shape:
                cur_bytes = 0
            else:
                cur_bytes = elem_sz
                for dim in shape:
                    if cur_bytes > byte_span // dim:
                        raise ValueError(f"edgetam_video byte-length mismatch for {key!r}")
                    cur_bytes *= dim
            if cur_bytes != byte_span:
                raise ValueError(f"edgetam_video byte-length mismatch for {key!r}")
        headers[key] = (dtype, shape)
        layout[key] = (dtype, shape, start, end)
        spans.append((start, end))

    spans.sort()
    if not spans:
        if payload_size != 0:
            raise ValueError("edgetam_video safetensors payload has unreferenced trailing bytes")
    else:
        if spans[0][0] != 0:
            raise ValueError("edgetam_video safetensors payload has unreferenced leading gap")
        for idx in range(1, len(spans)):
            if spans[idx][0] < spans[idx - 1][1]:
                raise ValueError("edgetam_video safetensors tensor byte ranges overlap")
            if spans[idx][0] != spans[idx - 1][1]:
                raise ValueError("edgetam_video safetensors payload contains unreferenced gap")
        if spans[-1][1] != payload_size:
            raise ValueError("edgetam_video safetensors payload has unreferenced trailing bytes")
    return headers, layout, data_base


def read_headers(model_dir: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    path = _checkpoint_file(model_dir)
    with path.open("rb") as handle:
        headers, _, _ = _parse_safetensors_handle(handle, path)
        return headers


def fuse_conv_bn(
    conv_weight: np.ndarray,
    bn_weight: np.ndarray,
    bn_bias: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    *,
    conv_bias: np.ndarray | None = None,
    eps: float = BATCHNORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    var64 = bn_var.astype(np.float64)
    if np.any(var64 + eps <= 0.0):
        raise ValueError("edgetam_video BatchNorm running_var + eps must be strictly positive")
    scale = bn_weight.astype(np.float64) / np.sqrt(var64 + eps)
    w_fused = conv_weight.astype(np.float64) * scale[:, None, None, None]
    c_bias = (
        np.zeros_like(bn_bias, dtype=np.float64)
        if conv_bias is None
        else conv_bias.astype(np.float64)
    )
    b_fused = bn_bias.astype(np.float64) + (c_bias - bn_mean.astype(np.float64)) * scale
    with np.errstate(over="ignore", under="ignore"):
        w32 = w_fused.astype(np.float32)
        b32 = b_fused.astype(np.float32)
    if not (np.all(np.isfinite(w32)) and np.all(np.isfinite(b32))):
        raise ValueError("edgetam_video fused Conv-BatchNorm weights overflow float32")
    return np.ascontiguousarray(w32), np.ascontiguousarray(b32)


def load(model_dir: Path, cfg: EdgeTamVideoFamilyConfig) -> dict[str, np.ndarray]:
    path = _checkpoint_file(model_dir)
    expected = expected_tensor_specs(cfg)
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as handle:
        headers, layout, data_base = _parse_safetensors_handle(handle, path, expected=expected)
        validate_header_metadata(headers, cfg)
        for key, (kind, exp_shape) in expected.items():
            if kind == "I64":
                continue
            dtype, _, start, end = layout[key]
            byte_len = end - start
            handle.seek(data_base + start)
            raw = handle.read(byte_len)
            if len(raw) != byte_len:
                raise ValueError(f"edgetam_video truncated tensor payload for {key}")
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype("<u4") << 16).view("<f4").reshape(exp_shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(exp_shape)
            else:
                arr = np.frombuffer(raw, dtype="<f4").reshape(exp_shape)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"edgetam_video tensor {key} contains non-finite values")
            tensors[key] = np.array(arr, dtype=np.float32, copy=True)

    for key in tensors:
        if key.endswith(".running_var") and np.any(tensors[key] + BATCHNORM_EPS <= 0.0):
            raise ValueError(f"edgetam_video tensor {key} has non-positive variance + eps")

    feat_h = cfg.backbone_feature_sizes[-1][0]
    grid = np.ones((feat_h, feat_h), dtype=np.float32)
    y_e = (np.cumsum(grid, axis=0, dtype=np.float32) - np.float32(0.5)) / np.float32(feat_h)
    x_e = (np.cumsum(grid, axis=1, dtype=np.float32) - np.float32(0.5)) / np.float32(feat_h)
    coords = np.float32(2.0) * np.stack([x_e, y_e], axis=-1) - np.float32(1.0)
    # Prompt coordinates are bounded to [-2 * image_size, +3 * image_size]; with the graph's
    # +0.5 / image_size pixel-center shift, 2 * ((coord + 0.5) / image_size) - 1 reaches
    # 5.0 + 1.0 / image_size.
    max_unit = float(np.float32(5.0) + np.float32(1.0) / np.float32(cfg.image_size))
    four_corners = np.array(
        [
            [-max_unit, -max_unit],
            [-max_unit, max_unit],
            [max_unit, -max_unit],
            [max_unit, max_unit],
        ],
        dtype=np.float32,
    )
    for pos_key in (
        "shared_image_embedding.positional_embedding",
        "prompt_encoder.shared_embedding.positional_embedding",
    ):
        pos_w = tensors[pos_key]
        with np.errstate(all="ignore"):
            proj = np.float32(2.0 * np.pi) * (coords @ pos_w)
            corner_proj = np.float32(2.0 * np.pi) * (four_corners @ pos_w)
            l1_bound = np.float32(2.0 * np.pi * max_unit) * np.sum(
                np.abs(pos_w), axis=0, dtype=np.float32
            )
        if (
            not np.all(np.isfinite(proj))
            or not np.all(np.isfinite(corner_proj))
            or not np.all(np.isfinite(l1_bound))
        ):
            raise ValueError(f"edgetam_video {pos_key} overflows float32 projection")

    return tensors
