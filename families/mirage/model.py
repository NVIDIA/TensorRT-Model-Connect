# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a Mirage TensorRT bundle: encoder, cross-KV slot projector, and decoder.

``encoder.plan`` runs once per image on a letterboxed ``[1, 3, 512, 512]``
canvas and ``valid_grid [2]`` (coarse ``[gh, gw]`` in ``1..16``), emitting
``encoder_memory [256, 512]``, ``dense_map [64, 64, 128]``, and
``det_map [64, 64, 10]``.

``cross_kv.plan`` runs once per image after the runtime extracts CenterNet
proposals from ``det_map`` and builds up to 96 box-reference slot inputs; it
produces the padded ``[8, 8, 352, 48]`` and ``[8, 8, 352, 64]`` cross-attention
key/value tensors for every decoder layer.

``decoder.plan`` runs once per token step (prefix and autoregressive decode)
with the 4-lane mHC Sinkhorn residual mixer, engram n-gram memory at layers 3
and 7, 3-tap GQA self-attention, visual cross-attention, and learned Hadamard
MLP. All neural weights live inside the three FP32 TensorRT plans.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
try:
    import tensorrt as trt
except ModuleNotFoundError:
    trt = None  # type: ignore[assignment]

from . import cact as cact_module, config as config_module, graph as g
from .config import (
    ENGRAM_DILATION,
    ENGRAM_SUB_DIM,
    ENGRAM_TAPS,
    MirageConfig,
    RMS_EPS,
    SUPPORTED_LANGUAGES,
)

_TASK = "images_text_to_text"
_PRECISION = "fp32"
_DEFAULT_CONF = 0.3
_DEFAULT_TEXT_CONF = 0.3


def _stable_sigmoid(value: float) -> float:
    """Overflow-safe scalar sigmoid preserving sigmoid(0) == 0.5."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_val = math.exp(value)
    return exp_val / (1.0 + exp_val)


_UNUSED_ARCHIVE_PREFIXES = (
    "vision_meta",
    "pe_gate",
    "dense/edge/",
    "dense/proto_",
    "dense/protos/",
    "dense/coef_",
    "dense/coef/",
    "reader/",
    "reader_charset",
)


def _builder(verbose: bool):
    if trt is None:
        raise ModuleNotFoundError("tensorrt is required to build Mirage engines")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    return builder, network, config


def _serialize(builder, network, config, name: str) -> bytes:
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"mirage {name} engine build failed")
    return bytes(plan)


def _grid_mask_nchw(network, gh, gw, grid_size: int):
    """Float32 ``[1, 1, grid_size, grid_size]`` mask where ``row < gh*m && col < gw*m``."""
    mult = grid_size // 16
    if mult != 1:
        m = g.add_constant(network, (1,), np.array([mult], dtype=np.int32), dtype=np.int32)
        vh = g.add_prod(network, gh, m)
        vw = g.add_prod(network, gw, m)
    else:
        vh, vw = gh, gw
    vh_4d = network.add_shuffle(vh)
    vh_4d.reshape_dims = (1, 1, 1, 1)
    vw_4d = network.add_shuffle(vw)
    vw_4d.reshape_dims = (1, 1, 1, 1)
    rows = g.add_constant(
        network, (1, 1, grid_size, 1), np.arange(grid_size, dtype=np.int32), dtype=np.int32
    )
    cols = g.add_constant(
        network, (1, 1, 1, grid_size), np.arange(grid_size, dtype=np.int32), dtype=np.int32
    )
    r_ok = network.add_elementwise(rows, vh_4d.get_output(0), trt.ElementWiseOperation.LESS).get_output(0)
    c_ok = network.add_elementwise(cols, vw_4d.get_output(0), trt.ElementWiseOperation.LESS).get_output(0)
    ok = network.add_elementwise(r_ok, c_ok, trt.ElementWiseOperation.AND).get_output(0)
    return ok, network.add_cast(ok, trt.float32).get_output(0)


def _dw_weight_oihw(raw: np.ndarray, channels: int) -> np.ndarray:
    return np.ascontiguousarray(raw.reshape(3, 3, channels).transpose(2, 0, 1)[:, None, :, :], dtype=np.float32)


def _rope2d_tables(grid: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(grid * grid, dtype=np.float32) // grid
    cols = np.arange(grid * grid, dtype=np.float32) % grid
    inv = config_module.rope_inv_freq(theta, 8, grid - 1, "encoder")
    angles = np.concatenate([rows[:, None] * inv[None, :], cols[:, None] * inv[None, :]], axis=-1)
    return np.cos(angles).astype(np.float32)[:, None, :], np.sin(angles).astype(np.float32)[:, None, :]


def _apply_rope2d(network, tensor, heads: int, cos2d, sin2d):
    """Apply 2D RoPE to the first 256 spatial rows of ``[260, heads, 32]``."""
    spatial = network.add_slice(tensor, (0, 0, 0), (256, heads, 32), (1, 1, 1)).get_output(0)
    regs = network.add_slice(tensor, (256, 0, 0), (4, heads, 32), (1, 1, 1)).get_output(0)
    u = network.add_slice(spatial, (0, 0, 0), (256, heads, 16), (1, 1, 1)).get_output(0)
    v = network.add_slice(spatial, (0, 0, 16), (256, heads, 16), (1, 1, 1)).get_output(0)
    r0 = g.add_sub(network, g.add_prod(network, u, cos2d), g.add_prod(network, v, sin2d))
    r1 = g.add_sum(network, g.add_prod(network, v, cos2d), g.add_prod(network, u, sin2d))
    rot = network.add_concatenation([r0, r1])
    rot.axis = 2
    out = network.add_concatenation([rot.get_output(0), regs])
    out.axis = 0
    return out.get_output(0)


def _neck_res_block(network, feat, archive: cact_module.CactArchive, norm_key: str,
                    dw_key: str, pw_key: str, channels: int):
    act = g.add_silu(network, g.add_zcrmsnorm(network, feat, archive.tensor(norm_key), axis=1))
    dw = g.add_conv2d(network, act, _dw_weight_oihw(archive.tensor(dw_key), channels),
                      stride=1, pad=1, groups=channels)
    pw = g.add_pointwise_nchw(network, dw, archive.linear(pw_key))
    return g.add_sum(network, feat, pw)


def build_encoder_engine(archive: cact_module.CactArchive, cfg: MirageConfig,
                         *, verbose: bool = False) -> bytes:
    """``canvas [1, 3, 512, 512]``, ``valid_grid [2]`` -> ``encoder_memory``, ``dense_map``, ``det_map``."""
    builder, network, config = _builder(verbose)
    canvas = network.add_input("canvas", trt.float32, (1, 3, cfg.canvas, cfg.canvas))
    valid_grid = network.add_input("valid_grid", trt.int32, (2,))

    gh = network.add_slice(valid_grid, (0,), (1,), (1,)).get_output(0)
    gw = network.add_slice(valid_grid, (1,), (1,), (1,)).get_output(0)
    _, mask_256 = _grid_mask_nchw(network, gh, gw, 256)
    _, mask_128 = _grid_mask_nchw(network, gh, gw, 128)
    _, mask_64 = _grid_mask_nchw(network, gh, gw, 64)
    _, mask_32 = _grid_mask_nchw(network, gh, gw, 32)
    ok_16, mask_16 = _grid_mask_nchw(network, gh, gw, 16)
    masks_by_stride = {2: mask_256, 4: mask_128, 8: mask_64, 16: mask_32, 32: mask_16}

    walsh_f64 = g.make_walsh_matrix(cfg.dim)

    # Stem stage 0: full 3x3 stride-2 conv (3 -> 32)
    w0 = archive.tensor("stem/w0").reshape(3, 3, 3, cfg.stem_channels[0]).transpose(3, 2, 0, 1)
    feat = g.add_conv2d(network, canvas, w0, stride=2, pad=1)
    feat = g.add_zcrmsnorm(network, feat, archive.tensor("stem/norm_0/scale"), axis=1)
    feat = g.add_prod(network, feat, masks_by_stride[2])

    skips: dict[int, object] = {}
    for j in range(4):
        c_in = cfg.stem_channels[j]
        act = g.add_silu(network, feat)
        dw = g.add_conv2d(network, act, _dw_weight_oihw(archive.tensor(f"stem/dw_{j + 1}"), c_in),
                          stride=2, pad=1, groups=c_in)
        pw = g.add_pointwise_nchw(network, dw, archive.linear(f"stem/pw_{j + 1}/kernel"))
        feat = g.add_zcrmsnorm(network, pw, archive.tensor(f"stem/norm_{j + 1}/scale"), axis=1)
        stride = 2 << (j + 1)
        feat = g.add_prod(network, feat, masks_by_stride[stride])
        if stride in (8, 16):
            skips[stride] = g.add_silu(network, feat)

    x_map = g.add_silu(network, feat)  # [1, 512, 16, 16]

    # 16 convolutional body blocks
    for layer in range(cfg.body_layers):
        p = f"body_{layer}/"
        zn = g.add_zcrmsnorm(network, x_map, archive.tensor(p + "mix_norm/scale"), axis=1)
        v = g.add_conv2d(network, zn, _dw_weight_oihw(archive.tensor(p + "mix/dw_value"), cfg.dim),
                         stride=1, pad=1, groups=cfg.dim, bias=archive.tensor(p + "mix/b_value"))
        gate = g.add_conv2d(network, zn, _dw_weight_oihw(archive.tensor(p + "mix/dw_gate"), cfg.dim),
                            stride=1, pad=1, groups=cfg.dim, bias=archive.tensor(p + "mix/b_gate"))
        vg = g.add_prod(network, g.add_prod(network, v, g.add_silu(network, gate)), mask_16)
        mix_out = g.add_conv2d(network, vg, _dw_weight_oihw(archive.tensor(p + "mix/dw_down"), cfg.dim),
                               stride=1, pad=1, groups=cfg.dim)
        x_map = g.add_sum(network, x_map, g.add_prod(network, mix_out, mask_16))

        # HConvGLU on [256, 512]
        to_seq = network.add_shuffle(x_map)
        to_seq.first_transpose = (0, 2, 3, 1)
        to_seq.reshape_dims = (cfg.coarse_cells, cfg.dim)
        hm_seq = g.add_hconv_glu(
            network,
            to_seq.get_output(0),
            archive.tensor(p + "hconv_norm/scale"),
            archive.tensor(p + "hconv/gate_conv"),
            archive.tensor(p + "hconv/gate_bias"),
            archive.tensor(p + "hconv/value_conv"),
            archive.tensor(p + "hconv/out_conv"),
            walsh_f64,
        )
        to_map = network.add_shuffle(hm_seq)
        to_map.reshape_dims = (1, 16, 16, cfg.dim)
        to_map.second_transpose = (0, 3, 1, 2)
        hm = g.add_prod(network, to_map.get_output(0), mask_16)

        # GRN over valid cells
        sq_sum = network.add_reduce(
            g.add_prod(network, hm, hm), trt.ReduceOperation.SUM, (1 << 2) | (1 << 3), True
        ).get_output(0)
        r = network.add_unary(
            g.add_sum(network, sq_sum, g.add_scalar(network, 4, RMS_EPS)), trt.UnaryOperation.SQRT
        ).get_output(0)
        r_mean = network.add_reduce(r, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        nx = g.add_div(network, r, g.add_sum(network, r_mean, g.add_scalar(network, 4, RMS_EPS)))
        gamma = g.add_constant(network, (1, cfg.dim, 1, 1), archive.tensor(p + "grn/gamma"))
        beta = g.add_constant(network, (1, cfg.dim, 1, 1), archive.tensor(p + "grn/beta"))
        upd = g.add_sum(network, g.add_sum(network, hm, g.add_prod(network, g.add_prod(network, gamma, hm), nx)), beta)
        x_map = g.add_sum(network, x_map, g.add_prod(network, upd, mask_16))

    # Flatten to [256, 512] and append 4 register tokens -> [260, 512]
    x_seq_layer = network.add_shuffle(x_map)
    x_seq_layer.first_transpose = (0, 2, 3, 1)
    x_seq_layer.reshape_dims = (cfg.coarse_cells, cfg.dim)
    regs_const = g.add_constant(network, (cfg.registers, cfg.dim), archive.tensor("registers"))
    z_cat = network.add_concatenation([x_seq_layer.get_output(0), regs_const])
    z_cat.axis = 0
    z = z_cat.get_output(0)

    # [260] valid bool + float masks
    sp_ok = network.add_shuffle(ok_16)
    sp_ok.reshape_dims = (cfg.coarse_cells,)
    reg_ok = g.add_constant(network, (cfg.registers,), np.ones((cfg.registers,), dtype=bool), dtype=bool)
    v_cat = network.add_concatenation([sp_ok.get_output(0), reg_ok])
    v_cat.axis = 0
    valids_bool = v_cat.get_output(0)
    valids_key_shuf = network.add_shuffle(valids_bool)
    valids_key_shuf.reshape_dims = (1, 1, cfg.coarse_cells + cfg.registers)
    valids_key = valids_key_shuf.get_output(0)
    valids_f32_shuf = network.add_shuffle(network.add_cast(valids_bool, trt.float32).get_output(0))
    valids_f32_shuf.reshape_dims = (cfg.coarse_cells + cfg.registers, 1)
    valids_f32 = valids_f32_shuf.get_output(0)

    cos2d_np, sin2d_np = _rope2d_tables(cfg.coarse_grid, cfg.enc_rope_theta)
    cos2d = g.add_constant(network, cos2d_np.shape, cos2d_np)
    sin2d = g.add_constant(network, sin2d_np.shape, sin2d_np)
    neg_inf_3d = g.add_scalar(network, 3, -np.inf)
    attn_scale = g.add_scalar(network, 3, cfg.attn_qk_dim ** -0.5)

    level_gates = archive.tensor("level_gates")  # [12, 512]
    enc_mem = None
    seq_len = cfg.coarse_cells + cfg.registers

    for layer in range(cfg.attn_layers):
        p = f"top_{layer}/"
        z_sp = network.add_slice(z, (0, 0), (cfg.coarse_cells, cfg.dim), (1, 1)).get_output(0)
        ln = g.add_zcrmsnorm(network, z_sp, archive.tensor(f"level_norm_{layer}/scale"), axis=-1)
        contrib = g.add_prod(network, ln, g.add_constant(network, (1, cfg.dim), level_gates[layer]))
        enc_mem = contrib if enc_mem is None else g.add_sum(network, enc_mem, contrib)

        zn = g.add_zcrmsnorm(network, z, archive.tensor(p + "attn_norm/scale"), axis=-1)
        q_raw = g.add_linear(network, zn, archive.linear(p + "self_attn/q_proj/kernel"))
        k_raw = g.add_linear(network, zn, archive.linear(p + "self_attn/k_proj/kernel"))
        v_raw = g.add_linear(network, zn, archive.linear(p + "self_attn/v_proj/kernel"))

        q_sh = network.add_shuffle(q_raw)
        q_sh.reshape_dims = (seq_len, cfg.attn_heads, cfg.attn_qk_dim)
        q = g.add_zcrmsnorm(network, q_sh.get_output(0), archive.tensor(p + "self_attn/q_norm/scale"), axis=-1)
        k_sh = network.add_shuffle(k_raw)
        k_sh.reshape_dims = (seq_len, cfg.attn_kv_heads, cfg.attn_qk_dim)
        k = g.add_zcrmsnorm(network, k_sh.get_output(0), archive.tensor(p + "self_attn/k_norm/scale"), axis=-1)

        q = _apply_rope2d(network, q, cfg.attn_heads, cos2d, sin2d)
        k = _apply_rope2d(network, k, cfg.attn_kv_heads, cos2d, sin2d)

        # Transpose Q -> [4, 260, 32], K -> [1, 260, 32], V -> [1, 260, 64]
        qt = network.add_shuffle(q)
        qt.first_transpose = (1, 0, 2)
        kt = network.add_shuffle(k)
        kt.first_transpose = (1, 0, 2)
        vt = network.add_shuffle(v_raw)
        vt.reshape_dims = (1, seq_len, cfg.attn_v_dim)

        scores = network.add_matrix_multiply(
            qt.get_output(0), trt.MatrixOperation.NONE, kt.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = g.add_prod(network, scores, attn_scale)
        scores = network.add_select(valids_key, scores, neg_inf_3d).get_output(0)
        weights = g.add_softmax_last(network, scores)
        ctx = network.add_matrix_multiply(
            weights, trt.MatrixOperation.NONE, vt.get_output(0), trt.MatrixOperation.NONE
        ).get_output(0)
        ctx_sh = network.add_shuffle(ctx)
        ctx_sh.first_transpose = (1, 0, 2)
        ctx_sh.reshape_dims = (seq_len, cfg.attn_heads * cfg.attn_v_dim)

        gate = g.add_sigmoid(network, g.add_linear(network, zn, archive.linear(p + "self_attn/gate_proj/kernel")))
        gated = g.add_prod(network, ctx_sh.get_output(0), gate)
        attn_out = g.add_zcrmsnorm(
            network,
            g.add_linear(network, gated, archive.linear(p + "self_attn/out_proj/kernel")),
            archive.tensor(p + "post_attn_norm/scale"),
            axis=-1,
        )
        gate_scalar = _stable_sigmoid(float(archive.tensor(p + "attn_gate").reshape(-1)[0]))
        z = g.add_sum(
            network,
            z,
            g.add_prod(network, valids_f32, g.add_prod(network, attn_out, g.add_scalar(network, 2, gate_scalar))),
        )
        hm = g.add_hconv_glu(
            network,
            z,
            archive.tensor(p + "hconv_norm/scale"),
            archive.tensor(p + "hconv/gate_conv"),
            archive.tensor(p + "hconv/gate_bias"),
            archive.tensor(p + "hconv/value_conv"),
            archive.tensor(p + "hconv/out_conv"),
            walsh_f64,
        )
        z = g.add_sum(network, z, g.add_prod(network, valids_f32, hm))

    # Final encoder memory E: [256, 512], masked by valid spatial cells
    z_sp_final = network.add_slice(z, (0, 0), (cfg.coarse_cells, cfg.dim), (1, 1)).get_output(0)
    enc_mem = g.add_sum(network, enc_mem, g.add_zcrmsnorm(network, z_sp_final, archive.tensor("enc_norm/scale"), axis=-1))
    e_map_sh = network.add_shuffle(enc_mem)
    e_map_sh.reshape_dims = (1, 16, 16, cfg.dim)
    e_map_sh.second_transpose = (0, 3, 1, 2)
    e_map = g.add_prod(network, e_map_sh.get_output(0), mask_16)

    e_out_sh = network.add_shuffle(e_map)
    e_out_sh.first_transpose = (0, 2, 3, 1)
    e_out_sh.reshape_dims = (cfg.coarse_cells, cfg.dim)
    encoder_memory = e_out_sh.get_output(0)
    encoder_memory.name = "encoder_memory"
    network.mark_output(encoder_memory)

    # Feature-pyramid neck
    coarse = g.add_pointwise_nchw(network, e_map, archive.linear("dense/coarse/kernel"))
    t32 = g.add_sum(
        network,
        g.add_up2_nearest(network, coarse),
        g.add_pointwise_nchw(network, skips[16], archive.linear("dense/mid/kernel")),
    )
    t32 = _neck_res_block(
        network, t32, archive, "dense/neck_norm/scale", "dense/neck_dw", "dense/neck_pw/kernel", cfg.dense_dim
    )
    f64 = g.add_sum(
        network,
        g.add_up2_nearest(network, t32),
        g.add_pointwise_nchw(network, skips[8], archive.linear("dense/fine/kernel")),
    )
    for idx in range(3):
        f64 = _neck_res_block(
            network,
            f64,
            archive,
            f"dense/block_norm_{idx}/scale",
            f"dense/dw_{idx}",
            f"dense/pw_{idx}/kernel",
            cfg.dense_dim,
        )
    dm_nchw = g.add_prod(
        network,
        g.add_silu(network, g.add_zcrmsnorm(network, f64, archive.tensor("dense/final_norm/scale"), axis=1)),
        mask_64,
    )
    det_nchw = g.add_pointwise_nchw(
        network, dm_nchw, archive.linear("dense/out/kernel"), bias=archive.tensor("dense/bias")
    )

    dm_hwc = network.add_shuffle(dm_nchw)
    dm_hwc.first_transpose = (0, 2, 3, 1)
    dm_hwc.reshape_dims = (64, 64, cfg.dense_dim)
    dense_map = dm_hwc.get_output(0)
    dense_map.name = "dense_map"
    network.mark_output(dense_map)

    det_hwc = network.add_shuffle(det_nchw)
    det_hwc.first_transpose = (0, 2, 3, 1)
    det_hwc.reshape_dims = (64, 64, 10)
    det_map = det_hwc.get_output(0)
    det_map.name = "det_map"
    network.mark_output(det_map)

    return _serialize(builder, network, config, "encoder")


def build_cross_kv_engine(archive: cact_module.CactArchive, cfg: MirageConfig,
                          *, verbose: bool = False) -> bytes:
    """Build slot vectors, form ``M [352, 512]``, and project cross-attention K/V for all 8 layers."""
    builder, network, config = _builder(verbose)
    enc_mem = network.add_input("encoder_memory", trt.float32, (cfg.coarse_cells, cfg.dim))
    slot_features = network.add_input("slot_features", trt.float32, (cfg.max_slots, cfg.dense_dim + 64))
    slot_pooled = network.add_input("slot_pooled", trt.float32, (cfg.max_slots, cfg.dim))
    slot_ref_ids = network.add_input("slot_ref_ids", trt.int32, (cfg.max_slots,))

    embed_np = archive.tensor("embedding/embedding")
    embed_const = g.add_constant(network, embed_np.shape, embed_np)

    z = g.add_sum(
        network,
        g.add_linear(network, slot_features, archive.linear("slot_proj/kernel")),
        g.add_linear(network, slot_pooled, archive.linear("slot_pool/kernel")),
    )
    z = g.add_zcrmsnorm(network, z, archive.tensor("slot_norm/scale"), axis=-1)
    ref_emb = g.add_prod(
        network,
        network.add_gather(embed_const, slot_ref_ids, 0).get_output(0),
        g.add_scalar(network, 2, math.sqrt(cfg.dim)),
    )
    slots = g.add_sum(network, z, ref_emb)

    mem_cat = network.add_concatenation([enc_mem, slots])
    mem_cat.axis = 0
    memory = mem_cat.get_output(0)  # [352, 512]
    mem_len = cfg.max_memory_length

    cross_keys, cross_values = [], []
    for layer in range(cfg.dec_layers):
        ck_raw = g.add_linear(network, memory, archive.linear("dec/cross_attn/k_proj/kernel", layer))
        ck_sh = network.add_shuffle(ck_raw)
        ck_sh.reshape_dims = (mem_len, cfg.dec_q_heads, cfg.dec_qk_dim)
        ck = g.add_zcrmsnorm(network, ck_sh.get_output(0), archive.tensor("dec/cross_attn/k_norm/scale", layer), axis=-1)
        ck_t = network.add_shuffle(ck)
        ck_t.first_transpose = (1, 0, 2)
        ck_t.reshape_dims = (1, cfg.dec_q_heads, mem_len, cfg.dec_qk_dim)
        cross_keys.append(ck_t.get_output(0))

        cv_raw = g.add_linear(network, memory, archive.linear("dec/cross_attn/v_proj/kernel", layer))
        cv_sh = network.add_shuffle(cv_raw)
        cv_sh.reshape_dims = (mem_len, cfg.dec_q_heads, cfg.dec_v_dim)
        cv_sh.second_transpose = (1, 0, 2)
        cv_out = network.add_shuffle(cv_sh.get_output(0))
        cv_out.reshape_dims = (1, cfg.dec_q_heads, mem_len, cfg.dec_v_dim)
        cross_values.append(cv_out.get_output(0))

    for name, items in (("cross_key", cross_keys), ("cross_value", cross_values)):
        cat = network.add_concatenation(items)
        cat.axis = 0
        out = cat.get_output(0)
        out.name = name
        network.mark_output(out)

    return _serialize(builder, network, config, "cross_kv")


def _validate_permutation(arr: np.ndarray, dim: int, label: str) -> np.ndarray:
    if arr.shape != (dim,) or not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
        raise ValueError(f"mirage {label} must contain {dim} finite integer indices")
    idx = arr.astype(np.int64)
    if not np.array_equal(np.sort(idx), np.arange(dim, dtype=np.int64)):
        raise ValueError(f"mirage {label} must be a permutation of 0..{dim - 1}")
    return idx.astype(np.int32)


def _rope1d_tables(capacity: int, qk_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = qk_dim // 2
    pos = np.arange(capacity, dtype=np.float32)[:, None]
    inv = config_module.rope_inv_freq(theta, half, capacity - 1, "decoder")[None, :]
    angles = pos * inv
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _apply_rope1d(network, tensor, heads: int, qk_dim: int, cos_t, sin_t):
    """Apply 1D RoPE to ``[heads, qk_dim]`` using ``cos_t``, ``sin_t`` of shape ``[1, qk_dim/2]``."""
    half = qk_dim // 2
    u = network.add_slice(tensor, (0, 0), (heads, half), (1, 1)).get_output(0)
    v = network.add_slice(tensor, (0, half), (heads, half), (1, 1)).get_output(0)
    r0 = g.add_sub(network, g.add_prod(network, u, cos_t), g.add_prod(network, v, sin_t))
    r1 = g.add_sum(network, g.add_prod(network, v, cos_t), g.add_prod(network, u, sin_t))
    cat = network.add_concatenation([r0, r1])
    cat.axis = 1
    return cat.get_output(0)


def _depthwise_tap_step(network, cur_1d, prev_layer, taps_np: np.ndarray, width: int):
    """Compute 3-tap causal sum and shifted ``[1, 2, width]`` history for one layer."""
    p0 = network.add_slice(prev_layer, (0, 0, 0), (1, 1, width), (1, 1, 1)).get_output(0)
    p1 = network.add_slice(prev_layer, (0, 1, 0), (1, 1, width), (1, 1, 1)).get_output(0)
    p0_2d = network.add_shuffle(p0)
    p0_2d.reshape_dims = (1, width)
    p1_2d = network.add_shuffle(p1)
    p1_2d.reshape_dims = (1, width)

    t0 = g.add_constant(network, (1, width), taps_np[0])
    t1 = g.add_constant(network, (1, width), taps_np[1])
    t2 = g.add_constant(network, (1, width), taps_np[2])
    out = g.add_sum(
        network,
        g.add_sum(network, g.add_prod(network, t0, cur_1d), g.add_prod(network, t1, p0_2d.get_output(0))),
        g.add_prod(network, t2, p1_2d.get_output(0)),
    )
    cur_3d = network.add_shuffle(cur_1d)
    cur_3d.reshape_dims = (1, 1, width)
    next_hist = network.add_concatenation([cur_3d.get_output(0), p0])
    next_hist.axis = 1
    return out, next_hist.get_output(0)


def _kron_step(network, z_1d, wa: np.ndarray, wb: np.ndarray):
    """``(wa^T @ (z.reshape(16, 32) @ wb)).reshape(1, 512)``."""
    z_mat = network.add_shuffle(z_1d)
    z_mat.reshape_dims = (16, 32)
    wa_c = g.add_constant(network, (16, 16), wa)
    wb_c = g.add_constant(network, (32, 32), wb)
    tmp = network.add_matrix_multiply(
        z_mat.get_output(0), trt.MatrixOperation.NONE, wb_c, trt.MatrixOperation.NONE
    ).get_output(0)
    prod = network.add_matrix_multiply(
        wa_c, trt.MatrixOperation.TRANSPOSE, tmp, trt.MatrixOperation.NONE
    ).get_output(0)
    flat = network.add_shuffle(prod)
    flat.reshape_dims = (1, 512)
    return flat.get_output(0)


def build_decoder_engine(archive: cact_module.CactArchive, cfg: MirageConfig, capacity: int,
                         *, verbose: bool = False) -> bytes:
    """Single-step autoregressive Mirage decoder engine."""
    builder, network, config = _builder(verbose)
    q_width = cfg.dec_q_heads * cfg.dec_qk_dim
    k_width = cfg.dec_kv_heads * cfg.dec_qk_dim
    v_width = cfg.dec_kv_heads * cfg.dec_v_dim
    ev_hist_len = (ENGRAM_TAPS - 1) * ENGRAM_DILATION  # 9
    n_sites = len(cfg.engram_sites)
    n_tables = len(cfg.engram_orders) * cfg.engram_hashes
    mem_len = cfg.max_memory_length

    token_id = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position", trt.int32, (1,))
    engram_ids = network.add_input("engram_ids", trt.int32, (n_sites, n_tables))
    engram_valid = network.add_input("engram_valid", trt.float32, (n_sites, n_tables, 1))
    cross_key = network.add_input("cross_key", trt.float32, (cfg.dec_layers, cfg.dec_q_heads, mem_len, cfg.dec_qk_dim))
    cross_value = network.add_input("cross_value", trt.float32, (cfg.dec_layers, cfg.dec_q_heads, mem_len, cfg.dec_v_dim))
    cross_valid_i32 = network.add_input("cross_valid", trt.int32, (1, 1, 1, mem_len))
    cross_valid = network.add_cast(cross_valid_i32, trt.bool).get_output(0)
    cache_key = network.add_input("cache_key", trt.float32, (cfg.dec_layers, cfg.dec_kv_heads, capacity, cfg.dec_qk_dim))
    cache_value = network.add_input("cache_value", trt.float32, (cfg.dec_layers, cfg.dec_kv_heads, capacity, cfg.dec_v_dim))
    prev_q = network.add_input("prev_q", trt.float32, (cfg.dec_layers, cfg.dec_taps - 1, q_width))
    prev_k = network.add_input("prev_k", trt.float32, (cfg.dec_layers, cfg.dec_taps - 1, k_width))
    prev_v = network.add_input("prev_v", trt.float32, (cfg.dec_layers, cfg.dec_taps - 1, v_width))
    prev_ev = network.add_input("prev_ev", trt.float32, (n_sites, ev_hist_len, cfg.dim))

    embed_np = archive.tensor("embedding/embedding")
    embed_const = g.add_constant(network, embed_np.shape, embed_np)
    tok_emb = g.add_prod(
        network,
        network.add_gather(embed_const, token_id, 0).get_output(0),
        g.add_scalar(network, 2, math.sqrt(cfg.dim)),
    )
    lanes_cat = network.add_concatenation([tok_emb] * cfg.lanes)
    lanes_cat.axis = 0
    x_lanes = lanes_cat.get_output(0)  # [4, 512]

    # Past self-attention validity mask: arange(capacity) < position
    rows_c = g.add_constant(network, (capacity,), np.arange(capacity, dtype=np.int32), dtype=np.int32)
    past_bool = network.add_elementwise(rows_c, position, trt.ElementWiseOperation.LESS).get_output(0)
    past_valid_sh = network.add_shuffle(past_bool)
    past_valid_sh.reshape_dims = (1, 1, 1, capacity)
    past_valid = past_valid_sh.get_output(0)

    cos1d_np, sin1d_np = _rope1d_tables(capacity, cfg.dec_qk_dim, cfg.dec_rope_theta)
    cos_t = network.add_gather(g.add_constant(network, cos1d_np.shape, cos1d_np), position, 0).get_output(0)
    sin_t = network.add_gather(g.add_constant(network, sin1d_np.shape, sin1d_np), position, 0).get_output(0)

    perm1 = g.add_constant(
        network,
        (cfg.dim,),
        _validate_permutation(archive.tensor("hada_perm1"), cfg.dim, "hada_perm1"),
        dtype=np.int32,
    )
    perm2 = g.add_constant(
        network,
        (cfg.dim,),
        _validate_permutation(archive.tensor("hada_perm2"), cfg.dim, "hada_perm2"),
        dtype=np.int32,
    )

    mhc_a_pre = archive.tensor("stack/mhc_a_pre")
    mhc_a_post = archive.tensor("stack/mhc_a_post")
    mhc_a_res = archive.tensor("stack/mhc_a_res")
    mhc_b_pre = archive.tensor("stack/mhc_b_pre").reshape(cfg.dec_layers, cfg.lanes)
    mhc_b_post = archive.tensor("stack/mhc_b_post").reshape(cfg.dec_layers, cfg.lanes)
    mhc_b_res = archive.tensor("stack/mhc_b_res").reshape(cfg.dec_layers, cfg.lanes, cfg.lanes)
    mhc_phi_pre = archive.tensor("stack/mhc_phi_pre").reshape(cfg.dec_layers, cfg.lanes, cfg.lanes * cfg.dim)
    mhc_phi_post = archive.tensor("stack/mhc_phi_post").reshape(cfg.dec_layers, cfg.lanes, cfg.lanes * cfg.dim)
    mhc_phi_res = archive.tensor("stack/mhc_phi_res").reshape(cfg.dec_layers, cfg.lanes * cfg.lanes, cfg.lanes * cfg.dim)

    neg_inf_4d = g.add_scalar(network, 4, -np.inf)
    qk_scale_4d = g.add_scalar(network, 4, cfg.dec_qk_dim ** -0.5)
    gqa_group = cfg.dec_q_heads // cfg.dec_kv_heads

    new_keys, new_values = [], []
    next_qs, next_ks, next_vs = [], [], []
    next_evs: list[trt.ITensor | None] = [None] * n_sites

    for layer in range(cfg.dec_layers):
        lane = layer % cfg.lanes
        xh_sh = network.add_shuffle(x_lanes)
        xh_sh.reshape_dims = (1, cfg.lanes * cfg.dim)
        xh = g.add_rms_unit(network, xh_sh.get_output(0), axis=-1)

        # Pre/post/res mHC gates
        bias_pre = np.array([4.0 if n == lane else -4.0 for n in range(cfg.lanes)], dtype=np.float32)
        bias_post = np.array([0.0 if n == lane else -4.0 for n in range(cfg.lanes)], dtype=np.float32)
        ppre = g.add_linear(network, xh, mhc_phi_pre[layer])
        ppost = g.add_linear(network, xh, mhc_phi_post[layer])
        pres = g.add_linear(network, xh, mhc_phi_res[layer])

        h_pre_1d = g.add_sigmoid(
            network,
            g.add_sum(
                network,
                g.add_prod(network, ppre, g.add_scalar(network, 2, float(mhc_a_pre[layer]))),
                g.add_constant(network, (1, cfg.lanes), mhc_b_pre[layer] + bias_pre),
            ),
        )
        h_post_1d = g.add_prod(
            network,
            g.add_scalar(network, 2, 2.0),
            g.add_sigmoid(
                network,
                g.add_sum(
                    network,
                    g.add_prod(network, ppost, g.add_scalar(network, 2, float(mhc_a_post[layer]))),
                    g.add_constant(network, (1, cfg.lanes), mhc_b_post[layer] + bias_post),
                ),
            ),
        )
        h_pre_col = network.add_shuffle(h_pre_1d)
        h_pre_col.reshape_dims = (cfg.lanes, 1)
        h_post_col = network.add_shuffle(h_post_1d)
        h_post_col.reshape_dims = (cfg.lanes, 1)

        u = network.add_reduce(
            g.add_prod(network, h_pre_col.get_output(0), x_lanes), trt.ReduceOperation.SUM, 1 << 0, True
        ).get_output(0)  # [1, 512]

        pres_mat = network.add_shuffle(pres)
        pres_mat.reshape_dims = (cfg.lanes, cfg.lanes)
        lg = g.add_sum(
            network,
            g.add_prod(network, pres_mat.get_output(0), g.add_scalar(network, 2, float(mhc_a_res[layer]))),
            g.add_constant(network, (cfg.lanes, cfg.lanes), mhc_b_res[layer]),
        )
        r_mat = g.add_sinkhorn4x4(network, lg, iterations=20)

        x = u

        # Engram n-gram fusion at configured sites (3 and 7)
        if layer in cfg.engram_sites:
            site = cfg.engram_sites.index(layer)
            e_table_np = archive.tensor(f"engrams_{site}/embedding").reshape(n_tables * cfg.engram_slots, ENGRAM_SUB_DIM)
            e_table = g.add_constant(network, e_table_np.shape, e_table_np)
            s_ids = network.add_slice(engram_ids, (site, 0), (1, n_tables), (1, 1)).get_output(0)
            s_ids_1d = network.add_shuffle(s_ids)
            s_ids_1d.reshape_dims = (n_tables,)
            s_val = network.add_slice(engram_valid, (site, 0, 0), (1, n_tables, 1), (1, 1, 1)).get_output(0)
            s_val_2d = network.add_shuffle(s_val)
            s_val_2d.reshape_dims = (n_tables, 1)
            gathered = g.add_prod(
                network, network.add_gather(e_table, s_ids_1d.get_output(0), 0).get_output(0), s_val_2d.get_output(0)
            )
            vec_sh = network.add_shuffle(gathered)
            vec_sh.reshape_dims = (1, cfg.dim)
            vec = vec_sh.get_output(0)
            ek = g.add_linear(network, vec, archive.linear(f"engrams_{site}/key_proj/kernel"))
            ev_cur = g.add_linear(network, vec, archive.linear(f"engrams_{site}/value_proj/kernel"))

            ev_hist = network.add_slice(prev_ev, (site, 0, 0), (1, ev_hist_len, cfg.dim), (1, 1, 1)).get_output(0)
            e_taps = archive.tensor(f"engrams_{site}/taps").reshape(ENGRAM_TAPS, cfg.dim)
            ev_out = g.add_prod(network, g.add_constant(network, (1, cfg.dim), e_taps[0]), ev_cur)
            for tap_idx in range(1, ENGRAM_TAPS):
                lag = tap_idx * ENGRAM_DILATION - 1  # lags 3, 6, 9 -> indices 2, 5, 8 in prev_ev
                past_ev = network.add_slice(ev_hist, (0, lag, 0), (1, 1, cfg.dim), (1, 1, 1)).get_output(0)
                past_ev_2d = network.add_shuffle(past_ev)
                past_ev_2d.reshape_dims = (1, cfg.dim)
                ev_out = g.add_sum(
                    network,
                    ev_out,
                    g.add_prod(network, g.add_constant(network, (1, cfg.dim), e_taps[tap_idx]), past_ev_2d.get_output(0)),
                )
            ev_cur_3d = network.add_shuffle(ev_cur)
            ev_cur_3d.reshape_dims = (1, 1, cfg.dim)
            ev_keep = network.add_slice(ev_hist, (0, 0, 0), (1, ev_hist_len - 1, cfg.dim), (1, 1, 1)).get_output(0)
            next_ev_cat = network.add_concatenation([ev_cur_3d.get_output(0), ev_keep])
            next_ev_cat.axis = 1
            next_evs[site] = next_ev_cat.get_output(0)

            a_u = g.add_rms_unit(network, x, axis=-1)
            b_u = g.add_rms_unit(network, ek, axis=-1)
            dot_ab = network.add_reduce(g.add_prod(network, a_u, b_u), trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
            alpha = g.add_sigmoid(network, g.add_prod(network, dot_ab, g.add_scalar(network, 2, cfg.dim ** -0.5)))
            x = g.add_sum(network, x, g.add_prod(network, alpha, ev_out))

        # Causal self-attention with 3-tap depthwise history and GQA
        xn = g.add_zcrmsnorm(network, x, archive.tensor("dec/ZCRMSNorm_0/scale", layer), axis=-1)
        q0 = g.add_linear(network, xn, archive.linear("dec/self_attn/q_proj/kernel", layer))
        k0 = g.add_linear(network, xn, archive.linear("dec/self_attn/k_proj/kernel", layer))
        v0 = g.add_linear(network, xn, archive.linear("dec/self_attn/v_proj/kernel", layer))

        pq_l = network.add_slice(prev_q, (layer, 0, 0), (1, cfg.dec_taps - 1, q_width), (1, 1, 1)).get_output(0)
        pk_l = network.add_slice(prev_k, (layer, 0, 0), (1, cfg.dec_taps - 1, k_width), (1, 1, 1)).get_output(0)
        pv_l = network.add_slice(prev_v, (layer, 0, 0), (1, cfg.dec_taps - 1, v_width), (1, 1, 1)).get_output(0)
        qt_out, nq_l = _depthwise_tap_step(
            network, q0, pq_l, archive.tensor("dec/self_attn/q_taps", layer).reshape(cfg.dec_taps, q_width), q_width
        )
        kt_out, nk_l = _depthwise_tap_step(
            network, k0, pk_l, archive.tensor("dec/self_attn/k_taps", layer).reshape(cfg.dec_taps, k_width), k_width
        )
        vt_out, nv_l = _depthwise_tap_step(
            network, v0, pv_l, archive.tensor("dec/self_attn/v_taps", layer).reshape(cfg.dec_taps, v_width), v_width
        )
        next_qs.append(nq_l)
        next_ks.append(nk_l)
        next_vs.append(nv_l)

        q_h = network.add_shuffle(qt_out)
        q_h.reshape_dims = (cfg.dec_q_heads, cfg.dec_qk_dim)
        q_norm = g.add_zcrmsnorm(network, q_h.get_output(0), archive.tensor("dec/self_attn/q_norm/scale", layer), axis=-1)
        q_rot = _apply_rope1d(network, q_norm, cfg.dec_q_heads, cfg.dec_qk_dim, cos_t, sin_t)

        k_h = network.add_shuffle(kt_out)
        k_h.reshape_dims = (cfg.dec_kv_heads, cfg.dec_qk_dim)
        k_norm = g.add_zcrmsnorm(network, k_h.get_output(0), archive.tensor("dec/self_attn/k_norm/scale", layer), axis=-1)
        k_rot = _apply_rope1d(network, k_norm, cfg.dec_kv_heads, cfg.dec_qk_dim, cos_t, sin_t)

        k_cur_4d = network.add_shuffle(k_rot)
        k_cur_4d.reshape_dims = (1, cfg.dec_kv_heads, 1, cfg.dec_qk_dim)
        v_cur_4d = network.add_shuffle(vt_out)
        v_cur_4d.reshape_dims = (1, cfg.dec_kv_heads, 1, cfg.dec_v_dim)
        new_keys.append(k_cur_4d.get_output(0))
        new_values.append(v_cur_4d.get_output(0))

        # GQA: reshape Q to [1, 2, 4, 48] against cache K/V [1, 2, capacity, D]
        q_gqa = network.add_shuffle(q_rot)
        q_gqa.reshape_dims = (1, cfg.dec_kv_heads, gqa_group, cfg.dec_qk_dim)
        ck_past = network.add_slice(cache_key, (layer, 0, 0, 0), (1, cfg.dec_kv_heads, capacity, cfg.dec_qk_dim), (1, 1, 1, 1)).get_output(0)
        cv_past = network.add_slice(cache_value, (layer, 0, 0, 0), (1, cfg.dec_kv_heads, capacity, cfg.dec_v_dim), (1, 1, 1, 1)).get_output(0)

        past_scores = network.add_matrix_multiply(
            q_gqa.get_output(0), trt.MatrixOperation.NONE, ck_past, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        past_scores = network.add_select(past_valid, past_scores, neg_inf_4d).get_output(0)
        own_score = network.add_matrix_multiply(
            q_gqa.get_output(0), trt.MatrixOperation.NONE, k_cur_4d.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        all_scores = network.add_concatenation([past_scores, own_score])
        all_scores.axis = 3
        weights = g.add_softmax_last(network, g.add_prod(network, all_scores.get_output(0), qk_scale_4d))
        past_w = network.add_slice(weights, (0, 0, 0, 0), (1, cfg.dec_kv_heads, gqa_group, capacity), (1, 1, 1, 1)).get_output(0)
        own_w = network.add_slice(weights, (0, 0, 0, capacity), (1, cfg.dec_kv_heads, gqa_group, 1), (1, 1, 1, 1)).get_output(0)
        past_ctx = network.add_matrix_multiply(past_w, trt.MatrixOperation.NONE, cv_past, trt.MatrixOperation.NONE).get_output(0)
        own_ctx = network.add_matrix_multiply(own_w, trt.MatrixOperation.NONE, v_cur_4d.get_output(0), trt.MatrixOperation.NONE).get_output(0)
        att_sh = network.add_shuffle(g.add_sum(network, past_ctx, own_ctx))
        att_sh.reshape_dims = (1, cfg.dec_q_heads * cfg.dec_v_dim)

        sa_gate = g.add_sigmoid(network, g.add_linear(network, xn, archive.linear("dec/self_attn/gate_proj/kernel", layer)))
        sa_out = g.add_zcrmsnorm(
            network,
            g.add_linear(network, g.add_prod(network, att_sh.get_output(0), sa_gate), archive.linear("dec/self_attn/out_proj/kernel", layer)),
            archive.tensor("dec/post_attn_norm/scale", layer),
            axis=-1,
        )
        ag_scalar = _stable_sigmoid(float(archive.tensor("dec/attn_gate", layer).reshape(-1)[0]))
        x = g.add_sum(network, x, g.add_prod(network, sa_out, g.add_scalar(network, 2, ag_scalar)))

        # Visual cross-attention
        cxn = g.add_zcrmsnorm(network, x, archive.tensor("dec/cross_norm/scale", layer), axis=-1)
        cq_raw = g.add_linear(network, cxn, archive.linear("dec/cross_attn/q_proj/kernel", layer))
        cq_sh = network.add_shuffle(cq_raw)
        cq_sh.reshape_dims = (1, cfg.dec_q_heads, 1, cfg.dec_qk_dim)
        cq = g.add_zcrmsnorm(network, cq_sh.get_output(0), archive.tensor("dec/cross_attn/q_norm/scale", layer), axis=-1)
        cr_k = network.add_slice(cross_key, (layer, 0, 0, 0), (1, cfg.dec_q_heads, mem_len, cfg.dec_qk_dim), (1, 1, 1, 1)).get_output(0)
        cr_v = network.add_slice(cross_value, (layer, 0, 0, 0), (1, cfg.dec_q_heads, mem_len, cfg.dec_v_dim), (1, 1, 1, 1)).get_output(0)
        c_scores = g.add_prod(
            network,
            network.add_matrix_multiply(cq, trt.MatrixOperation.NONE, cr_k, trt.MatrixOperation.TRANSPOSE).get_output(0),
            qk_scale_4d,
        )
        c_scores = network.add_select(cross_valid, c_scores, neg_inf_4d).get_output(0)
        c_ctx = network.add_matrix_multiply(
            g.add_softmax_last(network, c_scores), trt.MatrixOperation.NONE, cr_v, trt.MatrixOperation.NONE
        ).get_output(0)
        c_ctx_sh = network.add_shuffle(c_ctx)
        c_ctx_sh.reshape_dims = (1, cfg.dec_q_heads * cfg.dec_v_dim)
        c_gate = g.add_sigmoid(network, g.add_linear(network, cxn, archive.linear("dec/cross_attn/gate_proj/kernel", layer)))
        c_out = g.add_zcrmsnorm(
            network,
            g.add_linear(network, g.add_prod(network, c_ctx_sh.get_output(0), c_gate), archive.linear("dec/cross_attn/out_proj/kernel", layer)),
            archive.tensor("dec/post_cross_norm/scale", layer),
            axis=-1,
        )
        cg_scalar = _stable_sigmoid(float(archive.tensor("dec/cross_gate", layer).reshape(-1)[0]))
        x = g.add_sum(network, x, g.add_prod(network, c_out, g.add_scalar(network, 2, cg_scalar)))

        # Learned Hadamard MLP
        hxn = g.add_zcrmsnorm(network, x, archive.tensor("dec/pre_hada_norm/scale", layer), axis=-1)
        cond_v = archive.tensor("dec/hadamard_mlp/cond_v", layer).T  # [8, 512]
        cond_u = archive.tensor("dec/hadamard_mlp/cond_u", layer).T  # [512, 8]
        r_c = g.add_softmax_last(network, g.add_linear(network, hxn, cond_v))
        cond = g.add_sum(network, g.add_scalar(network, 2, 1.0), g.add_linear(network, r_c, cond_u))

        z1 = g.add_prod(network, g.add_constant(network, (1, cfg.dim), archive.tensor("dec/hadamard_mlp/d1", layer)), hxn)
        y1 = _kron_step(
            network, z1, archive.tensor("dec/hadamard_mlp/w1a", layer), archive.tensor("dec/hadamard_mlp/w1b", layer)
        )
        y1 = network.add_gather(y1, perm1, 1).get_output(0)
        z2 = g.add_silu(
            network,
            g.add_sum(
                network,
                g.add_prod(
                    network,
                    g.add_prod(network, g.add_constant(network, (1, cfg.dim), archive.tensor("dec/hadamard_mlp/d2", layer)), cond),
                    y1,
                ),
                g.add_constant(network, (1, cfg.dim), archive.tensor("dec/hadamard_mlp/b2", layer)),
            ),
        )
        y2 = _kron_step(
            network, z2, archive.tensor("dec/hadamard_mlp/w2a", layer), archive.tensor("dec/hadamard_mlp/w2b", layer)
        )
        y2 = network.add_gather(y2, perm2, 1).get_output(0)
        z3 = g.add_prod(network, g.add_constant(network, (1, cfg.dim), archive.tensor("dec/hadamard_mlp/d3", layer)), y2)
        y3 = g.add_prod(
            network,
            _kron_step(
                network, z3, archive.tensor("dec/hadamard_mlp/w3a", layer), archive.tensor("dec/hadamard_mlp/w3b", layer)
            ),
            g.add_constant(network, (1, cfg.dim), archive.tensor("dec/hadamard_mlp/d4", layer)),
        )
        x = g.add_sum(network, x, y3)

        # mHC lane update: X = R @ X + h_post * (x - u)
        delta = g.add_sub(network, x, u)
        mixed = network.add_matrix_multiply(r_mat, trt.MatrixOperation.NONE, x_lanes, trt.MatrixOperation.NONE).get_output(0)
        x_lanes = g.add_sum(network, mixed, g.add_prod(network, h_post_col.get_output(0), delta))

    mean_lanes = network.add_reduce(x_lanes, trt.ReduceOperation.AVG, 1 << 0, True).get_output(0)
    final_h = g.add_zcrmsnorm(network, mean_lanes, archive.tensor("stack/final_norm/scale"), axis=-1)
    logits = network.add_matrix_multiply(
        final_h, trt.MatrixOperation.NONE, embed_const, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)

    for name, items in (
        ("new_key", new_keys),
        ("new_value", new_values),
        ("next_prev_q", next_qs),
        ("next_prev_k", next_ks),
        ("next_prev_v", next_vs),
        ("next_prev_ev", next_evs),
    ):
        cat = network.add_concatenation(items)
        cat.axis = 0
        out = cat.get_output(0)
        out.name = name
        network.mark_output(out)

    return _serialize(builder, network, config, "decoder")


def _runtime_config(cfg: MirageConfig, archive: cact_module.CactArchive, capacity: int,
                    precision: str) -> dict:
    tok = archive.tokenizer
    if (cfg.pad_id, cfg.eos_id, cfg.bos_id) != (tok.pad_id, tok.eos_id, tok.bos_id):
        raise ValueError(
            "mirage config.json special token IDs "
            f"(pad={cfg.pad_id}, eos={cfg.eos_id}, bos={cfg.bos_id}) do not match "
            f"mirage.cact tokenizer (pad={tok.pad_id}, eos={tok.eos_id}, bos={tok.bos_id})"
        )
    if not 2 <= capacity <= 65536:
        raise ValueError(f"mirage max_sequence_length={capacity} must be in [2, 65536]")
    max_buf_elems = 1 << 30
    for buf_name, elems in (
        ("cache_key", cfg.dec_layers * cfg.dec_kv_heads * capacity * cfg.dec_qk_dim),
        ("cache_value", cfg.dec_layers * cfg.dec_kv_heads * capacity * cfg.dec_v_dim),
        ("cross_key", cfg.dec_layers * cfg.dec_q_heads * cfg.max_memory_length * cfg.dec_qk_dim),
        ("cross_value", cfg.dec_layers * cfg.dec_q_heads * cfg.max_memory_length * cfg.dec_v_dim),
    ):
        if elems > max_buf_elems:
            raise ValueError(
                f"mirage {buf_name} element count ({elems}) exceeds runtime limit ({max_buf_elems})"
            )
    vocab_size = int(archive.record_shape("embedding/embedding")[0])
    if vocab_size > (1 << 20):
        raise ValueError(f"mirage vocab_size={vocab_size} exceeds runtime limit ({1 << 20})")
    ref_base = tok.size
    if vocab_size != ref_base + cfg.max_slots:
        raise ValueError(
            f"mirage embedding rows ({vocab_size}) must equal tokenizer size ({ref_base}) + {cfg.max_slots}"
        )
    lang_tag_start = tok.piece_id("<|en|>")
    if not 1 <= lang_tag_start <= ref_base:
        raise ValueError(f"mirage lang_tag_start={lang_tag_start} is out of range [1, {ref_base}]")
    if (
        tok.eos_id >= lang_tag_start
        or tok.eos_id in (tok.pad_id, tok.bos_id, tok.unk_id)
    ):
        raise ValueError(f"mirage eos_id={tok.eos_id} must be selectable during decoding")
    language_prefixes = {}
    for lang in SUPPORTED_LANGUAGES:
        prefix = [tok.piece_id(f"<|{lang}|>")] + tok.encode(f"<think>lang: {lang}")
        if not prefix or len(prefix) >= capacity:
            raise ValueError(
                f"mirage prefix length {len(prefix)} for {lang!r} is invalid for capacity {capacity}"
            )
        if any(not 0 <= tid < ref_base for tid in prefix):
            raise ValueError(f"mirage prefix for {lang!r} contains out-of-range token ID")
        if tok.unk_id in prefix:
            raise ValueError(
                f"mirage prefix for {lang!r} contains unknown token ID {tok.unk_id}"
            )
        if prefix[0] < lang_tag_start:
            raise ValueError(
                f"mirage language tag {prefix[0]} for {lang!r} falls below lang_tag_start={lang_tag_start}"
            )
        language_prefixes[lang] = prefix

    return {
        "precision": precision,
        "canvas": cfg.canvas,
        "dim": cfg.dim,
        "dense_dim": cfg.dense_dim,
        "coarse_grid": cfg.coarse_grid,
        "max_objects": cfg.max_objects,
        "max_text_lines": cfg.max_text_lines,
        "max_memory_length": cfg.max_memory_length,
        "dec_layers": cfg.dec_layers,
        "dec_q_heads": cfg.dec_q_heads,
        "dec_kv_heads": cfg.dec_kv_heads,
        "dec_qk_dim": cfg.dec_qk_dim,
        "dec_v_dim": cfg.dec_v_dim,
        "dec_taps": cfg.dec_taps,
        "engram_sites": list(cfg.engram_sites),
        "engram_orders": list(cfg.engram_orders),
        "engram_slots": cfg.engram_slots,
        "engram_hashes": cfg.engram_hashes,
        "engram_taps": ENGRAM_TAPS,
        "engram_dilation": ENGRAM_DILATION,
        "vocab_size": vocab_size,
        "ref_base": ref_base,
        "lang_tag_start": lang_tag_start,
        "pad_id": tok.pad_id,
        "eos_id": tok.eos_id,
        "bos_id": tok.bos_id,
        "unk_id": tok.unk_id,
        "max_sequence_length": capacity,
        "default_conf": _DEFAULT_CONF,
        "default_text_conf": _DEFAULT_TEXT_CONF,
        "language_prefixes": language_prefixes,
    }


_MAX_RUNTIME_JSON_BYTES = 1 << 20
_MAX_TOKENIZER_JSON_BYTES = 16 << 20


def _serialize_json_section(payload: dict[str, object], name: str, max_bytes: int) -> bytes:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(
            f"mirage {name} size {len(encoded)} bytes exceeds runtime limit {max_bytes}"
        )
    return encoded


def build(request, writer) -> None:
    """Build one Mirage TensorRT bundle."""
    if request.task != _TASK:
        raise ValueError(f"mirage supports only task={_TASK}")
    if request.backend != "trt":
        raise ValueError("mirage supports only backend=trt")
    precision = str(request.precision).lower()
    if precision != _PRECISION:
        raise ValueError(f"mirage supports only precision={_PRECISION}")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("mirage does not support quantized builds")
    if request.fp32_layers:
        raise NotImplementedError("mirage does not support mixed-precision layers")
    if request.max_batch_size != 1:
        raise NotImplementedError("mirage describes one image per request (max_batch_size=1)")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("mirage does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("mirage does not support context parallelism")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mirage does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mirage does not support max_prefill_tokens")
    if request.video_num_frames is not None:
        raise NotImplementedError("mirage does not support video_num_frames")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("mirage does not support MTP speculative decoding")
    if getattr(request, "graph_transform", None) is not None:
        raise NotImplementedError("mirage does not support graph_transform")

    model_dir = Path(request.model_dir)
    cfg = config_module.resolve(model_dir)
    for name, value in (("image_height", request.image_height), ("image_width", request.image_width)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"mirage {name} must be an integer, got {value!r}")
            if value != cfg.canvas:
                raise NotImplementedError(
                    f"mirage letterboxes onto a {cfg.canvas}x{cfg.canvas} canvas; {name}={value}"
                )

    capacity = cfg.max_seq_len
    if request.max_sequence_length is not None:
        if isinstance(request.max_sequence_length, bool) or not isinstance(
            request.max_sequence_length, int
        ):
            raise ValueError(
                f"mirage max_sequence_length must be an integer, got {request.max_sequence_length!r}"
            )
        capacity = request.max_sequence_length
        if not 32 <= capacity <= cfg.max_seq_len:
            raise ValueError(f"mirage max_sequence_length must be in [32, {cfg.max_seq_len}]")

    archive_path = model_dir / "mirage.cact"
    if not archive_path.is_file():
        raise FileNotFoundError(f"mirage weight archive is missing: {archive_path}")
    with cact_module.CactArchive(archive_path, cfg) as archive:
        runtime_cfg = _runtime_config(cfg, archive, capacity, precision)
        runtime_bytes = _serialize_json_section(
            runtime_cfg, "runtime.json", _MAX_RUNTIME_JSON_BYTES
        )
        tokenizer_bytes = _serialize_json_section(
            archive.tokenizer.to_json(), "tokenizer.json", _MAX_TOKENIZER_JSON_BYTES
        )
        _validate_permutation(archive.tensor("hada_perm1"), cfg.dim, "hada_perm1")
        _validate_permutation(archive.tensor("hada_perm2"), cfg.dim, "hada_perm2")

        verbose = bool(request.verbose)
        encoder_plan = build_encoder_engine(archive, cfg, verbose=verbose)
        cross_kv_plan = build_cross_kv_engine(archive, cfg, verbose=verbose)
        decoder_plan = build_decoder_engine(archive, cfg, capacity, verbose=verbose)
        archive.check_all_used(ignored_prefixes=_UNUSED_ARCHIVE_PREFIXES)

    writer.set_header(family="mirage", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", encoder_plan)
    writer.add_bytes("cross_kv.plan", cross_kv_plan)
    writer.add_bytes("decoder.plan", decoder_plan)
    writer.add_bytes("runtime.json", runtime_bytes)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
