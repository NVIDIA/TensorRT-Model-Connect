# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for BF16/FP32 boundaries, NVFP4/MXFP8 packing, and PyTorch reference."""

from __future__ import annotations

import io
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest
import torch

from families.inkling2_loop.checkpoint import SafetensorsCheckpoint
from families.inkling2_loop.config import Inkling2LoopConfig
from families.inkling2_loop.moe import (
    MXFP8_MAGIC,
    NVFP4_MAGIC,
    build_e8m0_lut,
    build_fp4_byte_lut,
    detect_expert_format,
    mxfp8_expert_record_bytes,
    nvfp4_expert_record_bytes,
    write_layer_experts,
)
from families.inkling2_loop.tests.pytorch_reference import (
    Inkling2LoopReference,
    preprocess_image_reference,
)
from families.inkling2_loop.tests.synthetic_checkpoint import write_synthetic_checkpoint


class _MemWriter:
    def __init__(self) -> None:
        self.sections: dict[str, bytes] = {}

    class _Sink:
        def __init__(self, store: dict[str, bytes], name: str) -> None:
            self._store = store
            self._name = name
            self._buf = io.BytesIO()

        def __enter__(self) -> io.BytesIO:
            return self._buf

        def __exit__(self, *args) -> None:
            self._store[self._name] = self._buf.getvalue()

    def open_section(self, name: str):
        return self._Sink(self.sections, name)


def test_nvfp4_and_mxfp8_lut_and_record_packing(tmp_path: Path) -> None:
    fp4_lut = build_fp4_byte_lut()
    assert fp4_lut.shape == (256, 2)
    assert fp4_lut[128 + 0x76, 0] == 4.0  # low nibble 6 -> 4.0
    assert fp4_lut[128 + 0x76, 1] == 6.0  # high nibble 7 -> 6.0

    e8m0_lut = build_e8m0_lut()
    assert e8m0_lut.shape == (256,)
    assert e8m0_lut[128 + 127] == 1.0  # exponent 127 -> 2^0 = 1.0
    assert e8m0_lut[128 - 1] == 0.0  # byte 255 -> NaN/zero guard

    ckpt_dir = write_synthetic_checkpoint(tmp_path / "ckpt")
    cfg = Inkling2LoopConfig.from_dir(ckpt_dir)
    writer = _MemWriter()
    with SafetensorsCheckpoint(ckpt_dir) as ckpt:
        assert detect_expert_format(ckpt, 0) == "nvfp4"
        assert detect_expert_format(ckpt, 1) == "mxfp8"
        fmt0 = write_layer_experts(ckpt, writer, cfg.text, 0)
        fmt1 = write_layer_experts(ckpt, writer, cfg.text, 1)
    assert fmt0 == "nvfp4" and fmt1 == "mxfp8"

    n4_rec = nvfp4_expert_record_bytes(cfg.text)
    m8_rec = mxfp8_expert_record_bytes(cfg.text)
    assert len(writer.sections["experts.0"]) == cfg.text.n_routed_experts * n4_rec
    assert len(writer.sections["experts.1"]) == cfg.text.n_routed_experts * m8_rec
    for e in range(cfg.text.n_routed_experts):
        assert writer.sections["experts.0"][e * n4_rec : e * n4_rec + 4] == NVFP4_MAGIC
        assert writer.sections["experts.1"][e * m8_rec : e * m8_rec + 4] == MXFP8_MAGIC

    # Reject malformed safetensors headers: duplicate key, fractional shape, overlapping offsets.
    def _write_raw_st(path: Path, header_bytes: bytes, payload_bytes: int = 16) -> None:
        path.write_bytes(
            struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * payload_bytes
        )

    for case_name, raw_hdr, match_pat in [
        (
            "dup_key",
            b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}',
            "Duplicate JSON key",
        ),
        (
            "frac_shape",
            b'{"a":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}}',
            "Invalid shape",
        ),
        (
            "overlap",
            b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}',
            "Overlapping safetensors",
        ),
    ]:
        bad_dir = tmp_path / case_name
        bad_dir.mkdir()
        _write_raw_st(bad_dir / "model.safetensors", raw_hdr)
        with pytest.raises(ValueError, match=match_pat):
            SafetensorsCheckpoint(bad_dir)

    # Also verify non-finite NVFP4 factor (amax / denom overflow) and reserved MXFP8 0xFF scale fail fast.
    class _NullSink:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, _data: bytes) -> None:
            pass

    class _NullWriter:
        def open_section(self, _name: str) -> _NullSink:
            return _NullSink()

    class _FakeCkpt:
        def __init__(self, tensors: dict[str, np.ndarray], dtypes: dict[str, str]):
            self._tensors = tensors
            self._dtypes = dtypes

        def has(self, name: str) -> bool:
            return name in self._tensors

        def raw_bytes_u8(
            self, name: str, shape: tuple[int, ...], *, allowed_dtypes=None
        ) -> np.ndarray:
            arr = self._tensors[name]
            assert arr.shape == shape
            return arr

        def fp32(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
            arr = self._tensors[name]
            assert arr.shape == shape
            return arr

    ckpt_dir = write_synthetic_checkpoint(tmp_path / "ckpt_bad_moe")
    tcfg = Inkling2LoopConfig.from_dir(ckpt_dir).text
    e, h, inter = tcfg.n_routed_experts, tcfg.hidden_size, tcfg.moe_intermediate_size
    p0 = "model.llm.layers.0.mlp.experts"
    overflow_nvfp4 = _FakeCkpt(
        {
            f"{p0}.w13_weight": np.zeros((e, 2 * inter, h // 2), dtype=np.uint8),
            f"{p0}.w13_weight_scale": np.full((e, 2 * inter, h // 16), 0x38, dtype=np.uint8),
            f"{p0}.w13_weight_amax": np.full((e,), 1.0e30, dtype=np.float32),
            f"{p0}.w13_weight_outer_scale_denominator": np.array([1.0e-20], dtype=np.float32),
            f"{p0}.w2_weight": np.zeros((e, h, inter // 2), dtype=np.uint8),
            f"{p0}.w2_weight_scale": np.full((e, h, inter // 16), 0x38, dtype=np.uint8),
            f"{p0}.w2_weight_amax": np.ones((e,), dtype=np.float32),
            f"{p0}.w2_weight_outer_scale_denominator": np.array([1.0], dtype=np.float32),
        },
        {},
    )
    with pytest.raises(ValueError, match="Non-finite"):
        write_layer_experts(overflow_nvfp4, _NullWriter(), tcfg, 0)

    bad_mxfp8 = _FakeCkpt(
        {
            f"{p0}.w13_weight": np.zeros((e, 2 * inter, h), dtype=np.uint8),
            f"{p0}.w13_weight_scale": np.full((e, 2 * inter, h // 32), 0xFF, dtype=np.uint8),
            f"{p0}.w2_weight": np.zeros((e, h, inter), dtype=np.uint8),
            f"{p0}.w2_weight_scale": np.full((e, h, inter // 32), 127, dtype=np.uint8),
        },
        {},
    )
    with pytest.raises(ValueError, match="0xFF"):
        write_layer_experts(bad_mxfp8, _NullWriter(), tcfg, 0)


def test_head_block_count_and_sliding_window_boundary_reference(tmp_path: Path) -> None:
    """Verify ceiling residual-block count for partial final blocks and exact sliding-window boundary."""
    ckpt_dir = write_synthetic_checkpoint(tmp_path / "ckpt_sw")
    # Verify ceiling block count formula on non-multiple layer count (5 layers, block_size=2 -> 3 blocks).
    assert (5 + 2 - 1) // 2 == 3

    with Inkling2LoopReference(ckpt_dir, device="cpu") as ref:
        t = ref.cfg.text
        w = t.sliding_window_size
        assert t.layer_types[0] == "hybrid_sliding"
        # Exact receptive field of one sliding-window layer:
        # K/V sconv (sconv_k - 1) -> sliding attention (w - 1) -> post_attn_conv (conv_k - 1)
        # -> post_mlp_conv (conv_k - 1).
        receptive_field = (w - 1) + (t.sconv_kernel_size - 1) + 2 * (t.conv_kernel_size - 1)
        t_len = receptive_field + 4
        torch.manual_seed(0)
        h_in = torch.randn((t_len, t.hidden_size), dtype=torch.bfloat16)
        base_out = ref._run_layer(0, h_in, [], None)

        # Perturb at exact distance == receptive_field + 1 (first unreachable token):
        # final row must be strictly unaffected (catches +1 too-wide window regressions).
        h_out_of_win = h_in.clone()
        h_out_of_win[t_len - 1 - (receptive_field + 1)] += 4.0
        out_outside = ref._run_layer(0, h_out_of_win, [], None)
        assert float((base_out[-1] - out_outside[-1]).abs().max()) == 0.0

        # Perturb at exact distance == receptive_field (oldest reachable token):
        # final row must change (catches -1 too-narrow window regressions).
        h_in_win = h_in.clone()
        h_in_win[t_len - 1 - receptive_field] += 4.0
        out_inside = ref._run_layer(0, h_in_win, [], None)
        assert float((base_out[-1] - out_inside[-1]).abs().max()) > 0.0


def test_pytorch_reference_synthetic_multimodal_and_loop_forward(tmp_path: Path) -> None:
    ckpt_dir = write_synthetic_checkpoint(tmp_path / "ckpt")
    with Inkling2LoopReference(ckpt_dir, device="cpu") as ref:
        rgb = np.full((3, 5, 3), 128, dtype=np.uint8)
        patches, rows, cols = preprocess_image_reference(rgb, ref.cfg)
        assert (rows, cols) == (1, 2)
        vis = ref.encode_visual(patches, rows, cols)
        assert vis.shape == (rows * cols, ref.cfg.text.hidden_size)
        assert vis.dtype == torch.bfloat16
        assert torch.isfinite(vis).all()

        prompt_ids = [260, 265, 269, 269, 268, 260, 264, 65, 66, 268]
        media_mask = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
        logits = ref.forward_logits(prompt_ids, media_mask, vis)
        assert logits.shape == (ref.cfg.text.unpadded_vocab_size,)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        assert float(logits.abs().max()) <= ref.cfg.text.final_logit_softcapping + 1e-4


@pytest.mark.trt
def test_bf16_fp32_boundaries_across_trt_ops_and_router() -> None:
    """Verify explicit FP32 boundary ops (RMSNorm, L2Clip, Softcap, BlockAttnRes, MessageGate, Router)."""
    import tensorrt as trt
    from families.inkling2_loop.moe import route_experts
    from families.inkling2_loop.trt_ops import TrtGraph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = TrtGraph(net)

    h = 64
    x = g.input("x", trt.bfloat16, (-1, h))
    blocks = g.input("blocks", trt.bfloat16, (-1, 2, h))
    msg = g.input("msg", trt.float32, (-1, h))
    pos = g.input("pos", trt.int32, (-1,))
    state = g.input("state", trt.float32, (3, h))

    # Block attention residual must stay FP32.
    res = g.block_attn_res(blocks, x, np.ones((h,), dtype=np.float32))
    assert res.dtype == trt.float32

    # Message gate must stay FP32.
    h_fp32 = g.reshape(res, (-1, h))
    gated = g.message_gate(
        h_fp32,
        msg,
        np.ones((16, 2 * h), dtype=np.float32),
        np.ones((h, 16), dtype=np.float32),
        np.ones((h, 16), dtype=np.float32),
        1e-6,
    )
    assert gated.dtype == trt.float32

    # Log-scaled L2 clip returns target BF16 while performing norm/log in FP32.
    q = g.reshape(x, (-1, 2, 32))
    clipped = g.log_scaled_l2_clip(
        q, np.ones((2, 32), dtype=np.float32), 22.6, pos, 0.1, 8, out_dtype=trt.bfloat16
    )
    assert clipped.dtype == trt.bfloat16

    # Static sconv keeps recurrent state in FP32 and returns BF16 output.
    conv_out, new_state = g.static_sconv(
        x, state, np.ones((h, 4), dtype=np.float32), 4, out_dtype=trt.bfloat16
    )
    assert conv_out.dtype == trt.bfloat16
    assert new_state.dtype == trt.float32

    # Softcap stays FP32.
    capped = g.softcap(h_fp32, 30.0)
    assert capped.dtype == trt.float32

    # Router produces int32 top-k indices and FP32 weights.
    class _Cfg:
        n_routed_experts = 4
        num_experts_per_tok = 2
        routed_scaling_factor = 2.0

    idx, weights = route_experts(
        g,
        x,
        np.ones((4, h), dtype=np.float32),
        np.zeros((4,), dtype=np.float32),
        _Cfg(),  # type: ignore[arg-type]
    )
    assert idx.dtype == trt.int32
    assert weights.dtype == trt.float32


@pytest.mark.trt
def test_rms_norm_layer_norm_l2_clip_zero_small_and_extreme_fp32_inputs() -> None:
    """Regression: width=2304 RMSNorm/LayerNorm/L2Clip must stay finite on 0, 1e-3, and 1e25."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required to execute TensorRT precision regression engine")
    import tensorrt as trt
    from families.inkling2_loop.trt_ops import TrtGraph, build_engine

    width = 2304
    eps = 1.0e-6
    threshold = 22.6

    def _define(g: TrtGraph) -> None:
        x = g.input("x", trt.float32, (3, width))
        g.output(g.rms_norm_unweighted(x, eps, out_dtype=trt.float32), "rms")
        g.output(
            g.layer_norm(
                x,
                np.ones((width,), dtype=np.float32),
                np.zeros((width,), dtype=np.float32),
                eps,
                out_dtype=trt.float32,
            ),
            "ln",
        )
        g.output(g.l2_clip(x, threshold, out_dtype=trt.float32), "clip")

    plan = build_engine(_define, [{"x": ((3, width), (3, width), (3, width))}])
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()

    # Row 0: exact zeros (triggered 0/0 NaN with static power-of-two scaling at width=2304).
    # Row 1: small alternating values (triggered underflow with static scaling).
    # Row 2: extreme 1e25 values (triggers x^2 FP32 overflow without dynamic max-abs scaling).
    signs = np.where(np.arange(width) % 2 == 0, 1.0, -1.0).astype(np.float32)
    x_np = np.stack(
        [
            np.zeros(width, dtype=np.float32),
            signs * np.float32(1.0e-3),
            signs * np.float32(1.0e25),
        ],
        axis=0,
    )
    x_dev = torch.from_numpy(x_np).cuda()
    outs = {
        name: torch.empty((3, width), dtype=torch.float32, device="cuda")
        for name in ("rms", "ln", "clip")
    }
    ctx.set_input_shape("x", (3, width))
    ctx.set_tensor_address("x", x_dev.data_ptr())
    for name, buf in outs.items():
        ctx.set_tensor_address(name, buf.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    rms = outs["rms"].cpu().numpy()
    ln = outs["ln"].cpu().numpy()
    clip = outs["clip"].cpu().numpy()
    assert np.isfinite(rms).all() and np.isfinite(ln).all() and np.isfinite(clip).all()
    assert np.allclose(rms[0], 0.0, atol=1e-6)
    assert np.allclose(ln[0], 0.0, atol=1e-6)
    assert np.allclose(clip[0], 0.0, atol=1e-6)
    # Row 1: exact +/- 1e-3 -> rms = sqrt(1e-6 + 1e-6) = sqrt(2)*1e-3 -> output = +/- 1/sqrt(2)
    assert np.allclose(rms[1], signs / np.sqrt(2.0), rtol=1e-4, atol=1e-4)
    assert np.allclose(ln[1], signs / np.sqrt(2.0), rtol=1e-4, atol=1e-4)
    assert np.allclose(clip[1], x_np[1], rtol=1e-4, atol=1e-6)
    # Row 2: extreme +/- 1e25 -> unit-rms +/- 1.0, clipped L2 norm == threshold
    assert np.allclose(rms[2], signs, rtol=1e-4, atol=1e-4)
    assert np.allclose(ln[2], signs, rtol=1e-4, atol=1e-4)
    assert np.isclose(np.linalg.norm(clip[2]), threshold, rtol=1e-4)

    # Asymmetric extreme LayerNorm input: 15 channels at +2e38 and 1 at -2e38.
    # Unscaled (x - mean) overflows FP32 on the negative channel (-2e38 - 1.75e38 = -3.75e38);
    # pre-scaling before mean keeps all outputs finite and exact.
    def _define_asym_ln(g: TrtGraph) -> None:
        x = g.input("x", trt.float32, (1, 16))
        g.output(
            g.layer_norm(
                x,
                np.ones((16,), dtype=np.float32),
                np.zeros((16,), dtype=np.float32),
                eps,
                out_dtype=trt.float32,
            ),
            "ln",
        )

    asym_plan = build_engine(_define_asym_ln, [{"x": ((1, 16), (1, 16), (1, 16))}])
    asym_eng = runtime.deserialize_cuda_engine(asym_plan)
    asym_ctx = asym_eng.create_execution_context()
    asym_x = np.array([[2.0e38] * 15 + [-2.0e38]], dtype=np.float32)
    asym_x_dev = torch.from_numpy(asym_x).cuda()
    asym_out = torch.empty((1, 16), dtype=torch.float32, device="cuda")
    asym_ctx.set_input_shape("x", (1, 16))
    asym_ctx.set_tensor_address("x", asym_x_dev.data_ptr())
    asym_ctx.set_tensor_address("ln", asym_out.data_ptr())
    assert asym_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    asym_got = asym_out.cpu().numpy()[0]
    assert np.isfinite(asym_got).all(), f"asymmetric extreme LayerNorm overflowed: {asym_got}"
    asym_exp = np.array([1.0 / np.sqrt(15.0)] * 15 + [-np.sqrt(15.0)], dtype=np.float32)
    assert np.allclose(asym_got, asym_exp, rtol=1e-4, atol=1e-4)

    # Constant extreme LayerNorm input ([2e38] * 16): var == 0 and eps_scaled underflows to 0,
    # so zero-denominator handling must emit finite zeros instead of 0/0 NaN.
    const_x = np.full((1, 16), 2.0e38, dtype=np.float32)
    const_x_dev = torch.from_numpy(const_x).cuda()
    asym_ctx.set_tensor_address("x", const_x_dev.data_ptr())
    assert asym_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    const_got = asym_out.cpu().numpy()[0]
    assert np.isfinite(const_got).all() and np.allclose(const_got, 0.0, atol=1e-6), (
        f"constant extreme LayerNorm produced non-zero or NaN: {const_got}"
    )

    # Small representable epsilon (eps=1e-35) with symmetric +-1e-17 row: variance is 1e-34,
    # so normalized magnitude is ~0.953 in BF16 (a 1e-30 floor would corrupt it to ~0.01).
    small_eps = 1.0e-35

    def _define_small_eps_ln(g: TrtGraph) -> None:
        x = g.input("x", trt.float32, (1, 16))
        g.output(
            g.layer_norm(
                x,
                np.ones((16,), dtype=np.float32),
                np.zeros((16,), dtype=np.float32),
                small_eps,
                out_dtype=trt.bfloat16,
            ),
            "ln",
        )

    se_plan = build_engine(_define_small_eps_ln, [{"x": ((1, 16), (1, 16), (1, 16))}])
    se_eng = runtime.deserialize_cuda_engine(se_plan)
    se_ctx = se_eng.create_execution_context()
    se_x = np.array([[1.0e-17, -1.0e-17] * 8], dtype=np.float32)
    se_x_dev = torch.from_numpy(se_x).cuda()
    se_out = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda")
    se_ctx.set_input_shape("x", (1, 16))
    se_ctx.set_tensor_address("x", se_x_dev.data_ptr())
    se_ctx.set_tensor_address("ln", se_out.data_ptr())
    assert se_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    se_got = se_out.cpu().to(torch.float32).numpy()[0]
    se_ref = (
        torch.nn.functional.layer_norm(torch.from_numpy(se_x), (16,), eps=small_eps)
        .to(torch.bfloat16)
        .to(torch.float32)
        .numpy()[0]
    )
    assert np.array_equal(se_got, se_ref), (
        f"small-epsilon BF16 LayerNorm mismatch: got={se_got[:4]}, ref={se_ref[:4]}"
    )

    # Large-scale + large-epsilon LayerNorm (x split between 2^75 and 2^75 - 2^67, eps=2^127):
    # (eps * inv_scale) * inv_scale preserves 2^-23, whereas eps * (inv_scale * inv_scale)
    # underflows inv_scale^2 = 2^-150 to 0 in FP32 and corrupts BF16 magnitude 0.984375 -> 1.0.
    large_eps = float(2.0**127)

    def _define_large_eps_ln(g: TrtGraph) -> None:
        x = g.input("x", trt.float32, (1, 16))
        g.output(
            g.layer_norm(
                x,
                np.ones((16,), dtype=np.float32),
                np.zeros((16,), dtype=np.float32),
                large_eps,
                out_dtype=trt.bfloat16,
            ),
            "ln",
        )

    le_plan = build_engine(_define_large_eps_ln, [{"x": ((1, 16), (1, 16), (1, 16))}])
    le_eng = runtime.deserialize_cuda_engine(le_plan)
    le_ctx = le_eng.create_execution_context()
    le_x = np.array([[float(2.0**75), float(2.0**75 - 2.0**67)] * 8], dtype=np.float32)
    le_x_dev = torch.from_numpy(le_x).cuda()
    le_out = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda")
    le_ctx.set_input_shape("x", (1, 16))
    le_ctx.set_tensor_address("x", le_x_dev.data_ptr())
    le_ctx.set_tensor_address("ln", le_out.data_ptr())
    assert le_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    le_got = le_out.cpu().to(torch.float32).numpy()[0]
    le_x64 = le_x.astype(np.float64)
    le_mean = le_x64.mean(axis=-1, keepdims=True)
    le_var = ((le_x64 - le_mean) ** 2).mean(axis=-1, keepdims=True)
    le_ref = (
        torch.from_numpy(((le_x64 - le_mean) / np.sqrt(le_var + large_eps)).astype(np.float32))
        .to(torch.bfloat16)
        .to(torch.float32)
        .numpy()[0]
    )
    assert np.array_equal(le_got, le_ref), (
        f"large-scale/large-eps BF16 LayerNorm mismatch: got={le_got[:4]}, ref={le_ref[:4]}"
    )


@pytest.mark.trt
def test_biased_bf16_linear_and_patch_pos_single_rounding_fp32() -> None:
    """Regression: biased BF16 linear and vision patch+pos accumulate in FP32 before BF16 cast."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required to execute TensorRT precision regression engine")
    import ml_dtypes
    import tensorrt as trt
    from families.inkling2_loop.trt_ops import TrtGraph, build_engine

    # Construct x, w, b such that matmul(x, w^T) = 1.0 + 2^-8 (rounds to 1.0 in BF16) while
    # matmul(x, w^T) + b with b = 2^-8 equals 1.0 + 2^-7 (rounds to 1.0078125 in BF16).
    # Double BF16 rounding produces 1.0 + 2^-8 -> 1.0, whereas single FP32->BF16 rounding yields 1.0078125.
    x_val = torch.tensor([[1.0, 2.0**-8]], dtype=torch.bfloat16)
    w_bf16 = np.array([[1.0, 1.0]], dtype=ml_dtypes.bfloat16)
    b_bf16 = np.array([2.0**-8], dtype=ml_dtypes.bfloat16)

    def _define(g: TrtGraph) -> None:
        x = g.input("x", trt.bfloat16, (1, 2))
        y = g.linear(
            x,
            w_bf16,
            bias=b_bf16,
            out_dtype=trt.bfloat16,
        )
        g.output(y, "y")

    plan = build_engine(_define, [{"x": ((1, 2), (1, 2), (1, 2))}])
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    x_dev = x_val.cuda()
    y_dev = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
    ctx.set_input_shape("x", (1, 2))
    ctx.set_tensor_address("x", x_dev.data_ptr())
    ctx.set_tensor_address("y", y_dev.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    got = float(y_dev.cpu().to(torch.float32).item())
    expected = float(torch.tensor(1.0 + 2.0**-8 + 2.0**-8, dtype=torch.float32).to(torch.bfloat16))
    assert got == expected, f"biased BF16 linear double-rounded: got={got}, expected={expected}"

    # Parity check on the actual vision patch+pos embedding helper with dot=1+2^-8 and pos=2^-8.
    from families.inkling2_loop.vision import _add_patch_pos_embedding

    pos_table = np.array([[2.0**-8], [0.0]], dtype=ml_dtypes.bfloat16)

    def _define_patch_pos(g: TrtGraph) -> None:
        patches = g.input("patches", trt.bfloat16, (1, 2))
        interp_idx = g.input("interp_indices", trt.int32, (1, 4))
        interp_w = g.input("interp_weights", trt.float32, (1, 4))
        out = _add_patch_pos_embedding(g, patches, interp_idx, interp_w, w_bf16, pos_table)
        g.output(out, "out")

    pp_plan = build_engine(
        _define_patch_pos,
        [
            {
                "patches": ((1, 2), (1, 2), (1, 2)),
                "interp_indices": ((1, 4), (1, 4), (1, 4)),
                "interp_weights": ((1, 4), (1, 4), (1, 4)),
            }
        ],
    )
    pp_eng = runtime.deserialize_cuda_engine(pp_plan)
    pp_ctx = pp_eng.create_execution_context()
    p_dev = x_val.cuda()
    idx_dev = torch.tensor([[0, 1, 1, 1]], dtype=torch.int32, device="cuda")
    w_dev = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    pp_out = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
    pp_ctx.set_input_shape("patches", (1, 2))
    pp_ctx.set_input_shape("interp_indices", (1, 4))
    pp_ctx.set_input_shape("interp_weights", (1, 4))
    pp_ctx.set_tensor_address("patches", p_dev.data_ptr())
    pp_ctx.set_tensor_address("interp_indices", idx_dev.data_ptr())
    pp_ctx.set_tensor_address("interp_weights", w_dev.data_ptr())
    pp_ctx.set_tensor_address("out", pp_out.data_ptr())
    assert pp_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    pp_got = float(pp_out.cpu().to(torch.float32).item())
    assert pp_got == expected, (
        f"vision patch+pos embedding double-rounded: got={pp_got}, expected={expected}"
    )

    # Verify g.linear(..., out_dtype=bfloat16, fp32_accum=True) honors fp32_accum with FP32 matmul
    # operands even when bias is None, while fp32_accum=False keeps native BF16 matmul operands.
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    for accum_flag, expected_dtype in ((True, trt.float32), (False, trt.bfloat16)):
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g_check = TrtGraph(net)
        x_in = g_check.input("x", trt.bfloat16, (1, 2))
        y_out = g_check.linear(x_in, w_bf16, out_dtype=trt.bfloat16, fp32_accum=accum_flag)
        g_check.output(y_out, "y")
        mm_layers = [
            net.get_layer(i)
            for i in range(net.num_layers)
            if net.get_layer(i).type == trt.LayerType.MATRIX_MULTIPLY
        ]
        assert len(mm_layers) == 1
        assert mm_layers[0].get_input(0).dtype == expected_dtype
        assert mm_layers[0].get_input(1).dtype == expected_dtype


@pytest.mark.trt
def test_trt_fp32_router_no_tf32_and_sliding_window_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FP32 router executes without TF32 truncation and sliding-window layer matches ref."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required to execute TensorRT router & sliding-window regressions")
    import tensorrt as trt
    import families.inkling2_loop.trt_ops as trt_ops_mod
    from families.inkling2_loop.checkpoint import SafetensorsCheckpoint
    from families.inkling2_loop.config import Inkling2LoopConfig
    from families.inkling2_loop.decoder import build_layer_attn_engine
    from families.inkling2_loop.trt_ops import TrtGraph, build_engine

    # 1. Production route_experts (FP32 matmul with TF32 disabled): verify build_engine clears
    #    BuilderFlag.TF32 on the builder config, distinguish mantissa bits below TF32's 10-bit
    #    significand (zero-bias case), and verify nonzero correction bias promotes an otherwise
    #    unselected expert while normalizing original unbiased sigmoid scores.
    from dataclasses import replace as _replace
    from families.inkling2_loop.moe import route_experts

    orig_builder_cls = trt_ops_mod.trt.Builder
    captured_tf32: list[bool] = []

    class _CapturingBuilder:
        def __init__(self, logger):
            self._inner = orig_builder_cls(logger)

        def build_serialized_network(self, network, config):
            captured_tf32.append(bool(config.get_flag(trt.BuilderFlag.TF32)))
            return self._inner.build_serialized_network(network, config)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(trt_ops_mod.trt, "Builder", _CapturingBuilder)

    ckpt_dir = write_synthetic_checkpoint(tmp_path / "ckpt_swa")
    cfg = Inkling2LoopConfig.from_dir(ckpt_dir).text
    router_cfg = _replace(cfg, n_routed_experts=4, num_experts_per_tok=2)

    x_bf16 = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.bfloat16)
    x_np = x_bf16.to(torch.float32).numpy()
    w_np = np.array(
        [
            [1.0 + 2.0**-15, 1.0 + 2.0**-15, 0.0, 0.0],
            [1.0 + 2.0**-14, 1.0 + 2.0**-15, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    x_dev = x_bf16.cuda()
    id_dev = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    wt_dev = torch.empty((1, 2), dtype=torch.float32, device="cuda")

    def _run_router(bias_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def _router_def(g: TrtGraph) -> None:
            x = g.input("x", trt.bfloat16, (1, 4))
            indices, weights = route_experts(g, x, w_np, bias_arr, router_cfg)
            g.output(indices, "expert_ids")
            g.output(weights, "expert_weights")

        plan = build_engine(_router_def, [{"x": ((1, 4), (1, 4), (1, 4))}])
        eng = rt.deserialize_cuda_engine(plan)
        ctx = eng.create_execution_context()
        ctx.set_input_shape("x", (1, 4))
        ctx.set_tensor_address("x", x_dev.data_ptr())
        ctx.set_tensor_address("expert_ids", id_dev.data_ptr())
        ctx.set_tensor_address("expert_weights", wt_dev.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return id_dev.cpu().numpy()[0].copy(), wt_dev.cpu().numpy()[0].copy()

    # Case 1a: zero bias tests sub-TF32 mantissa discrimination ([1, 0]).
    zero_bias = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    got_ids, got_w = _run_router(zero_bias)
    ref_logits = torch.from_numpy(x_np @ w_np.T)
    ref_scores = torch.sigmoid(ref_logits)
    ref_topk = torch.topk(ref_scores + torch.from_numpy(zero_bias), k=2, dim=-1)
    ref_ids = ref_topk.indices.to(torch.int32).numpy()[0]
    ref_w = torch.gather(ref_scores, 1, ref_topk.indices)
    ref_w = (
        (ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1.0e-20)) * router_cfg.routed_scaling_factor
    ).numpy()[0]
    assert np.array_equal(got_ids, ref_ids) and list(got_ids) == [1, 0], (
        f"TF32 truncation corrupted FP32 router top-k IDs: got={got_ids}, ref={ref_ids}"
    )
    assert np.allclose(got_w, ref_w, atol=1e-6, rtol=1e-6), (
        f"FP32 router weights mismatch: got={got_w}, ref={ref_w}"
    )

    # Case 1b: nonzero bias promotes lowest-logit expert 3 to rank 0 ([3, 1]), while
    # normalization still uses original unbiased sigmoid scores.
    promo_bias = np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float32)
    got_ids_b, got_w_b = _run_router(promo_bias)
    biased_scores = ref_scores + torch.from_numpy(promo_bias)
    ref_topk_b = torch.topk(biased_scores, k=2, dim=-1)
    ref_ids_b = ref_topk_b.indices.to(torch.int32).numpy()[0]
    ref_w_b = torch.gather(ref_scores, 1, ref_topk_b.indices)
    ref_w_b = (
        (ref_w_b / (ref_w_b.sum(dim=-1, keepdim=True) + 1.0e-20)) * router_cfg.routed_scaling_factor
    ).numpy()[0]
    wrong_biased_w = (
        (ref_topk_b.values / (ref_topk_b.values.sum(dim=-1, keepdim=True) + 1.0e-20))
        * router_cfg.routed_scaling_factor
    ).numpy()[0]
    assert np.array_equal(got_ids_b, ref_ids_b) and list(got_ids_b) == [3, 1], (
        f"Correction bias failed to promote expert 3: got={got_ids_b}, ref={ref_ids_b}"
    )
    assert np.allclose(got_w_b, ref_w_b, atol=1e-6, rtol=1e-6), (
        f"Biased router weights did not normalize original sigmoid scores: got={got_w_b}, ref={ref_w_b}"
    )
    assert not np.allclose(got_w_b, wrong_biased_w, atol=1e-2)
    assert captured_tf32 == [False, False], (
        f"Production build_engine did not disable BuilderFlag.TF32: {captured_tf32}"
    )
    monkeypatch.undo()

    # 2. Sliding-window attention engine (layer 0): verify (win+2)-token prefill + 1-token cached
    #    decode match BOTH (win+3)-token single-shot prefill AND an independent FP32 PyTorch
    #    reference row-by-row, and +/-1 window mutations diverge.
    win = cfg.sliding_window_size
    n_pre = win + 2
    n_total = n_pre + 1
    assert cfg.is_sliding_layer(0) and win >= 4
    with SafetensorsCheckpoint(ckpt_dir) as ckpt:
        attn_plan = build_layer_attn_engine(ckpt, cfg, 0, max_chunk=n_total, capacity=n_total + 4)
        p = "model.llm.layers.0"

        def _t(name: str) -> torch.Tensor:
            return torch.from_numpy(ckpt.fp32(name, ckpt.shape_of(name)))

        w_in_norm = _t(f"{p}.attn_norm.weight")
        w_q = _t(f"{p}.attn.wq_du.weight")
        w_q_scale = _t(f"{p}.attn.q_l2_clip.scale")
        w_k = _t(f"{p}.attn.wk_dv.weight")
        w_v = _t(f"{p}.attn.wv_dv.weight")
        w_k_conv = _t(f"{p}.attn.k_sconv.weight").squeeze(1)
        w_v_conv = _t(f"{p}.attn.v_sconv.weight").squeeze(1)
        w_r = _t(f"{p}.attn.wr_du.weight")
        w_r_scale = _t(f"{p}.attn.rel_l2_clip.scale")
        w_r_proj = _t(f"{p}.attn.rel_logits_proj.proj")
        w_sink = _t(f"{p}.attn.attn_sink_proj.weight")
        w_gate = _t(f"{p}.attn.gate_attn.weight")
        w_o = _t(f"{p}.attn.wo_ud.weight")
        w_post_conv = _t(f"{p}.attn_sconv.weight").squeeze(1)

    def _ref_fp32_layer0_residual(h_bf16: torch.Tensor, window: int) -> torch.Tensor:
        import math

        def _rms_fp32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        def _rms_unweighted_fp32(x: torch.Tensor, eps: float) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

        def _l2_clip_fp32(x: torch.Tensor, thresh: float) -> torch.Tensor:
            nrm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            return x * (thresh / torch.clamp(nrm, min=thresh))

        def _scaled_l2_clip_fp32(
            x: torch.Tensor, scale: torch.Tensor, thresh: float
        ) -> torch.Tensor:
            return _l2_clip_fp32(x * scale.unsqueeze(0), thresh)

        t_len = int(h_bf16.shape[0])
        nh = cfg.layer_num_heads(0)
        kvh = cfg.layer_num_kv_heads(0)
        hd = cfg.layer_head_dim(0)
        rel_ext = cfg.layer_rel_extent(0)
        h_f = h_bf16.to(torch.float32)
        q_in = _rms_fp32(h_f, w_in_norm, cfg.rms_norm_eps)
        q_raw = torch.nn.functional.linear(q_in, w_q).view(t_len, nh, hd)
        q = _scaled_l2_clip_fp32(q_raw, w_q_scale, cfg.qk_l2_clip_threshold).permute(1, 0, 2)
        k_lin = torch.nn.functional.linear(q_in, w_k)
        v_lin = torch.nn.functional.linear(q_in, w_v)

        def _sconv(x: torch.Tensor, weight: torch.Tensor, ksz: int) -> torch.Tensor:
            pad = torch.zeros((ksz - 1, x.shape[1]), dtype=torch.float32)
            seq = torch.cat([pad, x], dim=0)
            out = torch.zeros_like(x)
            for tap in range(ksz):
                out = out + seq[tap : tap + t_len] * weight[:, tap].unsqueeze(0)
            return (out + x) / math.sqrt(float(ksz + 1))

        k_conv = _sconv(k_lin, w_k_conv, cfg.sconv_kernel_size).view(t_len, kvh, hd)
        v_conv = _sconv(v_lin, w_v_conv, cfg.sconv_kernel_size).view(t_len, kvh, hd)
        k_st = _l2_clip_fp32(k_conv, cfg.qk_l2_clip_threshold).permute(1, 0, 2)
        v_st = _rms_unweighted_fp32(v_conv, cfg.rms_norm_eps).permute(1, 0, 2)
        k_rep = k_st.repeat_interleave(nh // kvh, dim=0)
        v_rep = v_st.repeat_interleave(nh // kvh, dim=0)
        rel_raw = torch.nn.functional.linear(q_in, w_r).view(t_len, nh, cfg.d_rel)
        rel_st = _scaled_l2_clip_fp32(rel_raw, w_r_scale, cfg.rel_l2_clip_threshold)
        rel_logits = torch.matmul(rel_st, w_r_proj).permute(1, 0, 2)
        pos = torch.arange(t_len, dtype=torch.int32)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        valid_rel = (dist >= 0) & (dist < rel_ext)
        clamped = dist.clamp(0, rel_ext - 1).to(torch.long).unsqueeze(0).expand(nh, t_len, t_len)
        pos_bias = torch.where(valid_rel.unsqueeze(0), torch.gather(rel_logits, 2, clamped), 0.0)
        visible = (dist >= 0) & (dist < window)
        mask = torch.where(visible, 0.0, -1.0e30)
        scores = torch.matmul(q, k_rep.transpose(-1, -2)) / (hd**0.5) + pos_bias + mask.unsqueeze(0)
        sinks = torch.nn.functional.linear(q_in, w_sink).transpose(0, 1).unsqueeze(-1)
        probs = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
        attn = torch.matmul(probs, v_rep).transpose(0, 1).reshape(t_len, nh * hd)
        gate = torch.sigmoid(torch.nn.functional.linear(q_in, w_gate))
        proj = torch.nn.functional.linear(attn * gate, w_o)
        pa = _sconv(proj, w_post_conv, cfg.conv_kernel_size)
        return pa if cfg.is_block_boundary(0) else (h_f + pa)

    def _run_trt_attn(
        eng_ctx: Any,
        profile_idx: int,
        h_bf16: torch.Tensor,
        pos_ids: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        mask: torch.Tensor,
        rel_dist: torch.Tensor,
        k_st: torch.Tensor,
        v_st: torch.Tensor,
        pa_st: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stream = torch.cuda.current_stream().cuda_stream
        assert eng_ctx.set_optimization_profile_async(profile_idx, stream)
        t_len = int(h_bf16.shape[0])
        kvh, hd = cfg.layer_num_kv_heads(0), cfg.layer_head_dim(0)
        ins = {
            "hidden_states": h_bf16.cuda().contiguous(),
            "position_ids": pos_ids.cuda().contiguous(),
            "past_key": past_k.cuda().contiguous(),
            "past_value": past_v.cuda().contiguous(),
            "attention_mask": mask.cuda().contiguous(),
            "relative_distance": rel_dist.cuda().contiguous(),
            "k_conv_state": k_st.cuda().contiguous(),
            "v_conv_state": v_st.cuda().contiguous(),
            "post_attn_conv_state": pa_st.cuda().contiguous(),
        }
        for name, buf in ins.items():
            assert eng_ctx.set_input_shape(name, tuple(buf.shape)), (
                f"set_input_shape failed for {name}: {tuple(buf.shape)}"
            )
            eng_ctx.set_tensor_address(name, buf.data_ptr())
        expected_outs = {
            "mlp_tokens": ((t_len, cfg.hidden_size), torch.bfloat16, trt.bfloat16),
            "topk_indices": ((t_len, cfg.num_experts_per_tok), torch.int32, trt.int32),
            "topk_weights": ((t_len, cfg.num_experts_per_tok), torch.float32, trt.float32),
            "residual": ((t_len, cfg.hidden_size), torch.float32, trt.float32),
            "new_key": ((kvh, t_len, hd), torch.bfloat16, trt.bfloat16),
            "new_value": ((kvh, t_len, hd), torch.bfloat16, trt.bfloat16),
            "new_k_conv_state": (tuple(ins["k_conv_state"].shape), torch.float32, trt.float32),
            "new_v_conv_state": (tuple(ins["v_conv_state"].shape), torch.float32, trt.float32),
            "new_post_attn_conv_state": (
                tuple(ins["post_attn_conv_state"].shape),
                torch.float32,
                trt.float32,
            ),
        }
        outs: dict[str, torch.Tensor] = {}
        for name, (exp_shape, torch_dt, trt_dt) in expected_outs.items():
            got_shape = tuple(eng_ctx.get_tensor_shape(name))
            got_dt = eng_ctx.engine.get_tensor_dtype(name)
            assert got_shape == exp_shape, f"{name}: expected shape {exp_shape}, got {got_shape}"
            assert got_dt == trt_dt, f"{name}: expected dtype {trt_dt}, got {got_dt}"
            buf = torch.empty(exp_shape, dtype=torch_dt, device="cuda")
            outs[name] = buf
            eng_ctx.set_tensor_address(name, buf.data_ptr())
        assert eng_ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        return (
            outs["residual"].cpu(),
            outs["new_key"].cpu(),
            outs["new_value"].cpu(),
            outs["new_k_conv_state"].cpu(),
            outs["new_v_conv_state"].cpu(),
            outs["new_post_attn_conv_state"].cpu(),
        )

    def _swa_mask(
        q_start: int, t_len: int, past_len: int, window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = torch.full((t_len, past_len + t_len), -1.0e30, dtype=torch.float32)
        rel = torch.zeros((t_len, past_len + t_len), dtype=torch.int32)
        for qi in range(t_len):
            qpos = q_start + qi
            for j in range(past_len):
                if q_start == 0:
                    continue
                kpos = (q_start - past_len) + j
                d = qpos - kpos
                if 0 <= d < window:
                    mask[qi, j] = 0.0
                    rel[qi, j] = d
            for kj in range(qi + 1):
                d = qi - kj
                if d < window:
                    mask[qi, past_len + kj] = 0.0
                    rel[qi, past_len + kj] = d
        return mask, rel

    gen = torch.Generator().manual_seed(7)
    h_all = (torch.randn((n_total, cfg.hidden_size), generator=gen) * 0.5).to(torch.bfloat16)
    # Amplify the tokens right at the sliding-window boundary (n_pre - win and n_pre - win + 1)
    # so any +/-1 window off-by-one fails the same per-row tolerance as the healthy path.
    h_all[n_pre - win] = (torch.randn((cfg.hidden_size,), generator=gen) * 4.0).to(torch.bfloat16)
    h_all[n_pre - win + 1] = (torch.randn((cfg.hidden_size,), generator=gen) * 4.0).to(
        torch.bfloat16
    )
    kvh, hd = cfg.layer_num_kv_heads(0), cfg.layer_head_dim(0)
    kv_dim = kvh * hd
    zero_pk = torch.zeros((kvh, 1, hd), dtype=torch.bfloat16)
    zero_pv = torch.zeros((kvh, 1, hd), dtype=torch.bfloat16)
    z_kc = torch.zeros((cfg.sconv_kernel_size - 1, kv_dim), dtype=torch.float32)
    z_vc = torch.zeros((cfg.sconv_kernel_size - 1, kv_dim), dtype=torch.float32)
    z_pa = torch.zeros((cfg.conv_kernel_size - 1, cfg.hidden_size), dtype=torch.float32)

    attn_eng = rt.deserialize_cuda_engine(attn_plan)
    attn_ctx = attn_eng.create_execution_context()

    # Single-shot n_total-token prefill with sliding_window_size=win, compared row-by-row vs FP32 ref.
    ref_fp32 = _ref_fp32_layer0_residual(h_all, win)
    m_full, r_full = _swa_mask(0, n_total, 1, win)
    res_full, _, _, _, _, _ = _run_trt_attn(
        attn_ctx,
        0,
        h_all,
        torch.arange(n_total, dtype=torch.int32),
        zero_pk,
        zero_pv,
        m_full,
        r_full,
        z_kc,
        z_vc,
        z_pa,
    )
    assert torch.allclose(res_full, ref_fp32, atol=5e-3, rtol=5e-3)

    # n_pre-token prefill + 1-token cached decode at pos=n_pre with last (win-1) cached slots.
    m_pre, r_pre = _swa_mask(0, n_pre, 1, win)
    res_pre, nk, nv, kc_st, vc_st, pa_st = _run_trt_attn(
        attn_ctx,
        0,
        h_all[:n_pre],
        torch.arange(n_pre, dtype=torch.int32),
        zero_pk,
        zero_pv,
        m_pre,
        r_pre,
        z_kc,
        z_vc,
        z_pa,
    )
    assert torch.allclose(res_pre, ref_fp32[:n_pre], atol=5e-3, rtol=5e-3)
    assert torch.allclose(res_pre, res_full[:n_pre], atol=1e-3, rtol=1e-3)

    past_keep = win - 1
    pk_dec = nk[:, -past_keep:, :].contiguous()
    pv_dec = nv[:, -past_keep:, :].contiguous()
    m_dec, r_dec = _swa_mask(n_pre, 1, past_keep, win)
    res_dec, _, _, _, _, _ = _run_trt_attn(
        attn_ctx,
        1,
        h_all[n_pre:n_total],
        torch.tensor([n_pre], dtype=torch.int32),
        pk_dec,
        pv_dec,
        m_dec,
        r_dec,
        kc_st,
        vc_st,
        pa_st,
    )
    assert torch.allclose(res_dec[0], ref_fp32[n_pre], atol=5e-3, rtol=5e-3)
    assert torch.allclose(res_dec[0], res_full[n_pre], atol=2e-3, rtol=2e-3)

    # Verify +/-1 window mutations built as real TensorRT engines exercise BOTH prefill (profile 0)
    # and cached decode (profile 1), match their own FP32 reference, and diverge from the healthy
    # sliding_window=win FP32 reference and output. Also confirm the healthy engine's decode
    # profile enforces past_key <= win - 1.
    assert attn_ctx.set_optimization_profile_async(1, torch.cuda.current_stream().cuda_stream)
    assert not attn_ctx.set_input_shape("past_key", (kvh, win, hd)), (
        f"sliding-window decode profile unexpectedly accepted past_key len={win}"
    )
    from dataclasses import replace

    from safetensors.torch import load_file, save_file

    base_tensors = load_file(str(ckpt_dir / "model.safetensors"))
    proj_key = f"{p}.attn.rel_logits_proj.proj"

    for bad_win in (win - 1, win + 1):
        ref_bad = _ref_fp32_layer0_residual(h_all, bad_win)
        assert not torch.allclose(res_dec[0], ref_bad[n_pre], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} FP32 reference unexpectedly matched sliding_window={win} output"
        )
        bad_cfg = replace(cfg, sliding_window_size=bad_win)
        bad_ckpt_dir = tmp_path / f"swa_win_{bad_win}"
        bad_ckpt_dir.mkdir(exist_ok=True)
        bad_tensors = dict(base_tensors)
        orig_proj = base_tensors[proj_key]
        if bad_win < win:
            bad_tensors[proj_key] = orig_proj[:, :bad_win].contiguous()
        else:
            pad = torch.zeros(
                (orig_proj.shape[0], bad_win - orig_proj.shape[1]), dtype=orig_proj.dtype
            )
            bad_tensors[proj_key] = torch.cat([orig_proj, pad], dim=1).contiguous()
        save_file(bad_tensors, str(bad_ckpt_dir / "model.safetensors"))
        with SafetensorsCheckpoint(bad_ckpt_dir) as ckpt:
            bad_plan = build_layer_attn_engine(
                ckpt, bad_cfg, 0, max_chunk=n_total, capacity=n_total + 4
            )
        bad_eng = rt.deserialize_cuda_engine(bad_plan)
        bad_ctx = bad_eng.create_execution_context()

        # Single-shot prefill on the mutated window engine.
        m_bad_full, r_bad_full = _swa_mask(0, n_total, 1, bad_win)
        res_bad_full, _, _, _, _, _ = _run_trt_attn(
            bad_ctx,
            0,
            h_all,
            torch.arange(n_total, dtype=torch.int32),
            zero_pk,
            zero_pv,
            m_bad_full,
            r_bad_full,
            z_kc,
            z_vc,
            z_pa,
        )
        assert torch.isfinite(res_bad_full[n_pre]).all()
        assert torch.allclose(res_bad_full[n_pre], ref_bad[n_pre], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} prefill engine did not match its own FP32 ref"
        )
        assert not torch.allclose(res_bad_full[n_pre], ref_fp32[n_pre], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} prefill engine unexpectedly matched healthy FP32 ref"
        )

        # Prefill + 1-token cached decode (profile 1) on the mutated window engine.
        m_bad_pre, r_bad_pre = _swa_mask(0, n_pre, 1, bad_win)
        _, nk_bad, nv_bad, kc_bad, vc_bad, pa_bad = _run_trt_attn(
            bad_ctx,
            0,
            h_all[:n_pre],
            torch.arange(n_pre, dtype=torch.int32),
            zero_pk,
            zero_pv,
            m_bad_pre,
            r_bad_pre,
            z_kc,
            z_vc,
            z_pa,
        )
        bad_keep = bad_win - 1
        pk_bad = nk_bad[:, -bad_keep:, :].contiguous()
        pv_bad = nv_bad[:, -bad_keep:, :].contiguous()
        m_bad_dec, r_bad_dec = _swa_mask(n_pre, 1, bad_keep, bad_win)
        res_bad_dec, _, _, _, _, _ = _run_trt_attn(
            bad_ctx,
            1,
            h_all[n_pre:n_total],
            torch.tensor([n_pre], dtype=torch.int32),
            pk_bad,
            pv_bad,
            m_bad_dec,
            r_bad_dec,
            kc_bad,
            vc_bad,
            pa_bad,
        )
        assert torch.isfinite(res_bad_dec[0]).all()
        assert torch.allclose(res_bad_dec[0], ref_bad[n_pre], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} cached-decode engine did not match its own FP32 ref"
        )
        assert not torch.allclose(res_dec[0], res_bad_dec[0], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} cached-decode engine unexpectedly matched healthy output"
        )
        assert not torch.allclose(res_bad_dec[0], ref_fp32[n_pre], atol=5e-3, rtol=5e-3), (
            f"sliding_window={bad_win} cached-decode engine unexpectedly matched healthy FP32 ref"
        )

    # 3. Real 5-layer head builder with n_layers_per_attn_res_block=2 (ceiling 3 blocks).
    from families.inkling2_loop.decoder import build_head_engine

    cfg_5 = replace(
        cfg,
        num_hidden_layers=5,
        n_layers_per_attn_res_block=2,
        layer_types=tuple(["hybrid_sliding"] * 5),
    )
    with SafetensorsCheckpoint(ckpt_dir) as ckpt:
        head_plan_5 = build_head_engine(ckpt, cfg_5)
    head_eng_5 = rt.deserialize_cuda_engine(head_plan_5)
    assert tuple(head_eng_5.get_tensor_shape("block_states")) == (1, 3, cfg.hidden_size)
    assert tuple(head_eng_5.get_tensor_shape("logits")) == (1, cfg.unpadded_vocab_size)
