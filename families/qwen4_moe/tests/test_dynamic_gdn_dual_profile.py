# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU unit tests for Qwen4-MoE TVM-FFI BYOK dynamic GDN kernel and dual-profile wiring."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _torch_gdn_reference(
    qkv: np.ndarray,
    z: np.ndarray,
    a_proj: np.ndarray,
    b_raw: np.ndarray,
    history: np.ndarray,
    conv_w: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    state: np.ndarray,
    *,
    k_heads: int,
    v_heads: int,
    k_dim: int,
    v_dim: int,
    gate_type: str,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F

    seq_len = qkv.shape[0]
    hist_len = history.shape[0]
    key_total = k_heads * k_dim
    val_total = v_heads * v_dim
    conv_dim = 2 * key_total + val_total
    rep = v_heads // k_heads

    qkv_t = torch.from_numpy(qkv.view(np.int16).copy()).view(torch.bfloat16)
    hist_t = torch.from_numpy(history.view(np.int16).copy()).view(torch.bfloat16)
    seq = torch.cat([hist_t, qkv_t], dim=0)
    new_history = seq[seq_len : seq_len + hist_len].contiguous()

    cw = torch.from_numpy(conv_w.copy()).float().unsqueeze(1)
    conv = F.conv1d(seq.float().T.unsqueeze(0), cw, groups=conv_dim).squeeze(0).T.to(torch.bfloat16)
    act = F.silu(conv.float()).to(torch.bfloat16)

    q_p, k_p, v_p = torch.split(act, [key_total, key_total, val_total], dim=-1)

    def _l2(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    q_t = _l2(q_p.reshape(seq_len, k_heads, k_dim).float()).repeat_interleave(rep, dim=1) * (
        k_dim**-0.5
    )
    k_t = _l2(k_p.reshape(seq_len, k_heads, k_dim).float()).repeat_interleave(rep, dim=1)
    v_t = v_p.reshape(seq_len, v_heads, v_dim).float()

    beta = torch.sigmoid(torch.from_numpy(b_raw.copy()).float())
    a_raw = torch.from_numpy(a_proj.copy()).float() + torch.from_numpy(dt_bias.copy()).float()
    neg_exp_a = torch.from_numpy(
        (-np.exp(np.clip(a_log.astype(np.float64), -80.0, 80.0))).astype(np.float32)
    )
    decay = torch.exp(neg_exp_a.unsqueeze(0) * F.softplus(a_raw))

    cur = torch.from_numpy(state.copy()).float()
    outs = []
    for t in range(seq_len):
        cur = cur * decay[t, :, None, None]
        prev = (cur * k_t[t, :, :, None]).sum(dim=1)
        delta = (v_t[t] - prev) * beta[t, :, None]
        cur = cur + k_t[t, :, :, None] * delta[:, None, :]
        outs.append((cur * q_t[t, :, :, None]).sum(dim=1))

    y = torch.stack(outs, dim=0).to(torch.bfloat16).float()
    y_norm = (
        y
        * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps)
        * torch.from_numpy(norm_w.copy()).float()
    )
    z_t = torch.from_numpy(z.copy()).float().reshape(seq_len, v_heads, v_dim)
    z_act = torch.sigmoid(z_t) if gate_type == "sigmoid" else F.silu(z_t)
    gated = (y_norm * z_act).to(torch.bfloat16).reshape(seq_len, val_total).contiguous()

    return (
        gated.view(torch.int16).numpy().view(ml_dtypes.bfloat16),
        new_history.view(torch.int16).numpy().view(ml_dtypes.bfloat16),
        cur.numpy(),
    )


_TRT_LOGGER = None


def _trt_logger():
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        import tensorrt as trt

        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


def _build_byok_engine(
    *,
    k_heads: int,
    v_heads: int,
    k_dim: int,
    v_dim: int,
    kernel_size: int,
    max_tokens: int,
    gate_type: str,
    eps: float = 1e-6,
):
    import tensorrt as trt

    from families.qwen4_moe.native_kernels import add_gdn_forward

    val_total = v_heads * v_dim
    conv_dim = 2 * k_heads * k_dim + val_total
    hist_len = kernel_size - 1

    logger = _trt_logger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))

    qkv = network.add_input("qkv", trt.bfloat16, (-1, conv_dim))
    z = network.add_input("z", trt.float32, (-1, val_total))
    a_proj = network.add_input("a_proj", trt.float32, (-1, v_heads))
    b_raw = network.add_input("b_raw", trt.float32, (-1, v_heads))
    history = network.add_input("history", trt.bfloat16, (hist_len, conv_dim))
    conv_w = network.add_input("conv_w", trt.float32, (conv_dim, kernel_size))
    neg_exp_a = network.add_input("neg_exp_a", trt.float32, (v_heads,))
    dt_bias = network.add_input("dt_bias", trt.float32, (v_heads,))
    norm_w = network.add_input("norm_w", trt.float32, (v_dim,))
    state = network.add_input("state", trt.float32, (v_heads, k_dim, v_dim))

    out, new_history, new_state = add_gdn_forward(
        network,
        qkv=qkv,
        z=z,
        a_proj=a_proj,
        b_raw=b_raw,
        history=history,
        conv_w=conv_w,
        neg_exp_a=neg_exp_a,
        dt_bias=dt_bias,
        norm_w=norm_w,
        state=state,
        k_heads=k_heads,
        v_heads=v_heads,
        k_dim=k_dim,
        v_dim=v_dim,
        gate_type=gate_type,
        eps=eps,
    )
    out.name = "out"
    new_history.name = "new_history"
    new_state.name = "new_state"
    network.mark_output(out)
    network.mark_output(new_history)
    network.mark_output(new_state)

    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    p0 = builder.create_optimization_profile()
    p1 = builder.create_optimization_profile()
    for name, tail in (
        ("qkv", (conv_dim,)),
        ("z", (val_total,)),
        ("a_proj", (v_heads,)),
        ("b_raw", (v_heads,)),
    ):
        p0.set_shape(name, (1, *tail), (min(32, max_tokens), *tail), (max_tokens, *tail))
        p1.set_shape(name, (1, *tail), (1, *tail), (1, *tail))
    cfg.add_optimization_profile(p0)
    cfg.add_optimization_profile(p1)

    plan = builder.build_serialized_network(network, cfg)
    assert plan is not None
    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(plan)


def _run_engine(engine, feeds: dict[str, np.ndarray], *, profile_idx: int = 0):
    import tensorrt as trt
    import torch

    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream()
    assert ctx.set_optimization_profile_async(profile_idx, stream.cuda_stream)

    torch_map = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}
    bufs: dict[str, torch.Tensor] = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = engine.get_tensor_dtype(name)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = feeds[name]
            if dtype == trt.bfloat16:
                t = (
                    torch.from_numpy(np.ascontiguousarray(arr).view(np.int16).copy())
                    .view(torch.bfloat16)
                    .cuda()
                )
            else:
                t = torch.from_numpy(np.ascontiguousarray(arr).copy()).cuda()
            ctx.set_input_shape(name, tuple(arr.shape))
        else:
            shape = tuple(ctx.get_tensor_shape(name))
            t = torch.empty(shape, dtype=torch_map[dtype], device="cuda")
        bufs[name] = t
        ctx.set_tensor_address(name, int(t.data_ptr()))

    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    res = {}
    for name in ("out", "new_history", "new_state"):
        t = bufs[name].cpu()
        if t.dtype == torch.bfloat16:
            res[name] = t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
        else:
            res[name] = t.numpy()
    return res


@covers_variant(precision="bf16")
@pytest.mark.parametrize(
    ("k_heads", "v_heads", "k_dim", "v_dim", "gate_type", "seq_lens"),
    [
        (2, 4, 8, 8, "sigmoid", (1, 3, 17, 64)),
        (2, 4, 8, 12, "silu", (1, 5, 19)),
        (16, 32, 128, 128, "sigmoid", (1, 17, 128)),
        (1, 2, 160, 20, "sigmoid", (1, 7)),
    ],
)
def test_byok_gdn_numerical_parity_and_chunk_continuity(
    k_heads: int,
    v_heads: int,
    k_dim: int,
    v_dim: int,
    gate_type: str,
    seq_lens: tuple[int, ...],
):
    from families.qwen4_moe.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Qwen4-MoE BYOK GDN native library not built/available")

    kernel_size = 4
    hist_len = kernel_size - 1
    conv_dim = 2 * k_heads * k_dim + v_heads * v_dim
    val_total = v_heads * v_dim
    max_tokens = max(seq_lens)

    engine = _build_byok_engine(
        k_heads=k_heads,
        v_heads=v_heads,
        k_dim=k_dim,
        v_dim=v_dim,
        kernel_size=kernel_size,
        max_tokens=max_tokens,
        gate_type=gate_type,
    )
    assert engine.num_optimization_profiles == 2

    rng = np.random.default_rng(42 + k_dim + v_dim)
    conv_w = (rng.standard_normal((conv_dim, kernel_size)) * 0.25).astype(np.float32)
    a_log = rng.uniform(-2.0, 1.5, size=(v_heads,)).astype(np.float32)
    neg_exp_a = (-np.exp(np.clip(a_log.astype(np.float64), -80.0, 80.0))).astype(np.float32)
    dt_bias = rng.uniform(-1.0, 1.0, size=(v_heads,)).astype(np.float32)
    norm_w = rng.uniform(0.5, 1.5, size=(v_dim,)).astype(np.float32)

    for seq_len in seq_lens:
        qkv = (rng.standard_normal((seq_len, conv_dim)) * 0.5).astype(np.float32).astype(
            ml_dtypes.bfloat16
        )
        z = (rng.standard_normal((seq_len, val_total)) * 0.5).astype(np.float32)
        a_proj = (rng.standard_normal((seq_len, v_heads)) * 0.5).astype(np.float32)
        b_raw = (rng.standard_normal((seq_len, v_heads)) * 0.5).astype(np.float32)
        history = (rng.standard_normal((hist_len, conv_dim)) * 0.5).astype(np.float32).astype(
            ml_dtypes.bfloat16
        )
        state = (rng.standard_normal((v_heads, k_dim, v_dim)) * 0.2).astype(np.float32)

        ref_out, ref_hist, ref_state = _torch_gdn_reference(
            qkv,
            z,
            a_proj,
            b_raw,
            history,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            state,
            k_heads=k_heads,
            v_heads=v_heads,
            k_dim=k_dim,
            v_dim=v_dim,
            gate_type=gate_type,
        )
        got = _run_engine(
            engine,
            {
                "qkv": qkv,
                "z": z,
                "a_proj": a_proj,
                "b_raw": b_raw,
                "history": history,
                "conv_w": conv_w,
                "neg_exp_a": neg_exp_a,
                "dt_bias": dt_bias,
                "norm_w": norm_w,
                "state": state,
            },
            profile_idx=1 if seq_len == 1 else 0,
        )

        np.testing.assert_array_equal(got["new_history"].view(np.uint16), ref_hist.view(np.uint16))
        np.testing.assert_allclose(
            got["new_state"], ref_state, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            got["out"].astype(np.float32),
            ref_out.astype(np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

    # Verify multi-chunk state continuity (split chunk + T=1 decode profile == single full chunk).
    total_t = max_tokens
    split_a = max(1, total_t // 3)
    qkv = (rng.standard_normal((total_t, conv_dim)) * 0.5).astype(np.float32).astype(
        ml_dtypes.bfloat16
    )
    z = (rng.standard_normal((total_t, val_total)) * 0.5).astype(np.float32)
    a_proj = (rng.standard_normal((total_t, v_heads)) * 0.5).astype(np.float32)
    b_raw = (rng.standard_normal((total_t, v_heads)) * 0.5).astype(np.float32)
    init_hist = np.zeros((hist_len, conv_dim), dtype=ml_dtypes.bfloat16)
    init_state = np.zeros((v_heads, k_dim, v_dim), dtype=np.float32)

    full = _run_engine(
        engine,
        {
            "qkv": qkv,
            "z": z,
            "a_proj": a_proj,
            "b_raw": b_raw,
            "history": init_hist,
            "conv_w": conv_w,
            "neg_exp_a": neg_exp_a,
            "dt_bias": dt_bias,
            "norm_w": norm_w,
            "state": init_state,
        },
        profile_idx=0,
    )
    cur_hist = init_hist
    cur_state = init_state
    pieces = []
    spans = [(0, split_a), (split_a, total_t - 1), (total_t - 1, total_t)]
    for start, end in spans:
        if start >= end:
            continue
        step = _run_engine(
            engine,
            {
                "qkv": qkv[start:end],
                "z": z[start:end],
                "a_proj": a_proj[start:end],
                "b_raw": b_raw[start:end],
                "history": cur_hist,
                "conv_w": conv_w,
                "neg_exp_a": neg_exp_a,
                "dt_bias": dt_bias,
                "norm_w": norm_w,
                "state": cur_state,
            },
            profile_idx=1 if (end - start) == 1 else 0,
        )
        pieces.append(step["out"])
        cur_hist = step["new_history"]
        cur_state = step["new_state"]

    joined = np.concatenate(pieces, axis=0)
    np.testing.assert_array_equal(cur_hist.view(np.uint16), full["new_history"].view(np.uint16))
    np.testing.assert_allclose(cur_state, full["new_state"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        joined.astype(np.float32), full["out"].astype(np.float32), rtol=1e-5, atol=1e-5
    )


@covers_variant(precision="bf16")
def test_byok_gdn_extreme_values_stay_finite():
    from families.qwen4_moe.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Qwen4-MoE BYOK GDN native library not built/available")

    k_heads, v_heads, k_dim, v_dim, kernel_size = 2, 4, 8, 8, 4
    conv_dim = 2 * k_heads * k_dim + v_heads * v_dim
    val_total = v_heads * v_dim
    engine = _build_byok_engine(
        k_heads=k_heads,
        v_heads=v_heads,
        k_dim=k_dim,
        v_dim=v_dim,
        kernel_size=kernel_size,
        max_tokens=4,
        gate_type="sigmoid",
    )
    a_log = np.array([100.0, -5.0, 0.0, 2.0], dtype=np.float32)
    neg_exp_a = (-np.exp(np.clip(a_log.astype(np.float64), -80.0, 80.0))).astype(np.float32)
    feeds = {
        "qkv": np.full((2, conv_dim), 8e18, dtype=np.float32).astype(ml_dtypes.bfloat16),
        "z": np.full((2, val_total), -1000.0, dtype=np.float32),
        "a_proj": np.array([[-100.0, 100.0, 0.0, 2.5], [100.0, -100.0, 1.0, -1.0]], dtype=np.float32),
        "b_raw": np.array([[-1000.0, 1000.0, 0.0, 0.5], [0.0, -500.0, 500.0, 1.0]], dtype=np.float32),
        "history": np.zeros((kernel_size - 1, conv_dim), dtype=ml_dtypes.bfloat16),
        "conv_w": np.full((conv_dim, kernel_size), 0.25, dtype=np.float32),
        "neg_exp_a": neg_exp_a,
        "dt_bias": np.zeros((v_heads,), dtype=np.float32),
        "norm_w": np.ones((v_dim,), dtype=np.float32),
        "state": np.zeros((v_heads, k_dim, v_dim), dtype=np.float32),
    }
    got = _run_engine(engine, feeds, profile_idx=0)
    assert np.isfinite(got["out"].astype(np.float32)).all()
    assert np.isfinite(got["new_state"]).all()
    assert np.isfinite(got["new_history"].astype(np.float32)).all()

    # Nonzero initial state with zeroed qkv/history (disabled rank-1 update) verifies that
    # large positive a=100, A_log=-5 preserves the exact stable softplus decay (~0.51)
    # rather than overflowing softplus to inf and collapsing state to zero.
    init_state = np.ones((v_heads, k_dim, v_dim), dtype=np.float32) * np.array(
        [1.5, 2.0, 3.0, 4.0], dtype=np.float32
    )[:, None, None]
    decay_feeds = {
        "qkv": np.zeros((1, conv_dim), dtype=ml_dtypes.bfloat16),
        "z": np.zeros((1, val_total), dtype=np.float32),
        "a_proj": np.array([[-100.0, 100.0, 0.0, 2.5]], dtype=np.float32),
        "b_raw": np.zeros((1, v_heads), dtype=np.float32),
        "history": np.zeros((kernel_size - 1, conv_dim), dtype=ml_dtypes.bfloat16),
        "conv_w": np.zeros((conv_dim, kernel_size), dtype=np.float32),
        "neg_exp_a": neg_exp_a,
        "dt_bias": np.zeros((v_heads,), dtype=np.float32),
        "norm_w": np.ones((v_dim,), dtype=np.float32),
        "state": init_state,
    }
    for prof_idx in (0, 1):
        decay_got = _run_engine(engine, decay_feeds, profile_idx=prof_idx)
        assert np.isfinite(decay_got["new_state"]).all()
        expected_decays = np.array(
            [
                1.0,
                float(np.exp(-np.exp(-5.0) * 100.0)),
                0.5,
                float(np.exp(-np.exp(2.0) * np.log1p(np.exp(2.5)))),
            ],
            dtype=np.float32,
        )
        expected_state = init_state * expected_decays[:, None, None]
        np.testing.assert_allclose(decay_got["new_state"], expected_state, rtol=1e-4, atol=1e-4)

    # Wide head (512) with 9e17 BF16 values overflows FP32 sum-of-squares unless
    # rescaling threshold scales with 1 / sqrt(dim).
    wide_dim = 512
    wide_conv_dim = 2 * 1 * wide_dim + 1 * wide_dim
    wide_engine = _build_byok_engine(
        k_heads=1,
        v_heads=1,
        k_dim=wide_dim,
        v_dim=wide_dim,
        kernel_size=4,
        max_tokens=2,
        gate_type="sigmoid",
    )
    wide_feeds = {
        "qkv": np.full((1, wide_conv_dim), 9e17, dtype=np.float32).astype(ml_dtypes.bfloat16),
        "z": np.zeros((1, wide_dim), dtype=np.float32),
        "a_proj": np.zeros((1, 1), dtype=np.float32),
        "b_raw": np.zeros((1, 1), dtype=np.float32),
        "history": np.zeros((3, wide_conv_dim), dtype=ml_dtypes.bfloat16),
        "conv_w": np.pad(
            np.ones((wide_conv_dim, 1), dtype=np.float32), ((0, 0), (3, 0))
        ),
        "neg_exp_a": np.array([-0.5], dtype=np.float32),
        "dt_bias": np.zeros((1,), dtype=np.float32),
        "norm_w": np.ones((wide_dim,), dtype=np.float32),
        "state": np.zeros((1, wide_dim, wide_dim), dtype=np.float32),
    }
    wide_got = _run_engine(wide_engine, wide_feeds, profile_idx=1)
    wide_out = wide_got["out"].astype(np.float32)
    assert np.isfinite(wide_out).all()
    assert float(np.abs(wide_out).min()) > 0.1
    assert np.isfinite(wide_got["new_state"]).all()
    assert float(np.abs(wide_got["new_state"]).max()) > 1e10

    # Wide head (512) with 9e17 pre-norm output directly exercises RMSNorm's scaled rescaling
    # guard (safe_v_limit = 1e18 / sqrt(v_dim) ~ 4.4e16): unit Q on a 9e17 state produces
    # pre-norm y ~ 9e17 per channel, which would overflow FP32 sum-of-squares without rescaling.
    rms_qkv = np.zeros((1, wide_conv_dim), dtype=np.float32)
    rms_qkv[:, :wide_dim] = 1.0
    rms_feeds = {
        **wide_feeds,
        "qkv": rms_qkv.astype(ml_dtypes.bfloat16),
        "state": np.full((1, wide_dim, wide_dim), 9e17, dtype=np.float32),
    }
    rms_got = _run_engine(wide_engine, rms_feeds, profile_idx=1)
    rms_out = rms_got["out"].astype(np.float32)
    assert np.isfinite(rms_out).all()
    np.testing.assert_allclose(rms_out, 0.5, rtol=5e-2, atol=5e-2)


@covers_variant(precision="bf16")
def test_qwen4_moe_bundle_uses_dynamic_chunk_and_dual_profile(tmp_path):
    import io
    from types import SimpleNamespace

    import tensorrt as trt

    from families.qwen4_moe.model import build as build_qwen4_moe
    from families.qwen4_moe.native_kernels import gdn_kernels_available
    from families.qwen4_moe.tests.synthetic_checkpoint import create_tiny_qwen4_moe_checkpoint

    if not gdn_kernels_available():
        pytest.skip("Qwen4-MoE BYOK GDN native library not built/available")

    class _MemoryWriter:
        def __init__(self) -> None:
            self.sections: dict[str, bytes] = {}
            self.jsons: dict[str, dict] = {}
            self.header: dict = {}

        def set_header(self, **kwargs) -> None:
            self.header = kwargs

        def add_bytes(self, name: str, data: bytes) -> None:
            self.sections[name] = data

        def open_section(self, name: str):
            buf = io.BytesIO()
            sections = self.sections

            class _Ctx:
                def __enter__(self):
                    return buf

                def __exit__(self, exc_type, exc, tb):
                    if exc_type is None:
                        sections[name] = buf.getvalue()

            return _Ctx()

        def add_json(self, name: str, payload: dict) -> None:
            self.jsons[name] = payload

    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "ckpt")
    writer = _MemoryWriter()
    req = SimpleNamespace(
        model_dir=ckpt,
        family="qwen4_moe",
        task="text_continuation",
        backend="trt",
        precision="bf16",
        quantization=None,
        max_sequence_length=128,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        verbose=False,
    )
    build_qwen4_moe(req, writer)

    layout = writer.jsons["decoder_layout.json"]
    assert layout["dual_profile"] is True
    assert layout["byok_gdn"] is True
    assert layout["max_chunk"] == 127
    assert layout["full_attention_max_chunk"] == 16

    runtime = trt.Runtime(_trt_logger())
    for stage, dyn_input in (
        ("embed.plan", "ids"),
        ("layer.0.plan", "hyper"),
    ):
        engine = runtime.deserialize_cuda_engine(writer.sections[stage])
        assert engine is not None
        assert engine.num_optimization_profiles == 2, f"{stage} should have 2 profiles"
        p0_min, _, p0_max = engine.get_tensor_profile_shape(dyn_input, 0)
        assert p0_min[0] == 1 and p0_max[0] == 127
        p1_min, p1_opt, p1_max = engine.get_tensor_profile_shape(dyn_input, 1)
        assert p1_min[0] == 1 and p1_opt[0] == 1 and p1_max[0] == 1

    # Memory-heavy sparse full-attention layers keep one profile bounded to 16 rows so TRT
    # never allocates duplicate prefill-sized activation contexts per sparse layer.
    full_engine = runtime.deserialize_cuda_engine(writer.sections["layer.3.plan"])
    assert full_engine is not None
    assert full_engine.num_optimization_profiles == 1
    f_min, f_opt, f_max = full_engine.get_tensor_profile_shape("hyper", 0)
    assert f_min[0] == 1 and f_opt[0] == 1 and f_max[0] == 16

    # Routed experts: a one-row engine that gathers the selected experts and a prompt-chunk
    # engine (2 to max_chunk rows) that runs every expert as batched GEMMs. Both read the expert
    # stacks as static inputs, so the bundle holds one copy of them.
    for stage, rows in (("moe.decode.plan", (1, 1, 1)), ("moe.prefill.plan", (2, 64, 127))):
        engine = runtime.deserialize_cuda_engine(writer.sections[stage])
        assert engine is not None
        assert engine.num_optimization_profiles == 1
        shape_min, shape_opt, shape_max = engine.get_tensor_profile_shape("tokens", 0)
        assert (shape_min[0], shape_opt[0], shape_max[0]) == rows
        assert tuple(engine.get_tensor_shape("gate_up_proj"))[0] == 4
        assert tuple(engine.get_tensor_shape("down_proj"))[0] == 4
    assert "expert.plan" not in writer.sections and "combine.plan" not in writer.sections
    assert not any(name.startswith("expert.") for name in writer.sections)
    assert all(f"experts.{layer}.bin" in writer.sections for layer in range(4))

    head_engine = runtime.deserialize_cuda_engine(writer.sections["head.plan"])
    assert head_engine is not None
    assert head_engine.num_optimization_profiles == 1


def test_qwen4_moe_full_attention_only_bundle_does_not_probe_gdn(tmp_path, monkeypatch):
    import io
    import json
    from types import SimpleNamespace

    from families.qwen4_moe import decoder as qwen4_decoder
    from families.qwen4_moe import model as qwen4_model
    from families.qwen4_moe.tests.synthetic_checkpoint import create_tiny_qwen4_moe_checkpoint

    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "ckpt_full_only")
    cfg_path = ckpt / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["text_config"]["layer_types"] = [
        "full_attention" for _ in cfg_data["text_config"]["layer_types"]
    ]
    cfg_data["text_config"]["ple_layer_ids"] = []
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    probed = []
    monkeypatch.setattr(qwen4_model, "ensure_gdn_kernels", lambda: probed.append(1))
    seen_byok = []

    def _fake_write_language_decoder(_ckpt, _writer, _cfg, **_kwargs):
        seen_byok.append(_kwargs["use_byok_gdn"])

    monkeypatch.setattr(qwen4_decoder, "write_language_decoder", _fake_write_language_decoder)

    class _DummyWriter:
        def set_header(self, **_kw):
            pass

        def add_bytes(self, *_a, **_kw):
            pass

        def add_json(self, *_a, **_kw):
            pass

        def open_section(self, _name):
            return io.BytesIO()

    req = SimpleNamespace(
        model_dir=ckpt,
        family="qwen4_moe",
        task="text_continuation",
        backend="trt",
        precision="bf16",
        quantization=None,
        max_sequence_length=128,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        verbose=False,
    )
    qwen4_model.build(req, _DummyWriter())
    assert probed == []
    assert seen_byok == [False]


def test_qwen4_moe_discovers_libraries_beside_cli_prefix(tmp_path, monkeypatch):
    from families.qwen4_moe import native_kernels

    prefix = tmp_path / "opt_trtmc"
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    cli = bin_dir / "trtmc"
    cli.write_text("", encoding="utf-8")
    family_lib = lib_dir / "libtrtmc_model_qwen4_moe.so"
    bridge_lib = lib_dir / "libtrtmc_byok_tvm_ffi.so"
    family_lib.write_bytes(b"")
    bridge_lib.write_bytes(b"")

    monkeypatch.setattr(native_kernels, "cmake_prefixes", lambda: [])
    monkeypatch.setattr(native_kernels.byok, "__file__", str(tmp_path / "pkg" / "byok.py"))
    monkeypatch.setattr(native_kernels.shutil, "which", lambda _name: str(cli))
    monkeypatch.setattr(native_kernels.sysconfig, "get_path", lambda _name: None)

    got_family, got_bridge = native_kernels._resolve_libraries()
    assert got_family == family_lib
    assert got_bridge == bridge_lib
