# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io

import ml_dtypes
import numpy as np
import pytest

from families.ace_step_1_5.precision import blocked_attention, normalized_kernel


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_weight_norm_uses_fp32_products_and_reduction(dtype):
    gain = np.array([[[5.0]]], dtype=dtype)
    direction = np.array([[[300.0, 3.125, 87.5]]], dtype=dtype)
    reference = direction.astype(np.float64)
    reference = 5.0 * reference / np.linalg.norm(reference)
    result = normalized_kernel(gain, direction)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, reference, rtol=2e-7, atol=0)


def test_sliding_attention_keeps_the_separation_boundary():
    blocked = blocked_attention(260, causal=False, window=128)
    assert not blocked[128, 0]
    assert not blocked[0, 128]
    assert blocked[129, 0]
    assert blocked[0, 129]


def test_causal_mask_blocks_future_tokens():
    blocked = blocked_attention(8, causal=True, window=None)
    assert not blocked[3, 3]
    assert not blocked[3, 0]
    assert blocked[0, 3]


def _run(g, x, input_tensor):
    import tensorrt as trt
    import torch

    data = io.BytesIO()
    g.write(x, "out", data)
    runtime = trt.Runtime(g.logger)
    engine = runtime.deserialize_cuda_engine(data.getvalue())
    assert engine is not None
    context = engine.create_execution_context()
    output = torch.empty(tuple(engine.get_tensor_shape("out")), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("in", input_tensor.data_ptr())
    assert context.set_tensor_address("out", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.gpu
def test_rms_norm_widens_before_squaring():
    import torch

    from families.ace_step_1_5.graph import BF16, FP32, Graph

    weights = {"norm.weight": np.ones(8, dtype=np.float32)}
    g = Graph(weights, False)
    inp = g.net.add_input("in", FP32, (1, 1, 8))
    y = g.rms(g.cast(inp, BF16), "norm")
    values = torch.tensor(
        [[[-37.5, 31.875, -21.375, 29.625, -36.5, 24.625, -11.625, -0.75]]], device="cuda"
    )
    rounded = values.bfloat16().float()
    expected = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    narrow_mean = rounded.square().bfloat16().float().mean(-1, keepdim=True)
    narrow = rounded * torch.rsqrt(narrow_mean + 1e-6)
    assert not torch.equal(expected.bfloat16(), narrow.bfloat16())
    np.testing.assert_array_equal(_run(g, y, values), expected.bfloat16().float().cpu().numpy())


@pytest.mark.trt
def test_read_silence_latent_validates_shape_and_finiteness(tmp_path):
    import torch

    from families.ace_step_1_5.graph import read_silence_latent

    good = tmp_path / "good.pt"
    torch.save(torch.zeros((1, 64, 800), dtype=torch.float32), good)
    loaded = read_silence_latent(good, 750, 64)
    assert loaded.shape == (1, 750, 64)
    assert loaded.dtype == ml_dtypes.bfloat16

    short = tmp_path / "short.pt"
    torch.save(torch.zeros((1, 64, 749), dtype=torch.float32), short)
    with pytest.raises(ValueError, match="silence_latent"):
        read_silence_latent(short, 750, 64)

    nan_file = tmp_path / "nan.pt"
    bad = torch.zeros((1, 64, 750), dtype=torch.float32)
    bad[0, 0, 0] = float("nan")
    torch.save(bad, nan_file)
    with pytest.raises(ValueError, match="non-finite"):
        read_silence_latent(nan_file, 750, 64)

    overflow_file = tmp_path / "overflow.pt"
    overflow = torch.zeros((1, 64, 750), dtype=torch.float32)
    overflow[0, 0, 0] = 3.4e38
    torch.save(overflow, overflow_file)
    with pytest.raises(ValueError, match="non-finite"):
        read_silence_latent(overflow_file, 750, 64)

    fp16_file = tmp_path / "fp16.pt"
    torch.save(torch.ones((1, 64, 750), dtype=torch.float16), fp16_file)
    assert read_silence_latent(fp16_file, 750, 64).dtype == ml_dtypes.bfloat16

    from safetensors.torch import save_file

    import families.ace_step_1_5.graph as graph_mod
    from families.ace_step_1_5.graph import read_weights

    bad_st = tmp_path / "nan.safetensors"
    save_file({"w": torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)}, bad_st)
    with pytest.raises(ValueError, match="non-finite.*w"):
        read_weights(bad_st, {"w": (2,)})

    good_st = tmp_path / "good.safetensors"
    fp16_st = tmp_path / "fp16.safetensors"
    shape_st = tmp_path / "shape.safetensors"
    save_file({"w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)}, good_st)
    save_file({"w": torch.tensor([1.0, 2.0], dtype=torch.float16)}, fp16_st)
    save_file({"w": torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)}, shape_st)
    real_safe_open = graph_mod.safe_open
    for replacement, pattern in ((fp16_st, "BF16"), (shape_st, "shape")):
        orig = graph_mod.safe_open
        try:
            graph_mod.safe_open = lambda _p, rep=replacement, **kw: real_safe_open(rep, **kw)
            with pytest.raises(ValueError, match=pattern):
                read_weights(good_st, {"w": (2,)})
        finally:
            graph_mod.safe_open = orig


@pytest.mark.gpu
def test_sliding_window_attention_matches_fp32_oracle_row_by_row():
    import torch

    from families.ace_step_1_5.engines import SLIDING_WINDOW, _mask, _sliding_mask
    from families.ace_step_1_5.graph import BF16, FP32, Graph

    rng = np.random.default_rng(7)
    length, hidden, heads, kv_heads, head_dim = SLIDING_WINDOW + 2, 256, 2, 1, 128

    def bf16(shape, scale=0.25):
        return (rng.standard_normal(shape).astype(np.float32) * scale).astype(ml_dtypes.bfloat16)

    weights = {
        "attn.q_proj.weight": bf16((heads * head_dim, hidden)),
        "attn.k_proj.weight": bf16((kv_heads * head_dim, hidden)),
        "attn.v_proj.weight": bf16((kv_heads * head_dim, hidden)),
        "attn.o_proj.weight": bf16((hidden, heads * head_dim)),
        "attn.q_norm.weight": np.ones(head_dim, dtype=ml_dtypes.bfloat16),
        "attn.k_norm.weight": np.ones(head_dim, dtype=ml_dtypes.bfloat16),
    }

    def build_and_run(win: int | None) -> np.ndarray:
        g = Graph(weights, False)
        inp = g.net.add_input("in", FP32, (1, length, hidden))
        x = g.cast(inp, BF16)
        mask = _sliding_mask(g, length) if win is None else _mask(g, length, window=win)
        y = g.attention(x, x, "attn", heads, kv_heads, mask=mask)
        return _run(g, y, torch.from_numpy(raw.astype(np.float32)).to("cuda"))[0]

    raw = (rng.standard_normal((1, length, hidden)).astype(np.float32) * 0.5).astype(
        ml_dtypes.bfloat16
    )

    def oracle(win: int) -> np.ndarray:
        xf = raw.astype(np.float32)[0]
        q = (xf @ weights["attn.q_proj.weight"].astype(np.float32).T).reshape(
            length, heads, head_dim
        )
        k = (xf @ weights["attn.k_proj.weight"].astype(np.float32).T).reshape(
            length, kv_heads, head_dim
        )
        v = (xf @ weights["attn.v_proj.weight"].astype(np.float32).T).reshape(
            length, kv_heads, head_dim
        )
        q = q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + 1e-6)
        k = np.repeat(k, heads // kv_heads, axis=1)
        v = np.repeat(v, heads // kv_heads, axis=1)
        scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(head_dim)
        # Independent sliding-window mask: |q - k| > win (matches Qwen3/ACE-Step window boundary).
        pos = np.arange(length)
        scores = np.where(np.abs(pos[:, None] - pos[None, :]) > win, -1e30, scores)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", probs, v).reshape(length, heads * head_dim)
        return out @ weights["attn.o_proj.weight"].astype(np.float32).T

    expected = oracle(128)

    def assert_rows_match(actual_rows: np.ndarray) -> None:
        assert actual_rows.shape == expected.shape
        for row in range(length):
            np.testing.assert_allclose(actual_rows[row], expected[row], atol=3e-2, rtol=3e-2)

    assert_rows_match(build_and_run(None))
    for shifted in (127, 129):
        shifted_rows = build_and_run(shifted)
        with pytest.raises(AssertionError):
            assert_rows_match(shifted_rows)


@pytest.mark.gpu
def test_biased_linear_keeps_fp32_and_swiglu_rounds_like_the_reference():
    import tensorrt as trt
    import torch

    from families.ace_step_1_5.graph import BF16, FP32, Graph

    # (1 + 1/256) + (-1) == 1/256 in FP32; premature BF16 rounding of the dot product gives 0.
    # SwiGLU: exact BF16 gate=[1.0, 16.0], up=[1.0, 187/4096]. SiLU and the product stay FP32 and
    # are rounded once to BF16 for down_proj, as in the BF16 reference MLP: both channels round to
    # 187/256, so down_proj=[1, -1] gives 0 as in the reference (an FP32 down_proj gives 6e-4).
    weights = {
        "proj.weight": np.array([[1.0, 1.0 / 256.0]], dtype=ml_dtypes.bfloat16),
        "proj.bias": np.array([-1.0], dtype=ml_dtypes.bfloat16),
        "mlp.gate_proj.weight": np.array([[1.0, 0.0], [16.0, 0.0]], dtype=ml_dtypes.bfloat16),
        "mlp.up_proj.weight": np.array(
            [[1.0, 0.0], [187.0 / 4096.0, 0.0]], dtype=ml_dtypes.bfloat16
        ),
        "mlp.down_proj.weight": np.array([[1.0, -1.0]], dtype=ml_dtypes.bfloat16),
    }
    g = Graph(weights, False)
    inp = g.net.add_input("in", FP32, (1, 1, 2))
    out = g.linear(g.cast(inp, BF16), "proj", bias=True)
    x = torch.tensor([[[1.0, 1.0]]], dtype=torch.float32, device="cuda")
    actual = _run(g, out, x)
    np.testing.assert_allclose(actual, np.array([[[1.0 / 256.0]]], dtype=np.float32), atol=1e-6)

    g_mlp = Graph(weights, False)
    inp_m = g_mlp.net.add_input("in", FP32, (1, 1, 2))
    out_m = g_mlp.swiglu(g_mlp.cast(inp_m, BF16), "mlp")
    actual_m = _run(g_mlp, out_m, x)
    silu_1 = 1.0 / (1.0 + np.exp(-1.0))
    silu_16 = 16.0 / (1.0 + np.exp(-16.0))
    gated = np.array([silu_1, silu_16 * (187.0 / 4096.0)], dtype=np.float32)
    gated = gated.astype(ml_dtypes.bfloat16).astype(np.float32)
    assert gated[0] == gated[1] == 187.0 / 256.0
    np.testing.assert_allclose(actual_m, np.zeros((1, 1, 1), dtype=np.float32), atol=1e-6)

    g2 = Graph(weights, False)
    inp2 = g2.net.add_input("in", FP32, (1, 1, 2))
    y2 = g2.cast(g2.linear(g2.cast(inp2, BF16), "proj", bias=True), FP32)
    y2.name = "out"
    g2.net.mark_output(y2)
    g2.validate_bindings({"in": (FP32, (1, 1, 2))}, {"out": (FP32, (1, 1, 1))})
    with pytest.raises(ValueError, match="engine inputs"):
        g2.validate_bindings({"wrong": (FP32, (1, 1, 2))}, {"out": (FP32, (1, 1, 1))})
    with pytest.raises(ValueError, match="engine outputs"):
        g2.validate_bindings({"in": (FP32, (1, 1, 2))}, {"out": (trt.int32, (1, 1, 1))})
