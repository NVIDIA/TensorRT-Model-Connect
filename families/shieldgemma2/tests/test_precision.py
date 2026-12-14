# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precision, TRT subgraph, and sliding-window invariants for ShieldGemma 2."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.shieldgemma2.checkpoint import (
    CheckpointWeights,
    bf16_u16_to_f32,
    expected_weight_shapes,
    f32_to_bf16_u16,
)
from families.shieldgemma2.config import compute_rope_tables, load_config


def test_bf16_conversion_matches_round_to_nearest_even():
    tie_to_even_down = np.uint32(0x3F808000).view(np.float32)
    tie_to_even_up = np.uint32(0x3F818000).view(np.float32)
    u16 = f32_to_bf16_u16(np.asarray([tie_to_even_down, tie_to_even_up], dtype=np.float32))
    assert int(u16[0]) == 0x3F80
    assert int(u16[1]) == 0x3F82
    decoded = bf16_u16_to_f32(u16)
    assert decoded[0] == np.float32(1.0)
    assert decoded[1] == np.float32(1.015625)


def test_linear_rope_scaling_divides_inv_freq_by_factor():
    cos_unscaled, sin_unscaled = compute_rope_tables(1_000_000.0, 256, 512, linear_factor=1.0)
    cos_scaled, sin_scaled = compute_rope_tables(1_000_000.0, 256, 512, linear_factor=8.0)

    assert cos_scaled.shape == (512, 256)
    assert sin_scaled.shape == (512, 256)
    assert np.isfinite(cos_scaled).all() and np.isfinite(sin_scaled).all()

    np.testing.assert_allclose(cos_scaled[8], cos_unscaled[1], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(sin_scaled[8], sin_unscaled[1], atol=1e-6, rtol=1e-6)
    assert float(np.max(np.abs(cos_scaled[400] - cos_unscaled[400]))) > 0.5


@pytest.mark.parametrize(
    ("theta", "head_dim", "max_pos", "factor"),
    [
        (0.0, 256, 16, 1.0),
        (-100.0, 256, 16, 1.0),
        (10000.0, 255, 16, 1.0),
        (10000.0, 256, 0, 1.0),
        (10000.0, 256, 16, 0.5),
        (10000.0, 256, 16, 1e39),
        (1e39, 256, 16, 1.0),
    ],
)
def test_compute_rope_tables_rejects_invalid_arguments(theta, head_dim, max_pos, factor):
    with pytest.raises(ValueError):
        compute_rope_tables(theta, head_dim, max_pos, linear_factor=factor)


def _run_trt_plan(plan: bytes, inputs: dict[str, "np.ndarray"], output_name: str, out_shape):
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    ctx = engine.create_execution_context()
    device_inputs = {}
    for name, arr in inputs.items():
        t = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        device_inputs[name] = t
        ctx.set_input_shape(name, tuple(t.shape))
        ctx.set_tensor_address(name, t.data_ptr())
    out = torch.empty(out_shape, dtype=torch.float32, device="cuda")
    ctx.set_tensor_address(output_name, out.data_ptr())
    assert ctx.execute_async_v3(0)
    torch.cuda.synchronize()
    return out.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_gemma3_rmsnorm_geglu_and_fp32_head_no_tf32():
    trt = pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.shieldgemma2.graph import _geglu_mlp, _Graph

    class _MemWeights:
        def __init__(self, tensors):
            self._t = tensors

        def get_f32(self, name):
            return np.ascontiguousarray(self._t[name], dtype=np.float32)

        def get_bf16_u16(self, name):
            return f32_to_bf16_u16(self._t[name])

    # 1. _Graph("bf16") must clear BuilderFlag.TF32 so FP32 head/attention matmuls keep 24-bit mantissa.
    g_tf32 = _Graph("bf16", verbose=False)
    assert not g_tf32.config.get_flag(trt.BuilderFlag.TF32)
    lhs = np.asarray([[10000.0 + 0.125, -10000.0, 1.0, 0.0]], dtype=np.float32)
    rhs = np.asarray([[1.0, 1.0, 0.00390625, 0.0], [1.0, -1.0, 0.0, 0.0]], dtype=np.float32)
    a_in = g_tf32.network.add_input("a", trt.float32, (1, 4))
    head_out = g_tf32.matmul(a_in, g_tf32.constant_f32(rhs), transpose_rhs=True)
    head_out.name = "y"
    g_tf32.network.mark_output(head_out)
    out_head = _run_trt_plan(g_tf32.finish("tf32_check"), {"a": lhs}, "y", (1, 2))
    expected_head = lhs.astype(np.float64) @ rhs.astype(np.float64).T
    # With TF32 enabled, 10000.125 truncates to 10-bit mantissa (~10000.0 -> error ~0.125).
    np.testing.assert_allclose(out_head, expected_head, atol=1e-4, rtol=1e-6)

    # 2. _Graph.gemma3_rms_norm executes its reduction, sqrt, div, and scale in FP32 and stays accurate
    #    on an input with 1 large channel (100.0) + 511 unit channels where BF16 sum-of-squares drops
    #    every unit channel (bf16(10000 + 1) == 10000 -> ~2.5% RMS error).
    dim = 512
    x_rms = np.ones((1, dim), dtype=np.float32)
    x_rms[0, 0] = 100.0
    w_rms = np.zeros((dim,), dtype=np.float32)
    w_rms[0] = 0.002
    g = _Graph("bf16", verbose=False)
    inp = g.network.add_input("x", trt.float32, (1, dim))
    y = g.gemma3_rms_norm(g.cast(inp, g.dtype), _MemWeights({"w": w_rms}), "w", 1e-6)
    # Structural check: every REDUCE, UNARY (sqrt), and ELEMENTWISE (x^2, +eps, div, scale)
    # inside gemma3_rms_norm must output FP32.
    norm_layers = [g.network.get_layer(i) for i in range(g.network.num_layers)]
    reduce_layers = [layer for layer in norm_layers if layer.type == trt.LayerType.REDUCE]
    unary_layers = [layer for layer in norm_layers if layer.type == trt.LayerType.UNARY]
    ew_norm_layers = [layer for layer in norm_layers if layer.type == trt.LayerType.ELEMENTWISE]
    assert len(reduce_layers) >= 1 and all(layer.get_output(0).dtype == trt.float32 for layer in reduce_layers)
    assert len(unary_layers) >= 1 and all(layer.get_output(0).dtype == trt.float32 for layer in unary_layers)
    # Four elementwise ops: x*x, ms+eps, x/rms (DIV), and norm*(1+w).
    assert len(ew_norm_layers) >= 4 and all(
        layer.get_output(0).dtype == trt.float32 for layer in ew_norm_layers
    )
    y_f32 = g.cast(y, trt.float32)
    y_f32.name = "y"
    g.network.mark_output(y_f32)
    out_rms = _run_trt_plan(g.finish("rmsnorm_test"), {"x": x_rms}, "y", (1, dim))
    ms_ref = np.mean(x_rms * x_rms, axis=-1, keepdims=True)
    ref_rms = (x_rms / np.sqrt(ms_ref + 1e-6)) * (1.0 + w_rms)
    # All-BF16 sum-of-squares drops the 511 unit channels (err ~0.55 on channel 0); FP32 stays within 1 BF16 ULP (~0.1).
    assert abs(float(out_rms[0, 0]) - float(ref_rms[0, 0])) < 0.15

    # 3. _geglu_mlp executes TANH and gate * up in FP32; verify both layer dtypes and numerical accuracy
    #    where BF16 gelu*up loses precision compared to FP32 product before down_proj.
    h_in = np.asarray([[1.0, 0.5, -0.5, 2.0]], dtype=np.float32)
    gate_w = np.diag([3.140625, -1.46875, -2.828125, 1.359375]).astype(np.float32)
    up_w = np.diag([100.0, -100.0, -50.0, -6.25]).astype(np.float32)
    down_w = np.eye(4, dtype=np.float32)
    mlp_weights = _MemWeights(
        {
            "l0.mlp.gate_proj.weight": gate_w,
            "l0.mlp.up_proj.weight": up_w,
            "l0.mlp.down_proj.weight": down_w,
        }
    )
    g2 = _Graph("bf16", verbose=False)
    x_in = g2.network.add_input("x", trt.float32, (1, 4))
    mlp_out = g2.cast(_geglu_mlp(g2, g2.cast(x_in, g2.dtype), mlp_weights, "l0"), trt.float32)
    # Structural check: TANH activation and all ELEMENTWISE layers inside _geglu_mlp run in FP32.
    mlp_layers = [g2.network.get_layer(i) for i in range(g2.network.num_layers)]
    act_layers = [layer for layer in mlp_layers if layer.type == trt.LayerType.ACTIVATION]
    ew_layers = [layer for layer in mlp_layers if layer.type == trt.LayerType.ELEMENTWISE]
    assert len(act_layers) == 1 and act_layers[0].get_output(0).dtype == trt.float32
    assert ew_layers and all(layer.get_output(0).dtype == trt.float32 for layer in ew_layers)
    mlp_out.name = "y"
    g2.network.mark_output(mlp_out)
    out_geglu = _run_trt_plan(g2.finish("geglu_mlp_test"), {"x": h_in}, "y", (1, 4))

    gate_ref = h_in @ gate_w.T
    up_ref = h_in @ up_w.T
    inner = math.sqrt(2.0 / math.pi) * (gate_ref + 0.044715 * (gate_ref**3))
    ref_geglu = ((0.5 * gate_ref * (1.0 + np.tanh(inner))) * up_ref) @ down_w.T
    np.testing.assert_allclose(out_geglu, ref_geglu, atol=2.0, rtol=1e-2)


def _make_masks_np(seq_len: int, image_start: int, image_count: int, sliding_window: int):
    full = np.full((1, seq_len, seq_len), -1e9, dtype=np.float32)
    slide = np.full((1, seq_len, seq_len), -1e9, dtype=np.float32)
    image_end = image_start + image_count
    for q in range(seq_len):
        q_img = image_start <= q < image_end
        for k in range(seq_len):
            same_img = q_img and (image_start <= k < image_end)
            if k <= q or same_img:
                full[0, q, k] = 0.0
            if (k <= q and (q - k) < sliding_window) or same_img:
                slide[0, q, k] = 0.0
    return full, slide


def _tiny_decoder_fp32_ref(cfg, weights: CheckpointWeights, embeds: np.ndarray, full_m, slide_m):
    t = cfg.text
    seq_len = embeds.shape[0]
    cos_full, sin_full = compute_rope_tables(
        t.rope_theta, t.head_dim, seq_len, linear_factor=t.rope_linear_factor
    )
    cos_slide, sin_slide = compute_rope_tables(
        t.rope_local_base_freq, t.head_dim, seq_len, linear_factor=1.0
    )

    def rms_norm(x, w_name):
        w = weights.get_f32(w_name)
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(ms + t.rms_norm_eps)) * (1.0 + w)

    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        rot = np.concatenate([-x[..., d2:], x[..., :d2]], axis=-1)
        return x * cos[:, None, :] + rot * sin[:, None, :]

    def gelu_tanh(x):
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))

    x = embeds.astype(np.float32)
    tp = "model.language_model.model"
    scale = t.query_pre_attn_scalar**-0.5
    for idx, layer_type in enumerate(t.layer_types):
        lp = f"{tp}.layers.{idx}"
        cos, sin = (cos_full, sin_full) if layer_type == "full_attention" else (cos_slide, sin_slide)
        mask = full_m[0] if layer_type == "full_attention" else slide_m[0]

        res = x
        h = rms_norm(x, f"{lp}.input_layernorm.weight")
        q = (h @ weights.get_f32(f"{lp}.self_attn.q_proj.weight").T).reshape(seq_len, t.num_attention_heads, t.head_dim)
        k = (h @ weights.get_f32(f"{lp}.self_attn.k_proj.weight").T).reshape(seq_len, t.num_key_value_heads, t.head_dim)
        v = (h @ weights.get_f32(f"{lp}.self_attn.v_proj.weight").T).reshape(seq_len, t.num_key_value_heads, t.head_dim)
        q = apply_rope(rms_norm(q, f"{lp}.self_attn.q_norm.weight"), cos, sin).transpose(1, 0, 2)
        k = apply_rope(rms_norm(k, f"{lp}.self_attn.k_norm.weight"), cos, sin).transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        k = np.repeat(k, t.num_key_value_groups, axis=0)
        v = np.repeat(v, t.num_key_value_groups, axis=0)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * scale + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
        attn = np.matmul(probs, v).transpose(1, 0, 2).reshape(seq_len, t.num_attention_heads * t.head_dim)
        x = res + rms_norm(attn @ weights.get_f32(f"{lp}.self_attn.o_proj.weight").T, f"{lp}.post_attention_layernorm.weight")

        res = x
        h = rms_norm(x, f"{lp}.pre_feedforward_layernorm.weight")
        gate = gelu_tanh(h @ weights.get_f32(f"{lp}.mlp.gate_proj.weight").T)
        up = h @ weights.get_f32(f"{lp}.mlp.up_proj.weight").T
        ff = (gate * up) @ weights.get_f32(f"{lp}.mlp.down_proj.weight").T
        x = res + rms_norm(ff, f"{lp}.post_feedforward_layernorm.weight")

    x = rms_norm(x, f"{tp}.norm.weight")
    head = weights.get_rows_f32(f"{tp}.embed_tokens.weight", [cfg.yes_token_index, cfg.no_token_index])
    return (x[-1:] @ head.T)[0]


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_decoder_sliding_window_and_layer_mask_routing(tmp_path: Path):
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.shieldgemma2.graph import build_decoder_engine
    from families.shieldgemma2.tests.test_config import _write_tiny_checkpoint

    _write_tiny_checkpoint(tmp_path, with_weights=False)
    cfg_raw = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    # sliding_window=3 with seq_len=9: layer 0 is sliding_attention, layer 1 is full_attention.
    cfg_raw["text_config"]["sliding_window"] = 3
    (tmp_path / "config.json").write_text(json.dumps(cfg_raw), encoding="utf-8")
    cfg = load_config(tmp_path)

    rng = np.random.default_rng(42)
    tensors = {}
    for name, shape in expected_weight_shapes(cfg).items():
        # Store exact BF16-rounded values in F32 so TRT BF16 and FP32 ref share identical weights.
        raw = rng.normal(0.0, 0.35, size=shape).astype(np.float32)
        tensors[name] = bf16_u16_to_f32(f32_to_bf16_u16(raw))
    save_file(tensors, str(tmp_path / "model.safetensors"))

    weights = CheckpointWeights(tmp_path, cfg)
    seq_len = 9
    plan = build_decoder_engine(
        cfg, weights, min_seq_len=seq_len, opt_seq_len=seq_len, max_seq_len=seq_len, precision="bf16"
    )

    pos = np.arange(seq_len, dtype=np.int32)
    full_m, slide_m = _make_masks_np(seq_len, image_start=2, image_count=4, sliding_window=3)
    _, slide_minus = _make_masks_np(seq_len, image_start=2, image_count=4, sliding_window=2)
    _, slide_plus = _make_masks_np(seq_len, image_start=2, image_count=4, sliding_window=4)

    # Calibrated across 3 random input seeds (seeds 10, 11, 12) on the same tiny BF16 checkpoint:
    # healthy TRT BF16 vs FP32 reference stays well below 0.05 while window-1, window+1, and
    # swapped masks exceed 0.1 on every seed.
    for seed in (10, 11, 12):
        input_rng = np.random.default_rng(seed)
        embeds = bf16_u16_to_f32(
            f32_to_bf16_u16(
                input_rng.normal(0.0, 0.5, size=(seq_len, cfg.text.hidden_size)).astype(np.float32)
            )
        )
        ref_logits = _tiny_decoder_fp32_ref(cfg, weights, embeds, full_m, slide_m)
        trt_logits = _run_trt_plan(
            plan,
            {
                "inputs_embeds": embeds,
                "position_ids": pos,
                "full_attention_mask": full_m,
                "sliding_attention_mask": slide_m,
            },
            "logits",
            (2,),
        )
        healthy_err = float(np.max(np.abs(trt_logits - ref_logits)))
        assert healthy_err < 0.05, f"seed {seed}: healthy TRT decoder drifted: {healthy_err}"

        for label, fm, sm in [
            ("window-1", full_m, slide_minus),
            ("window+1", full_m, slide_plus),
            ("swapped", slide_m, full_m),
        ]:
            bad_logits = _run_trt_plan(
                plan,
                {
                    "inputs_embeds": embeds,
                    "position_ids": pos,
                    "full_attention_mask": fm,
                    "sliding_attention_mask": sm,
                },
                "logits",
                (2,),
            )
            bad_err = float(np.max(np.abs(bad_logits - ref_logits)))
            assert bad_err > 0.08, f"seed {seed}: defective mask ({label}) err={bad_err}"
