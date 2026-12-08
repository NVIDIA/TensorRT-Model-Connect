# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT graph parity and single-safeguard FP16/BF16 precision regression tests for MGP-STR."""

from __future__ import annotations

import pytest

from tools.variant_coverage import covers_variant


def _tiny_cfg():
    from families.mgp_str import config as cfg_mod

    return cfg_mod.MgpstrBundleConfig(
        image_height=8,
        image_width=16,
        patch_height=4,
        patch_width=4,
        num_channels=3,
        max_token_length=5,
        num_character_labels=12,
        num_bpe_labels=50257,
        num_wordpiece_labels=30522,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=1,
        mlp_hidden_dim=256,
        qkv_bias=True,
        layer_norm_eps=1e-5,
        preprocess=cfg_mod.PreprocessConfig(
            height=8,
            width=16,
            resample=3,
            rescale_factor=1.0 / 255.0,
            do_normalize=False,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
        ),
    )


def _random_tiny_weights(cfg, seed: int = 0) -> dict:
    import numpy as np

    from families.mgp_str import config as cfg_mod

    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    for name, shape in cfg_mod.expected_weight_shapes(cfg).items():
        if (
            name.endswith(".norm1.weight")
            or name.endswith(".norm2.weight")
            or name.endswith("norm.weight")
        ):
            weights[name] = (1.0 + 0.05 * rng.standard_normal(shape)).astype(np.float32)
        elif name.endswith(".bias"):
            weights[name] = (0.02 * rng.standard_normal(shape)).astype(np.float32)
        else:
            weights[name] = (0.04 * rng.standard_normal(shape)).astype(np.float32)
    return weights


def _run_trt_plan(plan: bytes, pixel_values, cfg) -> dict:
    import numpy as np
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    want_in_shape = (1, 3, cfg.image_height, cfg.image_width)
    assert engine.get_tensor_mode("pixel_values") == trt.TensorIOMode.INPUT
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert tuple(int(d) for d in context.get_tensor_shape("pixel_values")) == want_in_shape
    assert pixel_values.shape == want_in_shape
    inp_gpu = torch.from_numpy(np.ascontiguousarray(pixel_values, dtype=np.float32)).cuda()
    context.set_tensor_address("pixel_values", int(inp_gpu.data_ptr()))
    outputs_gpu: dict[str, torch.Tensor] = {}
    expected_shapes = {
        "char_logits": (1, cfg.max_token_length, cfg.num_character_labels),
        "bpe_logits": (1, cfg.max_token_length, cfg.num_bpe_labels),
        "wp_logits": (1, cfg.max_token_length, cfg.num_wordpiece_labels),
    }
    for name in ("char_logits", "bpe_logits", "wp_logits"):
        assert engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
        shape = tuple(int(d) for d in context.get_tensor_shape(name))
        trt_dtype = engine.get_tensor_dtype(name)
        assert trt_dtype == trt.float32, f"{name} must be FP32, got {trt_dtype}"
        assert shape == expected_shapes[name], f"{name} shape {shape} != {expected_shapes[name]}"
        buf = torch.empty(shape, dtype=torch.float32, device="cuda")
        context.set_tensor_address(name, int(buf.data_ptr()))
        outputs_gpu[name] = buf

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()
    return {k: v.cpu().numpy() for k, v in outputs_gpu.items()}


def _run_pytorch_reference(cfg, weights: dict, pixel_values) -> dict:
    from transformers import MgpstrConfig, MgpstrForSceneTextRecognition

    from families.mgp_str.tests.common import strict_fp32_cuda

    with strict_fp32_cuda() as torch:
        hf_cfg = MgpstrConfig(
            image_size=[cfg.image_height, cfg.image_width],
            patch_size=[cfg.patch_height, cfg.patch_width],
            num_channels=cfg.num_channels,
            max_token_length=cfg.max_token_length,
            num_character_labels=cfg.num_character_labels,
            num_bpe_labels=cfg.num_bpe_labels,
            num_wordpiece_labels=cfg.num_wordpiece_labels,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            mlp_ratio=cfg.mlp_hidden_dim // cfg.hidden_size,
            qkv_bias=cfg.qkv_bias,
            distilled=False,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        model = MgpstrForSceneTextRecognition(hf_cfg).eval().cuda()
        state = {k: torch.from_numpy(v.copy()) for k, v in weights.items()}
        missing, unexpected = model.load_state_dict(state, strict=True)
        assert not missing and not unexpected
        with torch.no_grad():
            inp = torch.from_numpy(pixel_values.copy()).cuda()
            char_l, bpe_l, wp_l = model(inp).logits
        return {
            "char_logits": char_l.cpu().numpy(),
            "bpe_logits": bpe_l.cpu().numpy(),
            "wp_logits": wp_l.cpu().numpy(),
        }


def _check_variant_parity(precision: str, max_abs_tol: float) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.mgp_str import graph as graph_mod

    cfg = _tiny_cfg()
    weights = _random_tiny_weights(cfg, seed=42)
    rng = np.random.default_rng(7)
    pixels = rng.uniform(0.0, 1.0, size=(1, 3, cfg.image_height, cfg.image_width)).astype(
        np.float32
    )
    ref = _run_pytorch_reference(cfg, weights, pixels)
    plan = graph_mod.build_engine(weights, cfg, precision=precision)
    got = _run_trt_plan(plan, pixels, cfg)
    for key in ("char_logits", "bpe_logits", "wp_logits"):
        assert got[key].shape == ref[key].shape
        assert np.isfinite(got[key]).all()
        diff = float(np.max(np.abs(got[key] - ref[key])))
        assert diff <= max_abs_tol, f"{precision} {key} max abs diff {diff:.3e} > {max_abs_tol:.3e}"
        assert np.array_equal(np.argmax(got[key], axis=-1), np.argmax(ref[key], axis=-1))


@pytest.mark.trt
@covers_variant(precision="fp32")
def test_tiny_graph_parity_fp32() -> None:
    _check_variant_parity("fp32", max_abs_tol=2e-5)


@pytest.mark.trt
@covers_variant(precision="fp16")
def test_tiny_graph_parity_fp16() -> None:
    _check_variant_parity("fp16", max_abs_tol=2e-2)


@pytest.mark.trt
@covers_variant(precision="bf16")
def test_tiny_graph_parity_bf16() -> None:
    _check_variant_parity("bf16", max_abs_tol=8e-2)


def _build_single_mutation_fp16_engine(
    weights: dict, cfg, *, disable_only: str | None = None, allow_tf32: bool = False
) -> bytes:
    """Replica of build_engine(fp16) that disables at most ONE precision safeguard at a time."""
    import numpy as np
    import tensorrt as trt

    from families.mgp_str import graph as graph_mod

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    opts = builder.create_builder_config()
    opts.builder_optimization_level = 3
    if not allow_tf32:
        opts.clear_flag(trt.BuilderFlag.TF32)
    else:
        opts.set_flag(trt.BuilderFlag.TF32)

    g = graph_mod._Graph(net, "fp16")

    def c16(arr: np.ndarray, shape: tuple[int, ...] | None = None):
        a = np.ascontiguousarray(arr, dtype=np.float16)
        return net.add_constant(
            tuple(a.shape if shape is None else shape), g.trt_weights(a)
        ).get_output(0)

    def ln_maybe_bad(x, w, b):
        if disable_only != "fp32_residual_and_layernorm":
            return g.layer_norm_fp32(x, w, b, cfg.layer_norm_eps)
        # Naive FP16 residual stream into FP16 LayerNorm overflows when accumulated residual > 65504.
        x16 = g.cast(x, trt.float16)
        scale16 = c16(w, (1, 1, w.size))
        shift16 = c16(b, (1, 1, b.size))
        layer = net.add_normalization(x16, scale16, shift16, 1 << 2)
        layer.epsilon = float(cfg.layer_norm_eps)
        return g.cast(layer.get_output(0), trt.float32)

    def lin_maybe_bad(x_fp32, w, b, name: str, tag: str):
        if disable_only != tag:
            return g.linear_fp32_accum(x_fp32, w, b, name)
        x16 = g.cast(x_fp32, trt.float16)
        mm16 = net.add_matrix_multiply(
            x16,
            trt.MatrixOperation.NONE,
            c16(w, (1, w.shape[0], w.shape[1])),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if b is not None:
            mm16 = net.add_elementwise(
                mm16, c16(b, (1, 1, b.size)), trt.ElementWiseOperation.SUM
            ).get_output(0)
        return g.cast(mm16, trt.float32)

    pixels = net.add_input("pixel_values", trt.float32, (1, 3, cfg.image_height, cfg.image_width))
    conv = net.add_convolution_nd(
        pixels,
        cfg.hidden_size,
        (cfg.patch_height, cfg.patch_width),
        g.trt_weights(np.asarray(weights["mgp_str.embeddings.proj.weight"], dtype=np.float32)),
        g.trt_weights(np.asarray(weights["mgp_str.embeddings.proj.bias"], dtype=np.float32)),
    )
    conv.stride_nd = (cfg.patch_height, cfg.patch_width)
    flat = net.add_shuffle(conv.get_output(0))
    flat.reshape_dims = (1, cfg.hidden_size, cfg.num_patches)
    flat.second_transpose = (0, 2, 1)
    cat = net.add_concatenation(
        [
            g.const_fp32(weights["mgp_str.embeddings.cls_token"], (1, 1, cfg.hidden_size)),
            flat.get_output(0),
        ]
    )
    cat.axis = 1
    hidden = g.add_fp32(
        cat.get_output(0),
        g.const_fp32(
            weights["mgp_str.embeddings.pos_embed"], (1, cfg.sequence_length, cfg.hidden_size)
        ),
    )

    seq_len = cfg.sequence_length
    for idx in range(cfg.num_hidden_layers):
        p = f"mgp_str.encoder.blocks.{idx}"
        n1 = ln_maybe_bad(hidden, weights[f"{p}.norm1.weight"], weights[f"{p}.norm1.bias"])
        qkv = lin_maybe_bad(
            n1,
            weights[f"{p}.attn.qkv.weight"],
            weights[f"{p}.attn.qkv.bias"],
            f"{p}.attn.qkv",
            "qkv_projection",
        )
        q = net.add_slice(qkv, (0, 0, 0), (1, seq_len, cfg.hidden_size), (1, 1, 1)).get_output(0)
        k = net.add_slice(
            qkv, (0, 0, cfg.hidden_size), (1, seq_len, cfg.hidden_size), (1, 1, 1)
        ).get_output(0)
        v = net.add_slice(
            qkv, (0, 0, 2 * cfg.hidden_size), (1, seq_len, cfg.hidden_size), (1, 1, 1)
        ).get_output(0)
        if disable_only == "attention_qkt":
            q16, k16, v16 = g.cast(q, trt.float16), g.cast(k, trt.float16), g.cast(v, trt.float16)
            raw_s = net.add_matrix_multiply(
                q16, trt.MatrixOperation.NONE, k16, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            s16 = net.add_elementwise(
                raw_s, c16(np.array([[[cfg.head_dim**-0.5]]])), trt.ElementWiseOperation.PROD
            ).get_output(0)
            sm = net.add_softmax(s16)
            sm.axes = 1 << 2
            ctx = g.cast(
                net.add_matrix_multiply(
                    sm.get_output(0), trt.MatrixOperation.NONE, v16, trt.MatrixOperation.NONE
                ).get_output(0),
                trt.float32,
            )
        else:
            q_s = g.mul_fp32(q, g.const_fp32(np.array([[[cfg.head_dim**-0.5]]], dtype=np.float32)))
            scores = net.add_matrix_multiply(
                q_s, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            sm = net.add_softmax(scores)
            sm.axes = 1 << 2
            ctx = net.add_matrix_multiply(
                sm.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
            ).get_output(0)
        attn_out = g.linear_fp32_accum(
            ctx, weights[f"{p}.attn.proj.weight"], weights[f"{p}.attn.proj.bias"], f"{p}.attn.proj"
        )
        hidden = g.add_fp32(hidden, attn_out)
        n2 = ln_maybe_bad(hidden, weights[f"{p}.norm2.weight"], weights[f"{p}.norm2.bias"])
        fc1 = lin_maybe_bad(
            n2,
            weights[f"{p}.mlp.fc1.weight"],
            weights[f"{p}.mlp.fc1.bias"],
            f"{p}.mlp.fc1",
            "mlp_fc1_projection",
        )
        act = net.add_activation(fc1, trt.ActivationType.GELU_ERF).get_output(0)
        fc2 = lin_maybe_bad(
            act,
            weights[f"{p}.mlp.fc2.weight"],
            weights[f"{p}.mlp.fc2.bias"],
            f"{p}.mlp.fc2",
            "mlp_fc2_reduction",
        )
        hidden = g.add_fp32(hidden, fc2)

    for out_name, a3_p, head_p in (
        ("char_logits", "char_a3_module", "char_head"),
        ("bpe_logits", "bpe_a3_module", "bpe_head"),
        ("wp_logits", "wp_a3_module", "wp_head"),
    ):
        if disable_only == "head_logits":
            normed = g.layer_norm_fp32(
                hidden,
                weights[f"{a3_p}.token_norm.weight"],
                weights[f"{a3_p}.token_norm.bias"],
                cfg.layer_norm_eps,
            )
            l0 = graph_mod._grouped_1x1_conv_fp32(
                g,
                normed,
                weights[f"{a3_p}.tokenLearner.0.weight"],
                seq_len,
                cfg.hidden_size,
                f"{a3_p}.tokenLearner.0.weight",
            )
            w1 = g.cast(
                g.const_work(
                    weights[f"{a3_p}.tokenLearner.1.weight"],
                    f"{a3_p}.tokenLearner.1.weight",
                    (1, cfg.max_token_length, cfg.hidden_size),
                ),
                trt.float32,
            )
            sel = net.add_matrix_multiply(
                w1, trt.MatrixOperation.NONE, l0, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            sm = net.add_softmax(sel)
            sm.axes = 1 << 2
            feat = graph_mod._grouped_1x1_conv_fp32(
                g,
                normed,
                weights[f"{a3_p}.feat.weight"],
                seq_len,
                cfg.hidden_size,
                f"{a3_p}.feat.weight",
            )
            pooled = net.add_matrix_multiply(
                sm.get_output(0), trt.MatrixOperation.NONE, feat, trt.MatrixOperation.NONE
            ).get_output(0)
            a3_out = g.layer_norm_fp32(
                pooled,
                weights[f"{a3_p}.norm.weight"],
                weights[f"{a3_p}.norm.bias"],
                cfg.layer_norm_eps,
            )
            logits = lin_maybe_bad(
                a3_out,
                weights[f"{head_p}.weight"],
                weights[f"{head_p}.bias"],
                head_p,
                "head_logits",
            )
        else:
            logits = graph_mod._a3_and_head(g, hidden, weights, cfg, a3_p, head_p)
        logits.name = out_name
        net.mark_output(logits)

    plan = builder.build_serialized_network(net, opts)
    assert plan is not None
    return bytes(plan)


@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_precision_boundaries_are_individually_necessary() -> None:
    """Disable exactly one FP16 safeguard per case and verify that safeguard alone prevents failure."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.mgp_str import graph as graph_mod

    cfg = _tiny_cfg()
    pixels = np.linspace(
        0.1, 0.9, 3 * cfg.image_height * cfg.image_width, dtype=np.float32
    ).reshape(1, 3, cfg.image_height, cfg.image_width)

    w_ln = _random_tiny_weights(cfg, seed=10)
    rng = np.random.default_rng(10)
    # Two finite FP16 terms (40,000 < 65,504) whose residual sum (80,000 > 65,504) overflows an FP16 residual stream.
    w_ln["mgp_str.embeddings.pos_embed"] = np.full(
        (1, cfg.sequence_length, cfg.hidden_size), 40000.0, dtype=np.float32
    )
    w_ln["mgp_str.encoder.blocks.0.attn.proj.bias"] = np.linspace(
        30000.0, 45000.0, cfg.hidden_size, dtype=np.float32
    )
    w_ln["char_head.weight"] = rng.uniform(
        -2.0, 2.0, size=(cfg.num_character_labels, cfg.hidden_size)
    ).astype(np.float32)

    w_qkv = _random_tiny_weights(cfg, seed=14)
    w_qkv["mgp_str.encoder.blocks.0.norm1.bias"] = np.full(
        (cfg.hidden_size,), 32.0, dtype=np.float32
    )
    w_qkv["mgp_str.encoder.blocks.0.attn.qkv.weight"] = np.full(
        (3 * cfg.hidden_size, cfg.hidden_size), 40.0, dtype=np.float32
    )

    w_qkt = _random_tiny_weights(cfg, seed=11)
    # Query bias = 70,000 (> 65,504) overflows when cast to FP16 for attention while K, V remain O(1),
    # keeping FP32 QK^T well-conditioned (~1e3) and matching PyTorch FP32 to < 1e-5.
    qkv_b = np.zeros((3 * cfg.hidden_size,), dtype=np.float32)
    qkv_b[: cfg.hidden_size] = 70000.0
    w_qkt["mgp_str.encoder.blocks.0.attn.qkv.bias"] = qkv_b
    w_qkt["mgp_str.encoder.blocks.0.attn.proj.weight"] = np.full(
        (cfg.hidden_size, cfg.hidden_size), 0.5, dtype=np.float32
    )
    w_qkt["char_head.weight"] = np.full(
        (cfg.num_character_labels, cfg.hidden_size), 1.0, dtype=np.float32
    )

    w_fc1 = _random_tiny_weights(cfg, seed=15)
    w_fc1["mgp_str.encoder.blocks.0.norm2.bias"] = np.full(
        (cfg.hidden_size,), 32.0, dtype=np.float32
    )
    w_fc1["mgp_str.encoder.blocks.0.mlp.fc1.weight"] = np.full(
        (cfg.mlp_hidden_dim, cfg.hidden_size), 40.0, dtype=np.float32
    )
    w_fc1["mgp_str.encoder.blocks.0.mlp.fc2.weight"] = np.full(
        (cfg.hidden_size, cfg.mlp_hidden_dim), 1.0, dtype=np.float32
    )

    w_mlp = _random_tiny_weights(cfg, seed=12)
    w_mlp["mgp_str.encoder.blocks.0.mlp.fc1.bias"] = np.full(
        (cfg.mlp_hidden_dim,), 32.0, dtype=np.float32
    )
    w_mlp["mgp_str.encoder.blocks.0.mlp.fc2.weight"] = np.full(
        (cfg.hidden_size, cfg.mlp_hidden_dim), 12.0, dtype=np.float32
    )

    w_head = _random_tiny_weights(cfg, seed=13)
    w_head["char_a3_module.norm.bias"] = np.full((cfg.hidden_size,), 32.0, dtype=np.float32)
    w_head["char_head.weight"] = np.full(
        (cfg.num_character_labels, cfg.hidden_size), 40.0, dtype=np.float32
    )

    for label, weights in (
        ("fp32_residual_and_layernorm", w_ln),
        ("qkv_projection", w_qkv),
        ("attention_qkt", w_qkt),
        ("mlp_fc1_projection", w_fc1),
        ("mlp_fc2_reduction", w_mlp),
        ("head_logits", w_head),
    ):
        # Round projection weights to FP16 on both sides so the oracle isolates FP32 graph arithmetic.
        fp16_matched = {
            k: (
                v.astype(np.float16).astype(np.float32)
                if not k.endswith(".bias")
                and not k.startswith("mgp_str.embeddings.")
                and "norm" not in k
                else v
            )
            for k, v in weights.items()
        }
        ref = _run_pytorch_reference(cfg, fp16_matched, pixels)
        mutated_out = _run_trt_plan(
            _build_single_mutation_fp16_engine(fp16_matched, cfg, disable_only=label), pixels, cfg
        )
        guarded_out = _run_trt_plan(
            graph_mod.build_engine(fp16_matched, cfg, precision="fp16"), pixels, cfg
        )

        ref_scale = max(1e-3, float(np.max(np.abs(ref["char_logits"]))))
        mutated_bad = not np.isfinite(mutated_out["char_logits"]).all() or (
            float(np.max(np.abs(mutated_out["char_logits"] - ref["char_logits"]))) / ref_scale > 0.1
        )
        assert mutated_bad, f"disabling single safeguard {label} did not break FP16 output"

        for key in ("char_logits", "bpe_logits", "wp_logits"):
            assert np.isfinite(guarded_out[key]).all(), f"{label} {key} produced non-finite output"
            rel_err = float(
                np.max(np.abs(guarded_out[key] - ref[key]))
                / max(1.0, float(np.max(np.abs(ref[key]))))
            )
            assert rel_err <= 2e-2, f"{label} {key} relative error {rel_err:.3e}"


@pytest.mark.trt
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
def test_fp16_and_bf16_builds_clear_tf32_for_fp32_accumulations() -> None:
    """With exact power-of-two weights, FP32 projections in fp16/bf16 builds must keep 23-bit significands."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.mgp_str import config as cfg_mod, graph as graph_mod

    cfg = _tiny_cfg()
    weights = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in cfg_mod.expected_weight_shapes(cfg).items()
    }
    for name in weights:
        if (
            name.endswith("norm.weight")
            or name.endswith(".norm1.weight")
            or name.endswith(".norm2.weight")
        ):
            weights[name].fill(1.0)
    # Exact FP16/BF16 weight (1.0) multiplied by a 23-bit FP32 bias (1.0 + 2**-13) that TF32 truncates to 1.0!
    fine_bias = np.float32(1.0 + 2.0**-13)
    weights["char_a3_module.norm.bias"].fill(fine_bias)
    weights["char_head.weight"][0, :] = (
        1.0  # sum of 64 * (1 + 2**-13) = 64 + 64 * 2**-13 = 64.0078125
    )

    pixels = np.zeros((1, 3, cfg.image_height, cfg.image_width), dtype=np.float32)
    ref = _run_pytorch_reference(cfg, weights, pixels)
    for prec in ("fp16", "bf16"):
        got = _run_trt_plan(graph_mod.build_engine(weights, cfg, precision=prec), pixels, cfg)
        assert got["char_logits"].shape == ref["char_logits"].shape
        err = float(np.max(np.abs(got["char_logits"] - ref["char_logits"])))
        # TF32 drops the 2**-13 bit across 64 channels (64 * 2**-13 = 0.0078125 error); IEEE FP32 is < 1e-5.
        assert err <= 1e-4, f"{prec} lost IEEE FP32 mantissa bits (err={err:.3e})"
