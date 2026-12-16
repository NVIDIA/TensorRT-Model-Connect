# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT graph parity and precision-regression tests for LASR CTC."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from families.lasr import config as cfg_mod
from families.lasr.checkpoint import Checkpoint


def _run_trt(network_fn, input_shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
             inputs: dict[str, np.ndarray], *, precision: str = "fp32") -> dict[str, np.ndarray]:
    tensorrt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from families.lasr.graph import Graph

    assert torch.cuda.is_available()

    logger = tensorrt.Logger(tensorrt.Logger.WARNING)
    builder = tensorrt.Builder(logger)
    network = builder.create_network(1 << int(tensorrt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    bcfg = builder.create_builder_config()
    bcfg.builder_optimization_level = 3
    bcfg.clear_flag(tensorrt.BuilderFlag.TF32)
    work = tensorrt.bfloat16 if precision == "bf16" else tensorrt.float32
    graph = Graph(network, work)
    network_fn(graph)
    profile = builder.create_optimization_profile()
    for name, (mn, op, mx) in input_shapes.items():
        profile.set_shape(name, mn, op, mx)
    bcfg.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, bcfg)
    del graph
    assert plan is not None
    runtime = tensorrt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    ctx = engine.create_execution_context()

    tensors: dict[str, torch.Tensor] = {}
    for name, arr in inputs.items():
        t = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        tensors[name] = t
        ctx.set_input_shape(name, tuple(t.shape))
        ctx.set_tensor_address(name, int(t.data_ptr()))
    outputs: dict[str, torch.Tensor] = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == tensorrt.TensorIOMode.OUTPUT:
            shape = tuple(ctx.get_tensor_shape(name))
            dt = engine.get_tensor_dtype(name)
            tdt = {tensorrt.float32: torch.float32, tensorrt.int32: torch.int32}[dt]
            out = torch.empty(shape, dtype=tdt, device="cuda")
            outputs[name] = out
            ctx.set_tensor_address(name, int(out.data_ptr()))
    stream = torch.cuda.current_stream()
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {k: v.cpu().numpy() for k, v in outputs.items()}


def _make_synthetic_lasr(tmp_path: Path, *, num_layers: int = 2, conv_kernel_size: int = 32,
                         num_heads: int = 4, num_kv_heads: int = 4, hidden_size: int = 32,
                         attention_bias: bool = False, convolution_bias: bool = False):
    torch = pytest.importorskip("torch")
    from safetensors.numpy import save_file
    from transformers import LasrCTCConfig, LasrForCTC

    torch.manual_seed(42)
    enc_dict = {
        "model_type": "lasr_encoder",
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "hidden_act": "silu",
        "attention_bias": attention_bias,
        "convolution_bias": convolution_bias,
        "conv_kernel_size": conv_kernel_size,
        "subsampling_conv_channels": 16,
        "subsampling_conv_kernel_size": 5,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 32,
        "max_position_embeddings": 256,
        "layer_norm_eps": 1e-6,
        "feed_forward_residual_weights": [1.5, 0.5],
        "conv_residual_weights": [2.0, 1.0],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    ctc_cfg = LasrCTCConfig(vocab_size=24, pad_token_id=0, encoder_config=enc_dict)
    ctc_cfg.encoder_config.num_key_value_heads = num_kv_heads
    model = LasrForCTC(ctc_cfg).eval()
    # Populate non-trivial BatchNorm running stats so eps=1e-5 vs 1e-6 and shift/scale are exercised.
    rng = np.random.default_rng(123)
    with torch.no_grad():
        for layer in model.encoder.layers:
            layer.conv.norm.running_mean.copy_(torch.from_numpy(rng.normal(0.0, 0.3, hidden_size).astype(np.float32)))
            layer.conv.norm.running_var.copy_(torch.from_numpy(rng.uniform(0.05, 1.5, hidden_size).astype(np.float32)))
            layer.conv.norm.weight.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, hidden_size).astype(np.float32)))
            layer.conv.norm.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.2, hidden_size).astype(np.float32)))

    state = {}
    for k, v in model.state_dict().items():
        state[k] = v.detach().cpu().numpy()
    save_file(state, str(tmp_path / "model.safetensors"))

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "lasr_ctc",
        "vocab_size": 24,
        "pad_token_id": 0,
        "encoder_config": {
            "model_type": "lasr_encoder",
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "hidden_act": "silu",
            "attention_bias": attention_bias,
            "convolution_bias": convolution_bias,
            "conv_kernel_size": conv_kernel_size,
            "subsampling_conv_channels": 16,
            "subsampling_conv_kernel_size": 5,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 32,
            "max_position_embeddings": 256,
            "layer_norm_eps": 1e-6,
            "feed_forward_residual_weights": [1.5, 0.5],
            "conv_residual_weights": [2.0, 1.0],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
    }), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "feature_extractor": {
            "feature_extractor_type": "LasrFeatureExtractor",
            "feature_size": 32,
            "sampling_rate": 16000,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
        },
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LasrTokenizer",
        "pad_token": "<epsilon>",
    }), encoding="utf-8")
    cfg = cfg_mod.resolve(tmp_path, {"<epsilon>": 0})
    return model, cfg


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_synthetic_lasr_full_network_matches_transformers(tmp_path: Path, precision: str):
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from transformers import LasrFeatureExtractor

    from families.lasr.encoder import build_network

    saved = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        model, cfg = _make_synthetic_lasr(tmp_path, num_layers=2, conv_kernel_size=32)
        model = model.cuda().eval()
        fe = LasrFeatureExtractor(feature_size=32, sampling_rate=16000, hop_length=160, n_fft=512, win_length=400)
        rng = np.random.default_rng(9)
        clip = (rng.standard_normal(16000) * 0.25).astype(np.float32)
        feats = fe._torch_extract_fbank_features(torch.from_numpy(clip).unsqueeze(0), "cpu").to(torch.float32).cuda()
        with torch.no_grad():
            ref_logits = model(input_features=feats).logits[0].cpu().numpy()
        assert np.all(np.isfinite(ref_logits)), "reference logits at opt length must be finite"
        ref_ids = ref_logits.argmax(axis=-1).astype(np.int32)

        limits = cfg_mod.sample_limits(cfg, 32000)
        max_clip = (rng.standard_normal(limits["max_samples"]) * 0.25).astype(np.float32)
        max_feats = (
            fe._torch_extract_fbank_features(torch.from_numpy(max_clip).unsqueeze(0), "cpu").to(torch.float32).cuda()
        )
        with torch.no_grad():
            max_ref_logits = model(input_features=max_feats).logits[0].cpu().numpy()
        assert np.all(np.isfinite(max_ref_logits)), "reference logits at max length must be finite"
        max_ref_ids = max_ref_logits.argmax(axis=-1).astype(np.int32)
        assert max_ref_ids.shape == (limits["max_output_frames"],)
        with Checkpoint(tmp_path, cfg) as ckpt:
            for sample_clip, expected_ids in ((clip, ref_ids), (max_clip, max_ref_ids)):
                out = _run_trt(
                    lambda g: build_network(g, ckpt, cfg, limits["max_samples"], limits["max_output_frames"]),
                    {"waveform": ((limits["min_samples"],), (16000,), (limits["max_samples"],))},
                    {"waveform": sample_clip},
                    precision=precision,
                )
                trt_ids = out["frame_ids"]
                assert trt_ids.shape == expected_ids.shape
                if precision == "fp32":
                    assert np.array_equal(trt_ids, expected_ids)
                else:
                    # BF16 on random weights: verify finite valid IDs and strong agreement.
                    assert np.all((trt_ids >= 0) & (trt_ids < cfg.vocab_size))
                    agreement = float(np.mean(trt_ids == expected_ids))
                    assert agreement >= 0.85, f"BF16 synthetic agreement {agreement:.3f} too low"
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cudnn.allow_tf32 = saved[1]


@pytest.mark.gpu
@pytest.mark.trt
def test_even_kernel_conv_module_matches_pytorch_asymmetric_same_padding(tmp_path: Path):
    """Verify k=32 depthwise conv uses left=15, right=16 padding and BatchNorm eps=1e-5."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from families.lasr.encoder import _convolution
    from families.lasr.graph import Graph

    saved = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        model, cfg = _make_synthetic_lasr(tmp_path, num_layers=1, conv_kernel_size=32)
        # Small variance near 1e-5 makes eps=1e-5 vs 1e-6 visibly distinct.
        with torch.no_grad():
            model.encoder.layers[0].conv.norm.running_var.fill_(1e-5)
        from safetensors.numpy import save_file
        save_file({k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
                  str(tmp_path / "model.safetensors"))

        rng = np.random.default_rng(11)
        x_np = rng.standard_normal((23, cfg.encoder.hidden_size)).astype(np.float32)
        with torch.no_grad():
            ref = model.encoder.layers[0].conv(torch.from_numpy(x_np).unsqueeze(0)).squeeze(0).numpy()

        with Checkpoint(tmp_path, cfg) as ckpt:
            def _build(g: Graph):
                inp = g.network.add_input("x", trt.float32, (-1, cfg.encoder.hidden_size))
                out = _convolution(g, ckpt, cfg, inp, "encoder.layers.0.conv", g.dim(inp, 0))
                out.name = "y"
                g.network.mark_output(out)

            y = _run_trt(
                _build,
                {"x": ((4, cfg.encoder.hidden_size), (23, cfg.encoder.hidden_size), (64, cfg.encoder.hidden_size))},
                {"x": x_np},
                precision="fp32",
            )["y"]
        assert y.shape == ref.shape
        assert float(np.max(np.abs(y - ref))) < 1e-4
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cudnn.allow_tf32 = saved[1]


@pytest.mark.gpu
@pytest.mark.trt
def test_first_argmax_flags_nonfinite_logits_and_prescaled_attention_avoids_overflow(tmp_path: Path):
    """Precision regressions: non-finite logits emit sentinel V; large Q/K scale before dot product."""
    trt = pytest.importorskip("tensorrt")
    from families.lasr.encoder import _attention, add_subsampler, first_argmax
    from families.lasr.graph import Graph

    # 1. first_argmax sentinel on NaN / +Inf / -Inf rows and lowest index on exact ties.
    def _build_argmax(g: Graph):
        logits = g.network.add_input("logits", trt.float32, (-1, 6))
        ids = first_argmax(g, logits)
        ids.name = "ids"
        g.network.mark_output(ids)

    sample = np.array([
        [1.0, 3.0, 3.0, 2.0, 0.0, -1.0],
        [0.0, np.nan, 5.0, 1.0, 0.0, 0.0],
        [0.0, np.inf, 1.0, 0.0, 0.0, 0.0],
        [0.0, -np.inf, 1.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    ids = _run_trt(_build_argmax, {"logits": ((1, 6), (4, 6), (8, 6))}, {"logits": sample})["ids"]
    assert ids.tolist() == [1, 6, 6, 6]

    # 2. Pre-scaled attention query: values whose unscaled Q@K^T would overflow FP32 (~1e20 * 1e20)
    #    remain finite when scaled by head_dim**-0.5 before matmul.
    model, cfg = _make_synthetic_lasr(tmp_path, num_layers=1, conv_kernel_size=4, hidden_size=32)
    del model
    from safetensors.numpy import save_file
    with Checkpoint(tmp_path, cfg) as ckpt:
        state = {}
        for name, shape in ckpt._expected.items():
            if name.endswith("num_batches_tracked"):
                state[name] = np.array(0, dtype=np.int64)
            else:
                state[name] = ckpt.tensor(name)
    # Identity Q/K/V/O projections.
    eye = np.eye(32, dtype=np.float32)
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        state[f"encoder.layers.0.self_attn.{proj}.weight"] = eye
    save_file(state, str(tmp_path / "model.safetensors"))

    # Single frame (pos=0 -> cos=1, sin=0) with all 8 head channels = 7.5e18:
    # unscaled Q@K^T = 8 * (7.5e18)^2 = 4.50e38 > FP32 max (3.40e38) -> +inf -> softmax NaN,
    # whereas scaling Q by 1/sqrt(8) first yields 8 * (7.5e18 / sqrt(8)) * 7.5e18 = 1.59e38 (finite).
    x_large = np.full((1, 32), 7.5e18, dtype=np.float32)
    # Negative control: unscaled FP32 dot product overflows on this exact input.
    unscaled_dot = np.dot(x_large[0, :8], x_large[0, :8])
    assert not np.isfinite(unscaled_dot), "negative control must overflow unscaled FP32 dot product"
    from families.lasr.constants import rope_tables
    cos_t, sin_t = rope_tables(8, 8, 10000.0)
    with Checkpoint(tmp_path, cfg) as ckpt:
        def _build_attn(g: Graph):
            inp = g.network.add_input("x", trt.float32, (-1, 32))
            frames = g.dim(inp, 0)
            cos = g.reshape(g.rows(g.constant(cos_t, trt.float32), frames), (1, 1, -1, 8))
            sin = g.reshape(g.rows(g.constant(sin_t, trt.float32), frames), (1, 1, -1, 8))
            out = _attention(g, ckpt, cfg, inp, "encoder.layers.0.self_attn", cos, sin, frames)
            out.name = "y"
            g.network.mark_output(out)

        y = _run_trt(_build_attn, {"x": ((1, 32), (4, 32), (8, 32))}, {"x": x_large}, precision="fp32")["y"]
    assert np.all(np.isfinite(y)), "pre-scaled FP32 attention produced non-finite output"
    np.testing.assert_allclose(y, x_large, rtol=1e-5, atol=0.0)
    # Verify an unscaled TRT matmul->softmax control actually produces non-finite scores/output.
    def _build_unscaled_control(g: Graph):
        inp = g.network.add_input("x", trt.float32, (-1, 32))
        q = g.transpose(g.reshape(inp, (1, -1, 4, 8)), (0, 2, 1, 3))
        scores = g.scale(g.matmul(q, q, transpose_right=True), 8 ** -0.5)
        probs = g.softmax32(scores, 3)
        out = g.reshape(g.transpose(g.matmul(probs, q), (0, 2, 1, 3)), (-1, 32))
        out.name = "y"
        g.network.mark_output(out)

    y_bad = _run_trt(_build_unscaled_control, {"x": ((1, 32), (4, 32), (8, 32))}, {"x": x_large}, precision="fp32")["y"]
    assert not np.all(np.isfinite(y_bad)), "unscaled TRT control must overflow on x_large"
    assert add_subsampler is not None


@pytest.mark.gpu
@pytest.mark.trt
def test_front_end_large_finite_pcm_matches_fp64_reference_without_overflow():
    """Large finite PCM (1e18) overflows unscaled FP32 power spectrum but stays accurate with peak scaling."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from transformers import LasrFeatureExtractor

    from families.lasr.constants import dft_basis, mel_filterbank
    from families.lasr.encoder import add_front_end
    from families.lasr.graph import Graph

    fe_cfg = cfg_mod.FrontEnd(
        sample_rate=16000, n_fft=512, win_length=400, hop_length=160, n_mels=128, padding_value=0.0,
    )
    ref_fe = LasrFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=512, win_length=400)

    def _build_fe(g: Graph):
        wave = g.network.add_input("waveform", trt.float32, (-1,))
        out = add_front_end(g, wave, fe_cfg, fe_cfg.mel_frames(4000))
        out.name = "feats"
        g.network.mark_output(out)

    rng = np.random.default_rng(19)
    # 2400 samples with win_length=400, hop_length=160 -> 13 windows; last window covers [1920, 2319].
    mixed_interior = (rng.standard_normal(2400) * 0.25).astype(np.float32)
    mixed_interior[2120] = np.float32(1.0e30)  # center of last window (hann == 1.0)
    mixed_endpoint = (rng.standard_normal(2400) * 0.25).astype(np.float32)
    mixed_endpoint[2319] = np.float32(1.0e30)  # exact zero Hann endpoint of last window
    for label, clip, tol, expect_unscaled_overflow in [
        ("constant_1e18", np.full(2400, 1.0e18, dtype=np.float32), 0.1, True),
        ("random_1e18", (rng.standard_normal(2400) * 1.0e18).astype(np.float32), 1e-3, True),
        ("mixed_quiet_and_1e30_interior", mixed_interior, 1e-3, True),
        ("mixed_quiet_and_1e30_hann_endpoint", mixed_endpoint, 1e-3, False),
    ]:
        if expect_unscaled_overflow:
            spec = torch.nn.functional.conv1d(
                torch.from_numpy(clip).view(1, 1, -1),
                torch.from_numpy(dft_basis(fe_cfg))[:, None, :],
                stride=fe_cfg.hop_length,
            )
            bins = fe_cfg.bins
            unscaled_power = (spec[:, :bins, :] ** 2 + spec[:, bins:, :] ** 2).transpose(1, 2)
            unscaled_mel = torch.matmul(unscaled_power, torch.from_numpy(mel_filterbank(fe_cfg)))
            assert not bool(torch.isfinite(unscaled_mel).all()), f"unscaled control must overflow on {label}"

        ref = ref_fe._torch_extract_fbank_features(torch.from_numpy(clip).unsqueeze(0), "cpu")[0].to(torch.float32).numpy()
        got = _run_trt(_build_fe, {"waveform": ((400,), (2400,), (4000,))}, {"waveform": clip}, precision="fp32")["feats"]
        assert got.shape == ref.shape
        assert np.all(np.isfinite(got)), f"scaled front end produced non-finite values on {label}"
        max_diff = float(np.max(np.abs(got - ref)))
        assert max_diff < tol, f"scaled front end differs from FP64 reference by {max_diff} (tol {tol}) on {label}"
