# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MagpieTTS FP8 self-quantization: weights, scales, graph wiring and the calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, graph_ops, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    MagpieQuantContext,
    calibrate_magpie,
    configure_quantized_build,
    keep_unquantized,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

D, FFN, ENC_LAYERS, DEC_LAYERS, HEADS = 128, 256, 2, 2, 4
XA_HEAD, MAX_SRC, TEXT_VOCAB, CODEBOOKS, CB_SIZE, CTX = 32, 16, 40, 2, 24, 3


def _tiny_weights(seed: int = 0) -> dict:
    """A small random weight dict with the keys ``load_weights`` produces."""
    rng = np.random.default_rng(seed)

    def mat(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    def norm(size):
        return np.ones(size, dtype=np.float32)

    w: dict = {
        "_enc_layers": ENC_LAYERS,
        "_dec_layers": DEC_LAYERS,
        "_enc_heads": HEADS,
        "_dec_heads": HEADS,
        "_enc_ffn": FFN,
        "_dec_ffn": FFN,
        "_hidden_size": D,
        "_num_codebooks": CODEBOOKS,
        "_codebook_size": CB_SIZE,
        "_max_source_positions": MAX_SRC,
        "_text_vocab_size": TEXT_VOCAB,
        "_xa_n_heads": 1,
        "_xa_d_head": XA_HEAD,
        "_enc_kernel_size": 3,
        "text_embedding": mat(TEXT_VOCAB, D),
        "enc_pos_embedding": mat(MAX_SRC, D),
        "enc_final_norm": norm(D),
        "dec_pos_embedding": mat(64, D),
        "final_norm": norm(D),
        "w_out": mat(D, CODEBOOKS * CB_SIZE),
        "w_out_bias": mat(CODEBOOKS * CB_SIZE),
        "baked_context_lengths": np.array([CTX], dtype=np.int32),
    }
    for i in range(ENC_LAYERS):
        pk = f"enc_layer.{i}"
        for name in ("w_q", "w_k", "w_v", "w_o"):
            w[f"{pk}.{name}"] = mat(D, D)
        w[f"{pk}.attn_norm"], w[f"{pk}.ffn_norm"] = norm(D), norm(D)
        w[f"{pk}.ffn_conv1_weight"] = mat(FFN, D, 3)
        w[f"{pk}.ffn_conv2_weight"] = mat(D, FFN, 3)
    for i in range(DEC_LAYERS):
        pk = f"layer.{i}"
        for name in ("w_q", "w_k", "w_v", "w_o"):
            w[f"{pk}.{name}"] = mat(D, D)
        w[f"{pk}.cross_w_q"], w[f"{pk}.cross_w_k"] = mat(D, XA_HEAD), mat(D, XA_HEAD)
        w[f"{pk}.cross_w_v"], w[f"{pk}.cross_w_o"] = mat(D, XA_HEAD), mat(XA_HEAD, D)
        w[f"{pk}.w_fc1"], w[f"{pk}.w_fc2"] = mat(D, FFN), mat(FFN, D)
        for name in ("input_norm", "norm_xattn_query", "norm_xattn_memory", "post_attn_norm"):
            w[f"{pk}.{name}"] = norm(D)
    return w


def _all_scales(weights: dict, value: float = 0.02) -> dict[str, float]:
    return {name: value for name in projection_names(weights)}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights with a scale for every projection in place of the committed table."""
    weights = _tiny_weights()
    scales = _all_scales(weights)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    return weights, scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight within e4m3 error."""
    weight = np.random.default_rng(1).standard_normal((32, 16)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    decoded = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(decoded, weight, rtol=0.07, atol=scale)


def test_fp8_weight_rejects_all_zero() -> None:
    """A weight with no positive amax cannot be scaled."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_projections_are_quantized_except_self_attention_output(tiny) -> None:
    """Encoder q/k/v and the decoder projections but the self-attention output and the
    cross-attention K/V get a scale."""
    weights, scales = tiny
    ctx = calibrate_magpie(weights, graph_ops, "fp8")
    unquantized = {f"enc_layer.{i}.w_o" for i in range(ENC_LAYERS)}
    unquantized |= {
        f"layer.{i}.{stem}" for i in range(DEC_LAYERS) for stem in ("w_o", "cross_w_k", "cross_w_v")
    }
    assert set(ctx.scales) == set(scales) - unquantized
    assert len(ctx.scales) == ENC_LAYERS * 3 + DEC_LAYERS * 7
    # The self-attention outputs follow the native fused attention, which TensorRT 11.4 cannot
    # compile with an FP8 Quantize; the cross-attention is decomposed and is quantized, but
    # its K/V run once per sentence in the cross K/V plan and stay fp16.
    assert not ctx.should_quantize("layer.0.w_o") and not ctx.should_quantize("enc_layer.1.w_o")
    assert ctx.should_quantize("layer.1.cross_w_o") and ctx.should_quantize("layer.0.cross_w_q")
    assert not ctx.should_quantize("layer.0.cross_w_k")
    assert not ctx.should_quantize("layer.1.cross_w_v")
    assert ctx.should_quantize("layer.0.w_fc1") and ctx.should_quantize("enc_layer.0.w_q")
    assert ctx.has_fp8_weights
    # The output head and the convolutions are not projections that go through the scale table.
    assert not ctx.should_quantize("w_out") and not ctx.should_quantize(
        "enc_layer.0.ffn_conv1_weight"
    )


def test_projection_without_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection with no activation scale is left in fp16."""
    weights, scales = tiny
    scales = dict(scales)
    del scales["layer.0.cross_w_q"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_magpie(weights, graph_ops, "fp8")
    assert not ctx.should_quantize("layer.0.cross_w_q")
    assert ctx.should_quantize("layer.0.cross_w_o")


def test_outlier_input_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection whose input scale is above 20x the median scale is left in fp16."""
    weights, scales = tiny
    scales = dict(scales)
    scales["layer.1.w_fc2"] = scales["layer.0.w_q"] * 21.0
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_magpie(weights, graph_ops, "fp8")
    assert not ctx.should_quantize("layer.1.w_fc2")
    assert ctx.should_quantize("layer.0.w_fc2")
    assert keep_unquantized({**scales, "layer.1.w_fc2": scales["layer.0.w_q"] * 19.0}) == set()


def test_committed_table_keeps_the_layer_5_fc2_outlier() -> None:
    """In the committed table only layer 5 fc2 (24x the median) is above the outlier factor."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert {key: keep_unquantized(scales) for key, scales in table.items()} == {
        "magpie_tts-h768-e6-d12-f3072": {"layer.5.w_fc2"}
    }


def test_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint with scale or amax tensors raises instead of being quantized twice."""
    weights, _ = tiny
    weights["_quantized_tensors"] = ["decoder.layers.0.pos_ff.proj.weight_scale"]
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_magpie(weights, graph_ops, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_magpie(weights, graph_ops, "nvfp4")


def test_unknown_model_config_is_reported() -> None:
    """A model config with no committed scales raises and names the calibration tool."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_magpie(_tiny_weights(), graph_ops, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has a scale for each projection of every layer."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "no committed activation scales"
    for key, scales in table.items():
        match = re.fullmatch(r"magpie_tts-h(\d+)-e(\d+)-d(\d+)-f(\d+)", key)
        assert match, key
        hidden, enc, dec, ffn = (int(g) for g in match.groups())
        weights = {"_hidden_size": hidden, "_enc_layers": enc, "_dec_layers": dec, "_dec_ffn": ffn}
        assert scale_key(weights) == key
        assert set(scales) == set(projection_names(weights)), key
        assert all(value > 0 for value in scales.values()), key


def test_calibration_context_adds_one_amax_output_per_projection() -> None:
    """The calibration stand-in keeps the plain matmul and marks max(abs(input)) as an output."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    context = calibrate_fp8_scales.CalibrationContext(graph_ops)
    x = network.add_input("x", trt.float32, (5, 8))
    weight = np.ones((8, 4), dtype=np.float32)
    out = context.maybe_quantized_matmul(network, x, 8, 4, weight, "layer.0.w_q")
    assert tuple(out.shape) == (5, 4)
    assert context.outputs == {"layer.0.w_q": "amax_layer_0_w_q"}
    assert network.get_output(0).name == "amax_layer_0_w_q"
    assert tuple(network.get_output(0).shape) == (1, 1)


def _bare_synth(num_cb: int = 2, cb_size: int = 2024, max_src: int = 16):
    """A synthesizer with no engines, for the pure decision logic."""
    torch = pytest.importorskip("torch")
    synth = object.__new__(calibrate_fp8_scales.Synth)
    synth.torch, synth.num_cb, synth.cb_size, synth.max_src = torch, num_cb, cb_size, max_src
    return synth


def test_sampling_masks_special_tokens_and_honours_eos() -> None:
    """Special tokens are never chosen; EOS only counts when it is allowed."""
    synth = _bare_synth()
    torch = synth.torch
    logits = torch.zeros(2, 2024)
    logits[0, 100] = 1.0
    logits[1, calibrate_fp8_scales.EOS_TOKEN] = 5.0
    logits[0, calibrate_fp8_scales.BOS_TOKEN] = 9.0  # a special token, masked
    codes, eos = synth._sample(logits.reshape(-1), forbid_eos=False, force_eos=False)
    assert eos and codes[0] == 100
    codes, eos = synth._sample(logits.reshape(-1), forbid_eos=True, force_eos=False)
    assert not eos and codes[0] == 100
    codes, eos = synth._sample(logits.reshape(-1), forbid_eos=True, force_eos=True)
    assert eos and not codes.any()


def test_attention_prior_follows_the_alignment_peak() -> None:
    """The prior keeps a window around the attended text position and damps the rest."""
    synth = _bare_synth()
    align = np.zeros(16, dtype=np.float32)
    align[4] = 1.0
    counts = np.zeros(16, dtype=np.int64)
    best, prior = synth._update_prior(align, counts, 3, 12)
    assert best == 4 and counts[4] == 1
    prior = prior.numpy()
    assert prior[3] == prior[4] == prior[9] == 1.0
    assert prior[0] == pytest.approx(0.1) and prior[11] == pytest.approx(0.1)
    # Short text keeps the prior open.
    _, short = synth._update_prior(align, np.zeros(16, dtype=np.int64), 0, 4)
    assert short.numpy().min() == 1.0


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The calibration tool command line accepts fetch and calibrate."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_sentences", lambda out, n: seen.update(fetch=(out, n))
    )
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda d, s, n: seen.update(calibrate=(d, s, n))
    )
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path / "s.txt")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--sentences", "s.txt"]
    )
    calibrate_fp8_scales.main()
    assert seen["fetch"] == (tmp_path / "s.txt", 64)
    assert seen["calibrate"] == (tmp_path, Path("s.txt"), 300)


def test_build_requires_fp16_without_overrides(tmp_path: Path) -> None:
    """FP8 builds refuse fp32, fp32 layers and tensor parallelism before loading anything."""
    base = dict(
        mtp_seq_len=None,
        max_prefill_tokens=None,
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="audio_generation",
        model_dir=str(tmp_path),
        quantization="fp8",
        precision="fp16",
        fp32_layers=(),
        tensor_parallel_size=1,
    )
    (tmp_path / "magpie.nemo").write_bytes(b"")
    for change, message in (
        ({"precision": "fp32"}, "fp16"),
        ({"fp32_layers": (3,)}, "fp32_layers"),
        ({"tensor_parallel_size": 2}, "tensor-parallel"),
    ):
        with pytest.raises(ValueError, match=message):
            model.build(SimpleNamespace(**{**base, **change}), None)


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attributes the build options touch."""

    def __init__(self, all_build_routes: str) -> None:
        self.all_build_routes = all_build_routes
        self.build_route = ""
        self.profiling_verbosity = None


@pytest.mark.parametrize(
    ("routes", "expected"),
    [('{"peep:match_dual_gemm": {}}', "-peep:match_dual_gemm=off"), ("", "")],
)
def test_dual_gemm_route_is_set_only_when_listed(routes: str, expected: str) -> None:
    """The FP8 build route is applied only when the TensorRT build lists the knob."""
    ctx = MagpieQuantContext(scales={"layer.0.w_fc1": 0.02}, graph_ops=graph_ops)
    config = _FakeBuilderConfig(routes)
    configure_quantized_build(config, ctx)
    assert config.build_route == expected
    assert config.profiling_verbosity is not None
    unquantized = _FakeBuilderConfig(routes)
    configure_quantized_build(unquantized, None)
    assert unquantized.profiling_verbosity is None


def _tiny_config() -> ModelConfig:
    return ModelConfig(model_type="magpie_tts", raw={"_fp32_layers": ()})


def _fp8_gemm_count(engine) -> int:
    """Number of GEMM layers with an FP8 input in an engine built with detailed profiling."""
    info = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )
    return sum(
        1
        for layer in info["Layers"]
        if isinstance(layer, dict)
        and layer.get("LayerType") == "gemm"
        and any(tensor.get("Datatype") == "FP8" for tensor in layer.get("Inputs", []))
    )


def test_quantized_engines_build(tiny) -> None:
    """The encoder and decoder engines build and run their projections as FP8 GEMMs."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("engine build needs a GPU")
    weights, _ = tiny
    magpie = model._MagpieTTSModel()
    config = _tiny_config()
    ctx = calibrate_magpie(weights, graph_ops, "fp8")

    fp8_decoder = magpie.build_engine(config, weights, 8, precision="fp16", quant_ctx=ctx)
    # The runtime's decode plan reads cross K/V projected once per sentence.
    fp8_projected = magpie.build_engine(
        config, weights, 8, precision="fp16", quant_ctx=ctx, cross_kv_projected=True
    )
    fp8_encoder = magpie.build_vision_engine("", config, weights, precision="fp16", quant_ctx=ctx)

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    decoder = runtime.deserialize_cuda_engine(fp8_decoder)
    names = {decoder.get_tensor_name(i) for i in range(decoder.num_io_tensors)}
    assert {"input_embed", "logits", "present_k_0", "cross_k_0", "cross_attn_weights"} <= names
    projected = runtime.deserialize_cuda_engine(fp8_projected)
    assert "cross_k_0" in {projected.get_tensor_name(i) for i in range(projected.num_io_tensors)}
    encoder = runtime.deserialize_cuda_engine(fp8_encoder)
    assert "encoder_output" in {encoder.get_tensor_name(i) for i in range(encoder.num_io_tensors)}
    # The tiny plans are mostly kernel code, so their size moves with the GPU and the tactics
    # (the FP8 encoder plan came out 3% larger than fp16 on one GPU). Check the built engines
    # for GEMMs that read FP8 instead: fused q/k/v per encoder layer, at least two per decoder
    # layer.
    assert _fp8_gemm_count(encoder) >= ENC_LAYERS
    assert _fp8_gemm_count(decoder) >= 2 * DEC_LAYERS
    assert _fp8_gemm_count(projected) >= 2 * DEC_LAYERS
