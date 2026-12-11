# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chronos-Bolt FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool, engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    DECODER_PROJECTIONS,
    ENCODER_PROJECTIONS,
    calibrate_chronos_bolt,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

D_MODEL, D_FF, LAYERS, HEADS, PATCH, CONTEXT, HORIZON = 256, 512, 2, 4, 16, 256, 16
QUANTILES = [0.1, 0.5, 0.9]


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _write_tiny_chronos_bolt(path: Path, seed: int = 0) -> None:
    """Write a small Chronos-Bolt checkpoint (HF layout) and its config."""
    rng = np.random.default_rng(seed)
    config = {
        "architectures": ["ChronosBoltModelForForecasting"],
        "model_type": "t5",
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "d_kv": D_MODEL // HEADS,
        "num_heads": HEADS,
        "num_layers": LAYERS,
        "num_decoder_layers": LAYERS,
        "dense_act_fn": "relu",
        "layer_norm_epsilon": 1e-6,
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "vocab_size": 2,
        "chronos_config": {
            "context_length": CONTEXT,
            "input_patch_size": PATCH,
            "input_patch_stride": PATCH,
            "prediction_length": HORIZON,
            "quantiles": QUANTILES,
            "use_reg_token": True,
        },
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    outputs = HORIZON * len(QUANTILES)
    tensors = {
        "shared.weight": _rand(rng, 2, D_MODEL),
        "encoder.final_layer_norm.weight": np.ones(D_MODEL, np.float32),
        "decoder.final_layer_norm.weight": np.ones(D_MODEL, np.float32),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": _rand(
            rng, 32, HEADS
        ),
    }
    for prefix, inputs, outs in (
        ("input_patch_embedding", 2 * PATCH, D_MODEL),
        ("output_patch_embedding", D_MODEL, outputs),
    ):
        tensors[f"{prefix}.hidden_layer.weight"] = _rand(rng, D_FF, inputs)
        tensors[f"{prefix}.hidden_layer.bias"] = _rand(rng, D_FF)
        tensors[f"{prefix}.output_layer.weight"] = _rand(rng, outs, D_FF)
        tensors[f"{prefix}.output_layer.bias"] = _rand(rng, outs)
        tensors[f"{prefix}.residual_layer.weight"] = _rand(rng, outs, inputs)
        tensors[f"{prefix}.residual_layer.bias"] = _rand(rng, outs)
    for side, attention in (("encoder", ("SelfAttention",)), ("decoder", ("SelfAttention", "EncDecAttention"))):
        for block in range(LAYERS):
            for index, kind in enumerate(attention):
                prefix = f"{side}.block.{block}.layer.{index}"
                tensors[f"{prefix}.layer_norm.weight"] = np.ones(D_MODEL, np.float32)
                for part in ("q", "k", "v", "o"):
                    tensors[f"{prefix}.{kind}.{part}.weight"] = _rand(rng, D_MODEL, D_MODEL)
            prefix = f"{side}.block.{block}.layer.{len(attention)}"
            tensors[f"{prefix}.layer_norm.weight"] = np.ones(D_MODEL, np.float32)
            tensors[f"{prefix}.DenseReluDense.wi.weight"] = _rand(rng, D_FF, D_MODEL)
            tensors[f"{prefix}.DenseReluDense.wo.weight"] = _rand(rng, D_MODEL, D_FF)
    save_file(tensors, str(path / "model.safetensors"))


def _load(path: Path):
    config = ModelConfig.from_dir(path)
    weights = model_module._load_all_tensors(
        path, precision="fp32", fp32_layers=(), num_encoder_layers=LAYERS, num_decoder_layers=LAYERS
    )
    return config.raw, weights


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's raw config and its fp32 weights as the build loads them."""
    _write_tiny_chronos_bolt(tmp_path)
    raw, weights = _load(tmp_path)
    return raw, weights, tmp_path


def _all_scales(raw: dict, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(raw)}


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight."""
    weight = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07  # e4m3 half-step


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    """An all-zero weight has no usable scale and is refused."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path_factory) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    raw, weights, _ = tiny
    key = scale_key(raw, weights)
    assert key.startswith(
        f"chronos_bolt-d{D_MODEL}-l{LAYERS}-dl{LAYERS}-f{D_FF}-n{HEADS}-c{CONTEXT}-p{PATCH}-w"
    )
    other = tmp_path_factory.mktemp("other")
    _write_tiny_chronos_bolt(other, seed=1)
    assert scale_key(*_load(other)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    raw, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(raw, weights)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its blocks."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        decoder_layers = int(key.split("-dl")[1].split("-")[0])
        raw = {"num_layers": layers, "num_decoder_layers": decoder_layers}
        assert list(scales) == projection_names(raw), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_quantized_modules_leave_the_attention_output_in_fp16() -> None:
    """Encoder q/k/v and feed-forward, decoder cross k/v and feed-forward; no output projection."""
    assert ENCODER_PROJECTIONS == (
        "layer.0.SelfAttention.qkv",
        "layer.1.DenseReluDense.wi",
        "layer.1.DenseReluDense.wo",
    )
    assert DECODER_PROJECTIONS == (
        "layer.1.EncDecAttention.kv",
        "layer.2.DenseReluDense.wi",
        "layer.2.DenseReluDense.wo",
    )


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each module gets FP8 weights in ``[in, out]`` layout; qkv gives three, kv two."""
    raw, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    ctx = calibrate_chronos_bolt(raw, weights, "fp8", precision="fp16")

    assert len(ctx.scales) == LAYERS * (len(ENCODER_PROJECTIONS) + len(DECODER_PROJECTIONS))
    qkv = ctx.scales["encoder.block.1.layer.0.SelfAttention.qkv"]
    assert qkv.input_scale == pytest.approx(0.02)
    assert len(qkv.weights) == 3
    assert all((w.in_features, w.out_features) == (D_MODEL, D_MODEL) for w in qkv.weights)
    kv = ctx.scales["decoder.block.0.layer.1.EncDecAttention.kv"]
    assert len(kv.weights) == 2
    wi = ctx.scales["encoder.block.0.layer.1.DenseReluDense.wi"].weights[0]
    assert (wi.in_features, wi.out_features) == (D_MODEL, D_FF)
    wo = ctx.scales["decoder.block.0.layer.2.DenseReluDense.wo"].weights[0]
    assert (wo.in_features, wo.out_features) == (D_FF, D_MODEL)

    k_weight = np.asarray(weights["encoder.block.1.layer.0.SelfAttention.k.weight"], np.float32)
    packed, scale = quantize_fp8_weight(k_weight)
    assert np.array_equal(qkv.weights[1].packed, packed)
    assert qkv.weights[1].weight_scale == pytest.approx(scale)
    assert not ctx.should_quantize("encoder.block.0.layer.0.SelfAttention.o")
    assert not ctx.should_quantize("decoder.block.0.layer.1.EncDecAttention.q")


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    raw, weights, _ = tiny
    name = "encoder.block.1.layer.1.DenseReluDense.wo"
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda *_: _all_scales(raw, null=(name,))
    )
    ctx = calibrate_chronos_bolt(raw, weights, "fp8", precision="fp16")
    assert not ctx.should_quantize(name)
    assert ctx.should_quantize("encoder.block.0.layer.1.DenseReluDense.wo")


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    raw, weights, _ = tiny
    scales = _all_scales(raw)
    del scales["decoder.block.0.layer.2.DenseReluDense.wi"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"block\.0\.layer\.2\.DenseReluDense\.wi.*calibrate"):
        calibrate_chronos_bolt(raw, weights, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more blocks than the model is a mismatch, not a silent partial build."""
    raw, weights, _ = tiny
    scales = _all_scales(raw)
    scales["encoder.block.9.layer.1.DenseReluDense.wi"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"block\.9"):
        calibrate_chronos_bolt(raw, weights, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    raw, weights, _ = tiny
    weights["encoder.block.0.layer.1.DenseReluDense.wi.weight_scale"] = np.ones(1, np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_chronos_bolt(raw, weights, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    raw, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_chronos_bolt(raw, weights, "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    raw, weights, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_chronos_bolt(raw, weights, "nvfp4", precision="fp16")


class _Writer:
    """Collects what ``build`` writes."""

    def __init__(self):
        self.files = {}

    def set_header(self, **_):
        pass

    def add_bytes(self, name, data):
        self.files[name] = data

    def add_json(self, name, data):
        self.files[name] = data


def _request(model_dir: Path, **overrides):
    values = dict(
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="series_to_quantile_forecast",
        model_dir=str(model_dir),
        precision="fp16",
        max_sequence_length=None,
        quantization="fp8",
        fp32_layers=(),
        mtp_seq_len=None,
        max_prefill_tokens=None,
        tensor_parallel_size=1,
        verbose=False,
        backend="trt",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_refuses_an_unknown_model_config(tiny) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(model_dir), _Writer())


def test_build_refuses_fp8_on_fp32(tiny, monkeypatch) -> None:
    """FP8 needs the fp16 build."""
    raw, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    with pytest.raises(ValueError, match="precision fp16"):
        model_module.build(_request(model_dir, precision="fp32"), _Writer())


def test_build_refuses_fp8_with_fp32_layers(tiny) -> None:
    """Mixed fp32 layers are not combined with FP8."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp32_layers"):
        model_module.build(_request(model_dir, fp32_layers=(0,)), _Writer())


def test_build_refuses_other_quantization_and_precision(tiny) -> None:
    """A quantization other than fp8 or none, or a precision other than fp32 or fp16, is rejected."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(model_dir, quantization="nvfp4"), _Writer())
    with pytest.raises(ValueError, match="'fp32' or 'fp16'"):
        model_module.build(_request(model_dir, precision="bf16", quantization=None), _Writer())


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attributes the build option touches."""

    def __init__(self, routes: str = ""):
        self.profiling_verbosity = None
        self.build_route = None
        self.all_build_routes = routes


def test_fp8_build_options_apply_only_to_quantized_builds() -> None:
    """A quantized build asks for detailed profiling and turns the dual-GEMM route off when listed."""
    quantized = _FakeBuilderConfig("peep:match_dual_gemm,other")
    quantization.configure_fp8_build(quantized, object())
    assert quantized.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert quantized.build_route == "-peep:match_dual_gemm=off"
    unlisted = _FakeBuilderConfig()
    quantization.configure_fp8_build(unlisted, object())
    assert unlisted.build_route is None
    plain = _FakeBuilderConfig("peep:match_dual_gemm")
    quantization.configure_fp8_build(plain, None)
    assert plain.profiling_verbosity is None and plain.build_route is None


# --- calibration tool ---------------------------------------------------------------------


def test_projection_name_maps_shared_inputs_to_one_entry() -> None:
    """q, k, v (self) and k, v (cross) share one entry; norms and residual blocks are skipped."""
    name = calibrate_fp8_scales.projection_name
    for part in ("q", "k", "v"):
        assert (
            name(f"encoder.block.11.layer.0.SelfAttention.{part}")
            == "encoder.block.11.layer.0.SelfAttention.qkv"
        )
    for part in ("k", "v"):
        assert (
            name(f"decoder.block.0.layer.1.EncDecAttention.{part}")
            == "decoder.block.0.layer.1.EncDecAttention.kv"
        )
    assert name("decoder.block.0.layer.1.EncDecAttention.q") == "decoder.block.0.layer.1.EncDecAttention.q"
    assert name("encoder.block.3.layer.1.DenseReluDense.wo") == "encoder.block.3.layer.1.DenseReluDense.wo"
    assert name("encoder.block.3.layer.0.SelfAttention.o") == "encoder.block.3.layer.0.SelfAttention.o"
    assert name("encoder.block.3.layer.1.layer_norm") is None
    assert name("input_patch_embedding.hidden_layer") is None
    assert name("output_patch_embedding.output_layer") is None


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    wo = "layer.1.DenseReluDense.wo"
    scales = {f"encoder.block.{block}.{wo}": 0.01 for block in range(6)}
    scales.update({f"decoder.block.{block}.layer.2.DenseReluDense.wo": 0.5 for block in range(6)})
    scales[f"encoder.block.3.{wo}"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [f"encoder.block.3.{wo}"]
    assert table[f"encoder.block.3.{wo}"] is None
    assert table[f"encoder.block.2.{wo}"] == 0.01
    assert table["decoder.block.3.layer.2.DenseReluDense.wo"] == 0.5


def test_windows_are_left_padded_like_the_engine_input() -> None:
    """Calibration windows use the runtime's NaN left padding and stay within the context length."""
    values = calibrate_fp8_scales.left_pad(np.arange(5.0), 8)
    assert np.isnan(values[:3]).all()
    assert values[3:].tolist() == [0, 1, 2, 3, 4]
    series = [np.arange(3000.0), np.arange(100.0)]
    windows = calibrate_fp8_scales.cut_windows(series, 6, np.random.default_rng(0))
    assert windows.shape == (6, 2048)
    assert (np.isfinite(windows).sum(axis=1) >= 64).all()


def test_calibration_cli_has_fetch_and_calibrate(monkeypatch, tmp_path: Path) -> None:
    """The command line dispatches to fetch and to calibrate with its arguments."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_windows", lambda out, n: seen.update(f=(out, n))
    )
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda m, w: seen.update(c=(m, w)))
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path / "w.npz"), "--count", "10"])
    calibrate_fp8_scales.main(["calibrate", "--model-dir", "m", "--windows", "w.npz"])
    assert seen["f"] == (tmp_path / "w.npz", 10)
    assert seen["c"] == (Path("m"), Path("w.npz"))


# --- engine -------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.trt
def test_dequantize_layers_output_fp16() -> None:
    """Both Dequantize layers of a projection output fp16, and no Cast is added."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (8, 64))
    packed, scale = quantize_fp8_weight(
        np.random.default_rng(0).standard_normal((64, 32)).astype("f")
    )
    ctx = quantization.ChronosBoltQuantContext(
        scales={
            "m": quantization._ModuleScales(0.1, (quantization._FP8Weight(packed, scale, 64, 32),))
        }
    )
    out = ctx.matmul(network, ctx.quantize_input(network, activation, "m"), "m")
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert trt.LayerType.CAST not in [layer.type for layer in layers]
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 2
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out.dtype == trt.float16


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_weights(tiny, monkeypatch) -> None:
    """fp32, fp16 and fp16 + FP8 build from the real build path; FP8 is the smallest plan."""
    raw, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    plans = {}
    for name, overrides in (
        ("fp32", dict(precision="fp32", quantization=None)),
        ("fp16", dict(quantization=None)),
        ("fp8", {}),
    ):
        writer = _Writer()
        model_module.build(_request(model_dir, **overrides), writer)
        plans[name] = writer.files["engine.plan"]
        assert writer.files["runtime.json"]["context_length"] == CONTEXT
    assert len(plans["fp8"]) < len(plans["fp16"])
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plans["fp8"])
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "context",
        "quantile_preds",
    }
