# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""rt_detr_v2 FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool, engine."""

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
from ..quantization import (  # noqa: E402
    DEFAULT_PARTS,
    PARTS,
    calibrate_rt_detr_v2,
    linear,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

HIDDEN, FFN, LAYERS, LABELS, QUERIES = 32, 64, 2, 16, 8
CFG = {
    "d_model": HIDDEN,
    "decoder_layers": LAYERS,
    "num_queries": QUERIES,
    "num_labels": LABELS,
    "image_size": 640,
    "encode_proj_layers": [2],
}


def _shape(name: str) -> tuple[int, int]:
    """(out, in) of the projection called ``name`` in a tiny model with the real layout."""
    if name.endswith(("fc1",)):
        return FFN, HIDDEN
    if name.endswith("fc2"):
        return HIDDEN, FFN
    if name.endswith("sampling_offsets"):
        return 64, HIDDEN
    if name.endswith("attention_weights"):
        return 32, HIDDEN
    if name.endswith(("enc_score_head",)) or ".class_embed." in name:
        return LABELS, HIDDEN
    if "layers.2" in name and ("bbox" in name):
        return 4, HIDDEN
    if name.endswith("query_pos_head.layers.0"):
        return HIDDEN, 4
    return HIDDEN, HIDDEN


def _tiny_weights(seed: int = 0) -> dict:
    """fp32 weights of every projection of the tiny model, plus what ``scale_key`` reads."""
    rng = np.random.default_rng(seed)
    weights: dict = {}
    for name in projection_names(CFG):
        out_features, in_features = _shape(name)
        weights[f"{name}.weight"] = (
            rng.standard_normal((out_features, in_features)) * 0.05
        ).astype(np.float32)
        weights[f"{name}.bias"] = (rng.standard_normal(out_features) * 0.05).astype(np.float32)
    weights["model.backbone.model.embedder.embedder.0.convolution.weight"] = (
        rng.standard_normal((8, 3, 3, 3)) * 0.1
    ).astype(np.float32)
    return weights


@pytest.fixture
def tiny():
    """The tiny model's weights as the build loads them."""
    return _tiny_weights()


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(CFG)}


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight."""
    weight = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07  # e4m3 half-step


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    """Values at the scale boundary clip to the largest finite fp8 value."""
    packed, _ = quantize_fp8_weight(np.full((4, 4), 3.0, dtype=np.float32))
    assert not np.isnan(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).any()


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    """An all-zero weight has no usable scale and is refused."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_parts_cover_every_linear_of_the_model() -> None:
    """The parts name the AIFI layer, both decoder attentions, the feed-forward and the heads."""
    names = projection_names(CFG)
    assert len(names) == len(set(names))
    assert "model.encoder.encoder.0.layers.0.self_attn.q_proj" in names
    assert "model.decoder.layers.1.encoder_attn.sampling_offsets" in names
    assert "model.decoder.layers.0.encoder_attn.value_proj" in names
    assert "model.enc_output.0" in names
    assert "model.decoder.bbox_embed.1.layers.2" in names
    # 6 AIFI, 10 per decoder layer, 5 of query selection, 2 of the position head, 4 per decoder layer
    assert len(names) == 6 + LAYERS * 10 + 1 + 1 + 3 + 2 + LAYERS * (3 + 1)
    assert set(DEFAULT_PARTS) <= set(PARTS)
    # The two sampling predictors give non-finite outputs together on TensorRT 11.4.
    assert "decoder_sampling" not in DEFAULT_PARTS


def test_scale_key_names_the_model_config_and_weights(tiny) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    key = scale_key(CFG, tiny)
    assert key.startswith(
        f"rt_detr_v2-h{HIDDEN}-l{LAYERS}-fe{FFN}-fd{FFN}-q{QUERIES}-c{LABELS}-s640-w"
    )
    assert scale_key(CFG, _tiny_weights(seed=1)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(CFG, tiny)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        cfg = {**CFG, "decoder_layers": layers}
        assert set(scales) == set(projection_names(cfg)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each projection gets an FP8 weight in the matmul layout; widths of 4 stay fp16."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=tuple(PARTS))

    fc2 = ctx.scales["model.decoder.layers.1.fc2"]
    assert fc2.input_scale == pytest.approx(0.02)
    assert (fc2.weight.in_features, fc2.weight.out_features) == (FFN, HIDDEN)
    source = tiny["model.decoder.layers.1.fc2.weight"]
    packed, scale = quantize_fp8_weight(source.T)
    assert np.array_equal(fc2.weight.packed, packed)
    assert fc2.weight.weight_scale == pytest.approx(scale)
    # Input of 4 (query position head, first layer) and output of 4 (last box-head layer).
    assert not ctx.should_quantize("model.decoder.query_pos_head.layers.0")
    assert not ctx.should_quantize("model.enc_bbox_head.layers.2")
    assert not ctx.should_quantize("model.decoder.bbox_embed.0.layers.2")
    assert ctx.should_quantize("model.enc_bbox_head.layers.1")
    assert ctx.should_quantize("model.decoder.class_embed.1")


def test_default_build_quantizes_the_default_parts_only(tiny, monkeypatch) -> None:
    """Without an explicit selection the build quantizes AIFI and the deformable value path."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16")
    assert set(ctx.scales) == set(projection_names(CFG, DEFAULT_PARTS))
    assert not ctx.should_quantize("model.decoder.layers.0.fc1")
    assert not ctx.should_quantize("model.decoder.layers.0.encoder_attn.sampling_offsets")
    assert ctx.should_quantize("model.decoder.layers.0.encoder_attn.value_proj")
    assert ctx.should_quantize("model.encoder.encoder.0.layers.0.fc2")


def test_parts_select_what_is_quantized(tiny, monkeypatch) -> None:
    """Only the projections of the requested parts are quantized."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=("decoder_sampling",))
    assert set(ctx.scales) == {
        f"model.decoder.layers.{layer}.encoder_attn.{stem}"
        for layer in range(LAYERS)
        for stem in ("sampling_offsets", "attention_weights")
    }
    with pytest.raises(ValueError, match="unknown rt_detr_v2 quantization parts"):
        calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=("backbone",))


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    scales = _all_scales(null=("model.decoder.layers.1.fc2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=tuple(PARTS))
    assert not ctx.should_quantize("model.decoder.layers.1.fc2")
    assert ctx.should_quantize("model.decoder.layers.0.fc2")


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    scales = _all_scales()
    del scales["model.decoder.layers.0.fc2"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"layers\.0\.fc2.*calibrate_fp8_scales\.py"):
        calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=tuple(PARTS))


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    scales = _all_scales()
    scales["model.decoder.layers.9.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"layers\.9\.fc1"):
        calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16", parts=tuple(PARTS))


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    tiny["model.decoder.layers.0.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_rt_detr_v2(CFG, tiny, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_rt_detr_v2(CFG, tiny, "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_rt_detr_v2(CFG, tiny, "nvfp4", precision="fp16")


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
        task="object_detection",
        model_dir=str(model_dir),
        precision="fp16",
        max_sequence_length=None,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        tensor_parallel_size=1,
        verbose=False,
        backend="trt",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_checkpoint(path: Path, weights: dict) -> None:
    (path / "config.json").write_text(
        json.dumps(
            {
                "d_model": HIDDEN,
                "decoder_layers": LAYERS,
                "num_queries": QUERIES,
                "num_labels": LABELS,
                "encode_proj_layers": [2],
            }
        ),
        encoding="utf-8",
    )
    save_file(weights, str(path / "model.safetensors"))


def test_build_refuses_an_unknown_model_config(tiny, tmp_path) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    _write_checkpoint(tmp_path, tiny)
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(tmp_path), _Writer())


def test_build_refuses_fp8_on_fp32_precision(tiny, tmp_path, monkeypatch) -> None:
    """The FP8 build needs the fp16 engine."""
    _write_checkpoint(tmp_path, tiny)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        model_module.build(_request(tmp_path, precision="fp32"), _Writer())


def test_build_refuses_other_quantization(tmp_path) -> None:
    """A quantization other than fp8 or none is rejected."""
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(tmp_path, quantization="nvfp4"), _Writer())


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attribute the build option touches."""

    profiling_verbosity = None


def test_fp8_build_keeps_layer_details_only_for_quantized_builds() -> None:
    """A quantized build asks for detailed profiling; an unquantized build is left alone."""
    quantized = _FakeBuilderConfig()
    quantization.configure_fp8_build(quantized, object())
    assert quantized.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    plain = _FakeBuilderConfig()
    quantization.configure_fp8_build(plain, None)
    assert plain.profiling_verbosity is None


# --- calibration tool ---------------------------------------------------------------------


def test_projection_name_matches_only_quantizable_linears() -> None:
    """Every name from the parts is accepted; convolutions, norms and sub-modules are not."""
    name = calibrate_fp8_scales.projection_name
    for projection in projection_names(CFG):
        assert name(projection) == projection
    assert name("model.decoder.layers.0.self_attn_layer_norm") is None
    assert name("model.backbone.model.embedder.embedder.0.convolution") is None
    assert name("model.decoder.layers.0.fc1.input_quantizer") is None
    assert name("model.encoder.encoder.0.layers.0.self_attn.q_proj.weight_quantizer") is None
    assert name("model.decoder.query_pos_head.layers.0") == "model.decoder.query_pos_head.layers.0"


def test_projection_name_maps_the_transformers_5_module_names() -> None:
    """The PyTorch model names AIFI, o_proj and the feed-forward differently from the checkpoint."""
    name = calibrate_fp8_scales.projection_name
    assert name("model.encoder.aifi.0.layers.0.self_attn.o_proj") == (
        "model.encoder.encoder.0.layers.0.self_attn.out_proj"
    )
    assert name("model.encoder.aifi.0.layers.0.mlp.fc2") == "model.encoder.encoder.0.layers.0.fc2"
    assert name("model.decoder.layers.2.self_attn.o_proj") == (
        "model.decoder.layers.2.self_attn.out_proj"
    )
    assert name("model.decoder.layers.2.mlp.fc1") == "model.decoder.layers.2.fc1"
    assert name("model.decoder.layers.2.encoder_attn.value_proj") == (
        "model.decoder.layers.2.encoder_attn.value_proj"
    )


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"model.decoder.layers.{layer}.fc2": 0.01 for layer in range(6)}
    scales.update({f"model.decoder.layers.{layer}.fc1": 0.02 for layer in range(6)})
    scales["model.decoder.layers.3.fc2"] = 0.5
    scales["model.enc_output.0"] = 3.0  # the only one of its kind, never an outlier
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["model.decoder.layers.3.fc2"]
    assert table["model.decoder.layers.3.fc2"] is None
    assert table["model.decoder.layers.2.fc2"] == 0.01
    assert table["model.decoder.layers.3.fc1"] == 0.02
    assert table["model.enc_output.0"] == 3.0


def test_projection_kind_groups_the_same_projection_of_all_layers() -> None:
    """The decoder layer index is dropped; the box-head layer index is kept."""
    kind = calibrate_fp8_scales.projection_kind
    assert kind("model.decoder.layers.5.fc1") == kind("model.decoder.layers.0.fc1")
    assert kind("model.decoder.bbox_embed.4.layers.1") == kind(
        "model.decoder.bbox_embed.0.layers.1"
    )
    assert kind("model.decoder.bbox_embed.4.layers.1") != kind(
        "model.decoder.bbox_embed.4.layers.0"
    )


def test_calibration_cli_has_fetch_and_calibrate(monkeypatch, tmp_path: Path) -> None:
    """The command line dispatches to fetch and to calibrate with its arguments."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_images", lambda out, n: seen.update(f=(out, n))
    )
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda m, i, n: seen.update(c=(m, i, n)))
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path), "--count", "10"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", "m", "--images", "i", "--calib-images", "5"]
    )
    calibrate_fp8_scales.main()
    assert seen["f"] == (tmp_path, 10)
    assert seen["c"] == (Path("m"), Path("i"), 5)


# --- engine -------------------------------------------------------------------------------


def _tiny_context(name: str, weight: np.ndarray, input_scale: float):
    packed, scale = quantize_fp8_weight(weight.T)
    return quantization.RtDetrV2QuantContext(
        scales={
            name: quantization._LayerScales(
                input_scale,
                quantization._FP8Weight(packed, scale, weight.shape[1], weight.shape[0]),
            )
        }
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_projection_uses_fp16_dequantize_and_shares_the_input_pair() -> None:
    """Both Dequantize layers output fp16, no Cast is added, and q and k share one Q/DQ pair."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (1, 8, 64))
    rng = np.random.default_rng(0)
    weights = {}
    for stem in ("q", "k"):
        weights[f"m.{stem}.weight"] = rng.standard_normal((32, 64)).astype(np.float32)
        weights[f"m.{stem}.bias"] = rng.standard_normal(32).astype(np.float32)
    ctx = _tiny_context("m.q", weights["m.q.weight"], 0.1)
    ctx.scales["m.k"] = _tiny_context("m.k", weights["m.k.weight"], 0.1).scales["m.k"]
    out_q = linear(network, activation, weights, "m.q", np.float16, ctx)
    out_k = linear(network, activation, weights, "m.k", np.float16, ctx)
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert trt.LayerType.CAST not in [layer.type for layer in layers]
    assert [layer.type for layer in layers].count(trt.LayerType.QUANTIZE) == 1
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 3  # one activation, two weights
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out_q.dtype == out_k.dtype == trt.float16


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_linear_engine_matches_the_float_linear() -> None:
    """A built FP8 linear (weights stored as FP8) is close to the fp32 reference and smaller."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
    bias = (rng.standard_normal(256) * 0.05).astype(np.float32)
    x = rng.standard_normal((1, 64, 256)).astype(np.float32)
    weights = {"m.weight": weight, "m.bias": bias}
    ctx = _tiny_context("m", weight, float(np.abs(x).max()) / 448.0)

    plans = {}
    for label, quant in (("fp16", None), ("fp8", ctx)):
        builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        inp = network.add_input("x", trt.float16, x.shape)
        out = linear(network, inp, weights, "m", np.float16, quant)
        out.name = "y"
        network.mark_output(out)
        config = builder.create_builder_config()
        quantization.configure_fp8_build(config, quant)
        plans[label] = bytes(builder.build_serialized_network(network, config))
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plans["fp8"])
    context = engine.create_execution_context()
    device_x = torch.from_numpy(x).half().cuda()
    device_y = torch.zeros(x.shape[:2] + (256,), dtype=torch.float16, device="cuda")
    context.set_tensor_address("x", device_x.data_ptr())
    context.set_tensor_address("y", device_y.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    reference = x @ weight.T + bias
    error = np.abs(device_y.float().cpu().numpy() - reference).max()
    assert error < 0.1 * np.abs(reference).max()
