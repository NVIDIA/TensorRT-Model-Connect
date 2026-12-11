# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_mobilevit FP8 self-quantization: weight quantizer, scale lookup, context, tool, engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest


try:
    import tensorrt as trt
except ModuleNotFoundError:
    trt = sys.modules.setdefault("tensorrt", SimpleNamespace())

from families.timm_mobilevit import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from families.timm_mobilevit.checkpoint import Checkpoint  # noqa: E402
from families.timm_mobilevit.quantization import (  # noqa: E402
    PROJECTIONS,
    calibrate_timm_mobilevit,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

from .test_model import _checkpoint  # noqa: E402


LAYERS, WIDTH, MLP = 2, 16, 32
HAS_TRT = hasattr(trt, "Builder")


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config, layout and checkpoint as the build reads them."""
    model_dir = _checkpoint(tmp_path)
    raw = model_module._read_config(model_dir)
    config = model_module._preprocess_config(raw)
    checkpoint = Checkpoint.open(model_dir)
    return config, model_module._layout(checkpoint), checkpoint, model_dir


def _all_scales(blocks, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(blocks)}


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


def test_scale_key_names_the_model_config_and_weights(tiny) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    config, blocks, checkpoint, _ = tiny
    key = scale_key(config, blocks, checkpoint)
    assert key.startswith(f"mobilevit-t{WIDTH}x{LAYERS}-s256x256-w")
    assert scale_key({**config, "image_height": 128}, blocks, checkpoint) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    config, blocks, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(scale_key(config, blocks, checkpoint))


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its layers."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("mobilevit-t"), key
        names = {name.rsplit(".transformer.", 1)[0] for name in scales}
        assert len(names) == 3, key  # three MobileViT blocks in every published width
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key
        for name in names:
            layers = {
                int(n.split(".transformer.")[1].split(".")[0]) for n in scales if n.startswith(name)
            }
            assert layers == set(range(len(layers))), key
            assert {
                n.split(".transformer.")[1].split(".", 1)[1] for n in scales if n.startswith(name)
            } == set(PROJECTIONS), key


def test_attention_output_projection_is_not_quantized() -> None:
    """qkv and both MLP projections are quantized; attn.proj breaks the TensorRT 11.4 build."""
    assert PROJECTIONS == ("attn.qkv", "mlp.fc1", "mlp.fc2")


def test_projection_names_cover_only_the_transformer_layers(tiny) -> None:
    """Convolutions and the head are not quantized modules."""
    _, blocks, _, _ = tiny
    names = projection_names(blocks)
    assert len(names) == LAYERS * len(PROJECTIONS)
    assert all(name.startswith("stages.1.1.transformer.") for name in names)


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each module gets an FP8 weight in [in, out] layout; qkv gives three, one per q, k, v."""
    config, blocks, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(blocks))
    ctx = calibrate_timm_mobilevit(config, blocks, checkpoint, "fp8", precision="fp16")

    assert len(ctx.scales) == LAYERS * len(PROJECTIONS)
    qkv = ctx.scales["stages.1.1.transformer.1.attn.qkv"]
    assert qkv.input_scale == pytest.approx(0.02)
    assert len(qkv.weights) == 3
    assert all((w.in_features, w.out_features) == (WIDTH, WIDTH) for w in qkv.weights)
    fc2 = ctx.scales["stages.1.1.transformer.0.mlp.fc2"].weights[0]
    assert (fc2.in_features, fc2.out_features) == (MLP, WIDTH)

    source = checkpoint.tensor("stages.1.1.transformer.1.attn.qkv.weight")
    k_part = source[WIDTH : 2 * WIDTH].T
    packed, scale = quantize_fp8_weight(k_part)
    assert np.array_equal(qkv.weights[1].packed, packed)
    assert qkv.weights[1].weight_scale == pytest.approx(scale)
    assert ctx.should_quantize("stages.1.1.transformer.0.attn.qkv")


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    config, blocks, checkpoint, _ = tiny
    scales = _all_scales(blocks, null=("stages.1.1.transformer.1.mlp.fc2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = calibrate_timm_mobilevit(config, blocks, checkpoint, "fp8", precision="fp16")
    assert not ctx.should_quantize("stages.1.1.transformer.1.mlp.fc2")
    assert ctx.should_quantize("stages.1.1.transformer.0.mlp.fc2")
    assert len(ctx.scales) == LAYERS * len(PROJECTIONS) - 1


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    config, blocks, checkpoint, _ = tiny
    scales = _all_scales(blocks)
    del scales["stages.1.1.transformer.0.mlp.fc2"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"transformer\.0\.mlp\.fc2.*calibrate_fp8_scales\.py"):
        calibrate_timm_mobilevit(config, blocks, checkpoint, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    config, blocks, checkpoint, _ = tiny
    scales = _all_scales(blocks)
    scales["stages.1.1.transformer.9.mlp.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"transformer\.9\.mlp\.fc1"):
        calibrate_timm_mobilevit(config, blocks, checkpoint, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    config, blocks, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(blocks))
    fake = Checkpoint(checkpoint.readers, {**checkpoint.tensor_map, "x.input_scale": None})
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_timm_mobilevit(config, blocks, fake, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    config, blocks, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(blocks))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_timm_mobilevit(config, blocks, checkpoint, "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    config, blocks, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_timm_mobilevit(config, blocks, checkpoint, "nvfp4", precision="fp16")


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
        task="image_to_class_scores",
        model_dir=str(model_dir),
        precision="fp16",
        max_sequence_length=1,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        tensor_parallel_size=1,
        verbose=False,
        backend="tensorrt",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.skipif(not HAS_TRT, reason="needs TensorRT")
def test_build_refuses_an_unknown_model_config(tiny) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(model_dir), _Writer())


def test_build_refuses_fp8_with_tensor_parallelism(tiny) -> None:
    """Tensor parallelism is not implemented."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="tensor parallelism"):
        model_module.build(_request(model_dir, tensor_parallel_size=2), _Writer())


def test_build_refuses_other_quantization(tiny) -> None:
    """A quantization other than fp8 or none is rejected."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(model_dir, quantization="nvfp4"), _Writer())


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attribute the build option touches."""

    profiling_verbosity = None


@pytest.mark.skipif(not HAS_TRT, reason="needs TensorRT")
def test_fp8_build_keeps_layer_details_only_for_quantized_builds() -> None:
    """A quantized build asks for detailed profiling; an unquantized build is left alone."""
    quantized = _FakeBuilderConfig()
    quantization.configure_fp8_build(quantized, object())
    assert quantized.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    plain = _FakeBuilderConfig()
    quantization.configure_fp8_build(plain, None)
    assert plain.profiling_verbosity is None


# --- calibration tool ---------------------------------------------------------------------


def test_projection_name_matches_only_quantized_modules() -> None:
    """Only qkv and the two MLP linears of each transformer layer are calibrated."""
    name = calibrate_fp8_scales.projection_name
    for stem in PROJECTIONS:
        assert name(f"stages.3.1.transformer.2.{stem}") == f"stages.3.1.transformer.2.{stem}"
    assert name("stages.3.1.transformer.2.attn.proj") is None
    assert name("head.fc") is None
    assert name("stages.3.1.transformer.0.norm1") is None
    assert name("stages.3.1.conv_1x1") is None
    assert name("stages.3.1.transformer.0.attn.qkv.input_quantizer") is None


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"stages.3.1.transformer.{layer}.mlp.fc2": 0.01 for layer in range(6)}
    scales.update({f"stages.3.1.transformer.{layer}.mlp.fc1": 0.02 for layer in range(6)})
    scales["stages.3.1.transformer.3.mlp.fc2"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["stages.3.1.transformer.3.mlp.fc2"]
    assert table["stages.3.1.transformer.3.mlp.fc2"] is None
    assert table["stages.3.1.transformer.2.mlp.fc2"] == 0.01
    assert table["stages.3.1.transformer.3.mlp.fc1"] == 0.02


def test_split_indices_spread_calibration_and_hold_out_the_rest() -> None:
    """Calibration and evaluation images are disjoint and both span the whole set."""
    calibration, held_out = calibrate_fp8_scales.split_indices(2000, 500)
    assert len(calibration) == 500 and calibration[-1] > 1900
    assert not set(calibration) & set(held_out)
    assert len(calibration) + len(held_out) == 2000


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


@pytest.mark.gpu
@pytest.mark.trt
def test_dequantize_layers_output_fp16() -> None:
    """Both Dequantize layers of a projection output fp16, and no Cast is added."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (1, 8, 64))
    packed, scale = quantize_fp8_weight(
        np.random.default_rng(0).standard_normal((64, 32)).astype("f")
    )
    ctx = quantization.MobileVitQuantContext(
        scales={
            "m": quantization._LayerScales(0.1, (quantization._FP8Weight(packed, scale, 64, 32),))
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
    """The quantized engine builds from the real build path and keeps the same I/O tensors."""
    _, blocks, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(blocks))
    plain, quantized = _Writer(), _Writer()
    model_module.build(_request(model_dir, quantization=None), plain)
    model_module.build(_request(model_dir), quantized)

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        quantized.files["engine.plan"]
    )
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "pixel_values",
        "logits",
    }
    information = (
        engine.create_engine_inspector()
        .get_engine_information(trt.LayerInformationFormat.JSON)
        .lower()
    )
    assert "e4m3" in information or "fp8" in information
