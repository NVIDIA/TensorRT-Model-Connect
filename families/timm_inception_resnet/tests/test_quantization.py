# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_inception_resnet FP8 self-quantization: weight quantizer, scale lookup, context, tool, engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file


try:
    import tensorrt as trt
except ModuleNotFoundError:
    trt = sys.modules.setdefault("tensorrt", SimpleNamespace())

from families.timm_inception_resnet import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from families.timm_inception_resnet.checkpoint import Checkpoint  # noqa: E402
from families.timm_inception_resnet.quantization import (  # noqa: E402
    FP16_MIN_NORMAL,
    STEM_CONVOLUTIONS,
    create_quant_context,
    load_activation_scales,
    quantize_fp8_weight,
    quantized_convolutions,
    scale_key,
)


HAS_TRT = hasattr(trt, "Builder")
WIDTH = 8
# The tiny model at 75x75: (batch-normed convolution, input channels, kernel). Every
# convolution writes WIDTH channels; the residual projections are listed separately.
_CONVS = (
    ("conv2d_1a", 3, (3, 3)),
    ("conv2d_2a", WIDTH, (3, 3)),
    ("conv2d_2b", WIDTH, (3, 3)),
    ("conv2d_3b", WIDTH, (1, 1)),
    ("conv2d_4a", WIDTH, (3, 3)),
    ("mixed_5b.branch0", WIDTH, (1, 1)),
    ("mixed_5b.branch1.0", WIDTH, (1, 1)),
    ("mixed_5b.branch1.1", WIDTH, (5, 5)),
    ("mixed_5b.branch2.0", WIDTH, (1, 1)),
    ("mixed_5b.branch2.1", WIDTH, (3, 3)),
    ("mixed_5b.branch2.2", WIDTH, (3, 3)),
    ("mixed_5b.branch3.1", WIDTH, (1, 1)),
    # Block35 on the 4 * WIDTH channels of mixed_5b.
    ("repeat.0.branch0", 4 * WIDTH, (1, 1)),
    ("repeat.0.branch1.0", 4 * WIDTH, (1, 1)),
    ("repeat.0.branch1.1", WIDTH, (3, 3)),
    ("repeat.0.branch2.0", 4 * WIDTH, (1, 1)),
    ("repeat.0.branch2.1", WIDTH, (3, 3)),
    ("repeat.0.branch2.2", WIDTH, (3, 3)),
    ("mixed_6a.branch0", 4 * WIDTH, (3, 3)),
    ("mixed_6a.branch1.0", 4 * WIDTH, (1, 1)),
    ("mixed_6a.branch1.1", WIDTH, (3, 3)),
    ("mixed_6a.branch1.2", WIDTH, (3, 3)),
    # Block17 on 6 * WIDTH channels (two branches and the 4 * WIDTH pooled input).
    ("repeat_1.0.branch0", 6 * WIDTH, (1, 1)),
    ("repeat_1.0.branch1.0", 6 * WIDTH, (1, 1)),
    ("repeat_1.0.branch1.1", WIDTH, (1, 7)),
    ("repeat_1.0.branch1.2", WIDTH, (7, 1)),
    ("mixed_7a.branch0.0", 6 * WIDTH, (1, 1)),
    ("mixed_7a.branch0.1", WIDTH, (3, 3)),
    ("mixed_7a.branch1.0", 6 * WIDTH, (1, 1)),
    ("mixed_7a.branch1.1", WIDTH, (3, 3)),
    ("mixed_7a.branch2.0", 6 * WIDTH, (1, 1)),
    ("mixed_7a.branch2.1", WIDTH, (3, 3)),
    ("mixed_7a.branch2.2", WIDTH, (3, 3)),
    # Block8 on 9 * WIDTH channels.
    ("repeat_2.0.branch0", 9 * WIDTH, (1, 1)),
    ("repeat_2.0.branch1.0", 9 * WIDTH, (1, 1)),
    ("repeat_2.0.branch1.1", WIDTH, (1, 3)),
    ("repeat_2.0.branch1.2", WIDTH, (3, 1)),
    ("block8.branch0", 9 * WIDTH, (1, 1)),
    ("block8.branch1.0", 9 * WIDTH, (1, 1)),
    ("block8.branch1.1", WIDTH, (1, 3)),
    ("block8.branch1.2", WIDTH, (3, 1)),
    ("conv2d_7b", 9 * WIDTH, (1, 1)),
)
# (residual projection, input channels, output channels)
_PROJECTIONS = (
    ("repeat.0.conv2d", 3 * WIDTH, 4 * WIDTH),
    ("repeat_1.0.conv2d", 2 * WIDTH, 6 * WIDTH),
    ("repeat_2.0.conv2d", 2 * WIDTH, 9 * WIDTH),
    ("block8.conv2d", 2 * WIDTH, 9 * WIDTH),
)
QUANTIZED = sorted(
    [prefix for prefix, *_ in _CONVS if prefix not in STEM_CONVOLUTIONS]
    + [prefix for prefix, *_ in _PROJECTIONS]
)


def _checkpoint(tmp_path: Path, *, image: int = 75) -> Path:
    rng = np.random.default_rng(3)
    tensors: dict[str, np.ndarray] = {}
    for prefix, inputs, (height, width) in _CONVS:
        tensors[f"{prefix}.conv.weight"] = (
            rng.standard_normal((WIDTH, inputs, height, width)) * 0.3
        ).astype(np.float32)
        tensors[f"{prefix}.bn.weight"] = rng.uniform(0.5, 1.5, WIDTH).astype(np.float32)
        tensors[f"{prefix}.bn.bias"] = rng.standard_normal(WIDTH).astype(np.float32) * 0.1
        tensors[f"{prefix}.bn.running_mean"] = rng.standard_normal(WIDTH).astype(np.float32) * 0.1
        tensors[f"{prefix}.bn.running_var"] = rng.uniform(0.5, 1.5, WIDTH).astype(np.float32)
    for prefix, inputs, outputs in _PROJECTIONS:
        tensors[f"{prefix}.weight"] = (
            rng.standard_normal((outputs, inputs, 1, 1)) * 0.1
        ).astype(np.float32)
        tensors[f"{prefix}.bias"] = rng.standard_normal(outputs).astype(np.float32) * 0.1
    tensors["classif.weight"] = rng.standard_normal((5, WIDTH)).astype(np.float32)
    tensors["classif.bias"] = rng.standard_normal(5).astype(np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    config = {
        "architecture": "inception_resnet_v2",
        "num_classes": 5,
        "pretrained_cfg": {
            "input_size": [3, image, image],
            "crop_pct": 0.8975,
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
            "interpolation": "bicubic",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config, layout and checkpoint as the build reads them."""
    model_dir = _checkpoint(tmp_path)
    raw = model_module._read_config(model_dir)
    checkpoint = Checkpoint.open(model_dir)
    return (
        model_module._preprocess_config(raw),
        model_module._layout(checkpoint),
        checkpoint,
        model_dir,
    )


def _scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in QUANTIZED}


def _context(config, groups, checkpoint, precision="fp16", quantization_name="fp8"):
    return create_quant_context(
        config,
        groups,
        checkpoint,
        lambda prefix: model_module._projection_fold(checkpoint, prefix),
        quantization_name,
        precision=precision,
    )


def test_quantize_fp8_weight_scales_each_output_channel() -> None:
    """Each output channel gets amax / 448 and its bytes decode back to the weight."""
    weight = np.random.default_rng(0).standard_normal((8, 4, 3, 3)).astype(np.float32)
    weight[3] *= 1e-4
    packed, scales = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scales.dtype == np.float32 and scales.shape == (8,)
    amax = np.abs(weight.reshape(8, -1)).max(axis=1)
    np.testing.assert_allclose(scales, amax / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scales.reshape(-1, 1, 1, 1)
    error = np.abs(restored - weight).reshape(8, -1).max(axis=1)
    assert np.all(error <= amax * 0.07)  # e4m3 half-step, per channel


def test_quantize_fp8_weight_gives_a_zero_channel_scale_one() -> None:
    """An all-zero output channel gets scale 1 and decodes to zero."""
    weight = np.random.default_rng(1).standard_normal((3, 2, 1, 1)).astype(np.float32)
    weight[0] = 0.0
    packed, scales = quantize_fp8_weight(weight)
    assert float(scales[0]) == 1.0
    assert np.all(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)[0] == 0.0)


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    """Values at the scale boundary clip to the largest finite fp8 value."""
    packed, _ = quantize_fp8_weight(np.full((4, 4, 1, 1), 3.0, dtype=np.float32))
    assert not np.isnan(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).any()


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_quantize_fp8_weight_rejects_unusable_tensors(value) -> None:
    """An all-zero or non-finite weight is refused."""
    with pytest.raises(ValueError):
        quantize_fp8_weight(np.full((2, 2, 1, 1), value, dtype=np.float32))


def test_quantized_convolutions_skip_the_stem(tiny) -> None:
    """Every convolution after the stem, including the residual projections, is quantized."""
    *_, checkpoint, _ = tiny
    names = quantized_convolutions(checkpoint)
    assert names == QUANTIZED
    assert not set(names) & set(STEM_CONVOLUTIONS)
    assert "repeat_1.0.conv2d" in names and "conv2d_7b" in names


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path: Path) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    config, groups, checkpoint, _ = tiny
    key = scale_key(config, groups, checkpoint)
    assert key.startswith(f"inception_resnet_v2-b1x1x1-n{len(QUANTIZED)}-s75x75-w")
    assert scale_key({**config, "image_height": 99}, groups, checkpoint) != key
    assert scale_key(config, {**groups, "repeat_1": 2}, checkpoint) != key
    other = tmp_path / "other"
    other.mkdir()
    _checkpoint(other)
    tensors = {name: Checkpoint.open(other).tensor(name) for name in Checkpoint.open(other).names}
    tensors["conv2d_1a.conv.weight"] *= 2.0
    save_file(tensors, str(other / "model.safetensors"))
    assert scale_key(config, groups, Checkpoint.open(other)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    config, groups, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(scale_key(config, groups, checkpoint))


def test_committed_scales_cover_the_quantized_convolutions() -> None:
    """Every committed entry has a usable scale for every convolution after the stem."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("inception_resnet_v2-b10x20x9-n239-s299x299-"), key
        assert len(scales) == 239, key
        assert not set(scales) & set(STEM_CONVOLUTIONS), key
        assert sum(name.endswith(".conv2d") for name in scales) == 40, key
        assert all(value is None or value >= FP16_MIN_NORMAL for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_folded_weights(tiny, monkeypatch) -> None:
    """Each quantized convolution holds its folded weight in FP8 with per-channel scales."""
    config, groups, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    ctx = _context(config, groups, checkpoint)
    assert sorted(ctx.convolutions) == QUANTIZED
    assert not ctx.should_quantize("conv2d_4a")
    weight, bias = model_module._fold(checkpoint, "repeat_1.0.branch1.1", np.float32)
    packed, scales = quantize_fp8_weight(weight)
    conv = ctx.convolutions["repeat_1.0.branch1.1"]
    assert np.array_equal(conv.packed, packed)
    assert np.array_equal(conv.weight_scales, scales)
    np.testing.assert_allclose(conv.bias, bias)
    assert conv.packed.shape == (WIDTH, WIDTH, 1, 7)
    assert conv.input_scale == pytest.approx(0.02, rel=1e-3)


def test_projection_keeps_its_own_bias(tiny, monkeypatch) -> None:
    """A residual projection has no batch norm: its weight and bias are the checkpoint's."""
    config, groups, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    conv = _context(config, groups, checkpoint).convolutions["block8.conv2d"]
    packed, scales = quantize_fp8_weight(checkpoint.tensor("block8.conv2d.weight"))
    assert np.array_equal(conv.packed, packed) and np.array_equal(conv.weight_scales, scales)
    np.testing.assert_array_equal(conv.bias, checkpoint.tensor("block8.conv2d.bias"))


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (outlier input) leaves that convolution in fp16 on purpose."""
    config, groups, checkpoint, _ = tiny
    scales = _scales(null=("mixed_7a.branch2.2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = _context(config, groups, checkpoint)
    assert not ctx.should_quantize("mixed_7a.branch2.2")
    assert len(ctx.convolutions) == len(QUANTIZED) - 1


def test_convolution_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A convolution missing from the file fails the build and names the calibration tool."""
    config, groups, checkpoint, _ = tiny
    scales = _scales()
    del scales["repeat.0.conv2d"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"repeat\.0\.conv2d.*calibrate_fp8_scales\.py"):
        _context(config, groups, checkpoint)


def test_scale_for_an_unknown_convolution_is_refused(tiny, monkeypatch) -> None:
    """A stem convolution in the table is a mismatch, not a partial build."""
    config, groups, checkpoint, _ = tiny
    scales = {**_scales(), "conv2d_4a": 0.02}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"conv2d_4a"):
        _context(config, groups, checkpoint)


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), 1e-6])
def test_unusable_scale_is_refused(tiny, monkeypatch, value) -> None:
    """A zero, negative, NaN or sub-fp16 scale is refused."""
    config, groups, checkpoint, _ = tiny
    scales = {**_scales(), "mixed_6a.branch0": value}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"mixed_6a\.branch0"):
        _context(config, groups, checkpoint)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, precision) -> None:
    """FP8 is built on the fp16 engine only, checked before any weight is read."""
    config, groups, checkpoint, _ = tiny
    with pytest.raises(ValueError, match="precision fp16"):
        _context(config, groups, checkpoint, precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    config, groups, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        _context(config, groups, checkpoint, quantization_name="nvfp4")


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


def test_build_refuses_other_quantization(tiny) -> None:
    """A quantization other than fp8 or none is rejected before anything is read."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(model_dir, quantization="nvfp4"), _Writer())


@pytest.mark.parametrize("marker", ["tensor", "config", "file"])
def test_build_refuses_an_already_quantized_checkpoint(tiny, marker) -> None:
    """Scale tensors, ``quantization_config`` or ``hf_quant_config.json`` mean already quantized."""
    *_, model_dir = tiny
    if marker == "tensor":
        checkpoint = Checkpoint.open(model_dir)
        tensors = {name: checkpoint.tensor(name) for name in checkpoint.names}
        tensors["mixed_5b.branch0.conv.input_scale"] = np.ones(1, dtype=np.float32)
        save_file(tensors, str(model_dir / "model.safetensors"))
    elif marker == "config":
        path = model_dir / "config.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["quantization_config"] = {"quant_method": "modelopt"}
        path.write_text(json.dumps(raw), encoding="utf-8")
    else:
        (model_dir / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        model_module.build(_request(model_dir), _Writer())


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


@pytest.mark.skipif(not HAS_TRT, reason="needs TensorRT")
def test_build_refuses_an_unknown_model_config(tiny) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(model_dir), _Writer())


# --- calibration tool ---------------------------------------------------------------------


def test_convolution_name_maps_timm_modules_to_checkpoint_prefixes() -> None:
    """timm's ``<prefix>.conv`` Conv2d becomes ``<prefix>``; projections keep their name."""
    name = calibrate_fp8_scales.convolution_name
    assert name("mixed_5b.branch0.conv") == "mixed_5b.branch0"
    assert name("repeat.3.branch2.1.conv") == "repeat.3.branch2.1"
    assert name("repeat_1.4.conv2d") == "repeat_1.4.conv2d"
    assert name("mixed_5b.branch0.bn") is None
    assert name("classif") is None
    assert name("mixed_5b.branch0.conv.input_quantizer") is None


def test_outlier_inputs_become_null() -> None:
    """A scale above 20x the median is stored as null, the others are kept."""
    scales = {f"repeat.{index}.branch0": 0.05 for index in range(10)}
    scales["repeat.4.branch0"] = 2.0
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["repeat.4.branch0"]
    assert table["repeat.4.branch0"] is None
    assert table["repeat.5.branch0"] == 0.05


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
def test_shared_input_gets_one_quantize_and_fp16_dequantize(tiny, monkeypatch) -> None:
    """Two convolutions and the pooling branch reading one tensor share one Quantize."""
    config, groups, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    ctx = _context(config, groups, checkpoint)
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tensor = network.add_input("x", trt.float16, (1, 4 * WIDTH, 7, 7))
    pooled = model_module._pool_source(network, tensor, "repeat.0.branch0", ctx)
    first = ctx.convolution(network, tensor, "repeat.0.branch0", stride=(1, 1), padding=(0, 0))
    second = ctx.convolution(network, tensor, "repeat.0.branch1.0", stride=(1, 1), padding=(0, 0))
    assert pooled is ctx.dequantized_input(network, tensor, "repeat.0.branch2.0")
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert [layer.type for layer in layers].count(trt.LayerType.QUANTIZE) == 1
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 3  # the shared input and the two weights
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert first.get_output(0).dtype == second.get_output(0).dtype == trt.float16


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_convolutions(tiny, monkeypatch) -> None:
    """The quantized engine builds from the real build path and keeps the same I/O tensors."""
    *_, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    plain, quantized = _Writer(), _Writer()
    model_module.build(_request(model_dir, quantization=None), plain)
    model_module.build(_request(model_dir), quantized)
    assert plain.files["runtime.json"] == quantized.files["runtime.json"]

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        quantized.files["engine.plan"]
    )
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "pixel_values",
        "logits",
    }
    information = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "e4m3" in information.lower() or "fp8" in information.lower()
