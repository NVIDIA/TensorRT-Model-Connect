# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_regnet FP8 self-quantization: weight quantizer, scale lookup, context, tool, engine."""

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

from families.timm_regnet import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from families.timm_regnet.checkpoint import Checkpoint  # noqa: E402
from families.timm_regnet.quantization import (  # noqa: E402
    FP16_MIN_NORMAL,
    create_quant_context,
    load_activation_scales,
    quantize_fp8_weight,
    quantized_convolutions,
    scale_key,
)


HAS_TRT = hasattr(trt, "Builder")
WIDTH = 16
GROUP_WIDTH = 8
STAGES = (2, 1)
QUANTIZED = [
    name
    for stage, count in enumerate(STAGES, start=1)
    for index in range(1, count + 1)
    for name in (
        [f"s{stage}.b{index}.conv1", f"s{stage}.b{index}.conv3"]
        + ([f"s{stage}.b{index}.downsample"] if index == 1 else [])
    )
]


def _conv_bn(tensors, prefix: str, out_ch: int, in_ch: int, kernel: int, rng) -> None:
    tensors[f"{prefix}.conv.weight"] = (
        rng.standard_normal((out_ch, in_ch, kernel, kernel)) * 0.3
    ).astype(np.float32)
    tensors[f"{prefix}.bn.weight"] = rng.uniform(0.5, 1.5, out_ch).astype(np.float32)
    tensors[f"{prefix}.bn.bias"] = rng.standard_normal(out_ch).astype(np.float32) * 0.1
    tensors[f"{prefix}.bn.running_mean"] = rng.standard_normal(out_ch).astype(np.float32) * 0.1
    tensors[f"{prefix}.bn.running_var"] = rng.uniform(0.5, 1.5, out_ch).astype(np.float32)


def _checkpoint(tmp_path: Path, *, image: int = 64) -> Path:
    rng = np.random.default_rng(3)
    tensors: dict[str, np.ndarray] = {}
    _conv_bn(tensors, "stem", WIDTH, 3, 3, rng)
    for stage, count in enumerate(STAGES, start=1):
        for index in range(1, count + 1):
            prefix = f"s{stage}.b{index}"
            _conv_bn(tensors, f"{prefix}.conv1", WIDTH, WIDTH, 1, rng)
            _conv_bn(tensors, f"{prefix}.conv2", WIDTH, GROUP_WIDTH, 3, rng)
            _conv_bn(tensors, f"{prefix}.conv3", WIDTH, WIDTH, 1, rng)
            if index == 1:
                _conv_bn(tensors, f"{prefix}.downsample", WIDTH, WIDTH, 1, rng)
            tensors[f"{prefix}.se.fc1.weight"] = rng.standard_normal((4, WIDTH, 1, 1)).astype(np.float32)
            tensors[f"{prefix}.se.fc1.bias"] = rng.standard_normal(4).astype(np.float32)
            tensors[f"{prefix}.se.fc2.weight"] = rng.standard_normal((WIDTH, 4, 1, 1)).astype(np.float32)
            tensors[f"{prefix}.se.fc2.bias"] = rng.standard_normal(WIDTH).astype(np.float32)
    tensors["head.fc.weight"] = rng.standard_normal((5, WIDTH)).astype(np.float32)
    tensors["head.fc.bias"] = rng.standard_normal(5).astype(np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    config = {
        "architecture": "regnety_040",
        "num_classes": 5,
        "pretrained_cfg": {
            "input_size": [3, image, image],
            "crop_pct": 0.95,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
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


def _context(config, blocks, checkpoint, precision="fp16", quantization_name="fp8"):
    return create_quant_context(
        config,
        blocks,
        checkpoint,
        lambda name: model_module._fold(checkpoint, name, np.float32),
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


def test_quantized_convolutions_are_the_dense_1x1_ones(tiny) -> None:
    """conv1, conv3 and the downsample are quantized; the grouped conv2 and the gates are not."""
    _, blocks, _, _ = tiny
    names = quantized_convolutions(blocks)
    assert names == QUANTIZED
    assert not any(name.endswith(".conv2") or ".se." in name for name in names)


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path: Path) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    config, blocks, checkpoint, _ = tiny
    key = scale_key(config, blocks, checkpoint)
    assert key.startswith(f"regnety-b2x1-n{len(QUANTIZED)}-s64x64-w")
    assert scale_key({**config, "image_height": 96}, blocks, checkpoint) != key
    other = tmp_path / "other"
    other.mkdir()
    _checkpoint(other)
    tensors = {name: Checkpoint.open(other).tensor(name) for name in Checkpoint.open(other).names}
    tensors["stem.conv.weight"] *= 2.0
    save_file(tensors, str(other / "model.safetensors"))
    assert scale_key(config, blocks, Checkpoint.open(other)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    config, blocks, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(scale_key(config, blocks, checkpoint))


def test_committed_scales_cover_the_quantized_convolutions() -> None:
    """Every committed entry has a usable scale for every dense 1x1 convolution."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("regnety-b2x6x12x2-n48-s"), key
        assert len(scales) == 48, key
        assert all(name.endswith((".conv1", ".conv3", ".downsample")) for name in scales), key
        assert all(value is None or value >= FP16_MIN_NORMAL for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_folded_weights(tiny, monkeypatch) -> None:
    """Each quantized convolution holds its folded weight in FP8 with per-channel scales."""
    config, blocks, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    ctx = _context(config, blocks, checkpoint)
    assert sorted(ctx.convolutions) == sorted(QUANTIZED)
    assert not ctx.should_quantize("s1.b1.conv2")
    for name in ("s1.b2.conv1", "s2.b1.conv3", "s1.b1.downsample"):
        weight, bias = model_module._fold(checkpoint, name, np.float32)
        packed, scales = quantize_fp8_weight(weight)
        conv = ctx.convolutions[name]
        assert np.array_equal(conv.packed, packed)
        assert np.array_equal(conv.weight_scales, scales)
        np.testing.assert_allclose(conv.bias, bias)
        assert conv.input_scale == pytest.approx(0.02, rel=1e-3)


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (outlier input) leaves that convolution in fp16 on purpose."""
    config, blocks, checkpoint, _ = tiny
    scales = _scales(null=("s1.b2.conv3",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = _context(config, blocks, checkpoint)
    assert not ctx.should_quantize("s1.b2.conv3")
    assert len(ctx.convolutions) == len(QUANTIZED) - 1


def test_convolution_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A convolution missing from the file fails the build and names the calibration tool."""
    config, blocks, checkpoint, _ = tiny
    scales = _scales()
    del scales["s2.b1.downsample"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"s2\.b1\.downsample.*calibrate_fp8_scales\.py"):
        _context(config, blocks, checkpoint)


def test_scale_for_an_unknown_convolution_is_refused(tiny, monkeypatch) -> None:
    """A grouped convolution in the table is a mismatch, not a partial build."""
    config, blocks, checkpoint, _ = tiny
    scales = {**_scales(), "s1.b1.conv2": 0.02}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"s1\.b1\.conv2"):
        _context(config, blocks, checkpoint)


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), 1e-6])
def test_unusable_scale_is_refused(tiny, monkeypatch, value) -> None:
    """A zero, negative, NaN or sub-fp16 scale is refused."""
    config, blocks, checkpoint, _ = tiny
    scales = {**_scales(), "s2.b1.conv1": value}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"s2\.b1\.conv1"):
        _context(config, blocks, checkpoint)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, precision) -> None:
    """FP8 is built on the fp16 engine only, checked before any weight is read."""
    config, blocks, checkpoint, _ = tiny
    with pytest.raises(ValueError, match="precision fp16"):
        _context(config, blocks, checkpoint, precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    config, blocks, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        _context(config, blocks, checkpoint, quantization_name="nvfp4")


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
        tensors["s1.b1.conv1.conv.input_scale"] = np.ones(1, dtype=np.float32)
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
    """timm's ``<prefix>.conv`` Conv2d becomes ``<prefix>``; other modules are skipped."""
    name = calibrate_fp8_scales.convolution_name
    assert name("s2.b1.conv1.conv") == "s2.b1.conv1"
    assert name("s2.b1.downsample.conv") == "s2.b1.downsample"
    assert name("s2.b1.conv1.bn") is None
    assert name("s2.b1.se.fc1") is None
    assert name("head.fc") is None


def test_outlier_inputs_become_null() -> None:
    """A scale above 20x the median is stored as null, the others are kept."""
    scales = {f"s3.b{index}.conv1": 0.05 for index in range(10)}
    scales["s3.b4.conv1"] = 2.0
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["s3.b4.conv1"]
    assert table["s3.b4.conv1"] is None
    assert table["s3.b5.conv1"] == 0.05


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
def test_block_input_gets_one_quantize_for_conv1_and_downsample(tiny, monkeypatch) -> None:
    """``conv1`` and the strided downsample read the block input through one Quantize."""
    config, blocks, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    ctx = _context(config, blocks, checkpoint)
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tensor = network.add_input("x", trt.float16, (1, WIDTH, 8, 8))
    first = ctx.convolution(network, tensor, "s1.b1.conv1")
    down = ctx.convolution(network, tensor, "s1.b1.downsample", stride=2)
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert [layer.type for layer in layers].count(trt.LayerType.QUANTIZE) == 1
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 3  # the shared input and the two weights
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert tuple(first.shape) == (1, WIDTH, 8, 8)
    assert tuple(down.shape) == (1, WIDTH, 4, 4)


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
