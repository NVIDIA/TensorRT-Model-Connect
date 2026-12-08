# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_hrnet FP8 self-quantization: weight quantizer, scale lookup, context, tool, engine."""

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

from families.timm_hrnet import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from families.timm_hrnet.checkpoint import Checkpoint  # noqa: E402
from families.timm_hrnet.quantization import (  # noqa: E402
    FP16_MIN_NORMAL,
    create_quant_context,
    load_activation_scales,
    quantize_fp8_weight,
    quantized_convolutions,
    scale_key,
)


HAS_TRT = hasattr(trt, "Builder")
STEM = 16
WIDTH = 8  # channels of branch 0; branch b has WIDTH * 2**b
HEAD_WIDTH = 4  # bottleneck width of head branch 0; the head output is 4x that


def _conv(tensors, name: str, shape, rng, *, bias: bool = False) -> None:
    tensors[f"{name}.weight"] = (rng.standard_normal(shape) * 0.2).astype(np.float32)
    if bias:
        tensors[f"{name}.bias"] = rng.standard_normal(shape[0]).astype(np.float32) * 0.1


def _norm(tensors, prefix: str, channels: int, rng) -> None:
    tensors[f"{prefix}.weight"] = rng.uniform(0.5, 1.5, channels).astype(np.float32)
    tensors[f"{prefix}.bias"] = rng.standard_normal(channels).astype(np.float32) * 0.1
    tensors[f"{prefix}.running_mean"] = rng.standard_normal(channels).astype(np.float32) * 0.1
    tensors[f"{prefix}.running_var"] = rng.uniform(0.5, 1.5, channels).astype(np.float32)


def _bottleneck(tensors, prefix: str, inputs: int, width: int, rng) -> None:
    _conv(tensors, f"{prefix}.conv1", (width, inputs, 1, 1), rng)
    _norm(tensors, f"{prefix}.bn1", width, rng)
    _conv(tensors, f"{prefix}.conv2", (width, width, 3, 3), rng)
    _norm(tensors, f"{prefix}.bn2", width, rng)
    _conv(tensors, f"{prefix}.conv3", (4 * width, width, 1, 1), rng)
    _norm(tensors, f"{prefix}.bn3", 4 * width, rng)
    _conv(tensors, f"{prefix}.downsample.0", (4 * width, inputs, 1, 1), rng)
    _norm(tensors, f"{prefix}.downsample.1", 4 * width, rng)


def _checkpoint(tmp_path: Path, *, image: int = 64) -> Path:
    """A complete HRNet: one module per stage with 2, 3 and 4 branches of one basic block."""
    rng = np.random.default_rng(3)
    tensors: dict[str, np.ndarray] = {}
    _conv(tensors, "conv1", (STEM, 3, 3, 3), rng)
    _norm(tensors, "bn1", STEM, rng)
    _conv(tensors, "conv2", (STEM, STEM, 3, 3), rng)
    _norm(tensors, "bn2", STEM, rng)
    _bottleneck(tensors, "layer1.0", STEM, WIDTH, rng)
    width = [WIDTH * 2**branch for branch in range(4)]
    previous = [4 * WIDTH]
    for stage, branches in ((2, 2), (3, 3), (4, 4)):
        transition = f"transition{stage - 1}"
        for index in range(branches):
            if index < len(previous):
                if previous[index] != width[index]:
                    _conv(tensors, f"{transition}.{index}.0", (width[index], previous[index], 3, 3), rng)
                    _norm(tensors, f"{transition}.{index}.1", width[index], rng)
            else:
                _conv(tensors, f"{transition}.{index}.0.0", (width[index], previous[-1], 3, 3), rng)
                _norm(tensors, f"{transition}.{index}.0.1", width[index], rng)
        module = f"stage{stage}.0"
        for branch in range(branches):
            prefix = f"{module}.branches.{branch}.0"
            for leaf in (1, 2):
                _conv(tensors, f"{prefix}.conv{leaf}", (width[branch], width[branch], 3, 3), rng)
                _norm(tensors, f"{prefix}.bn{leaf}", width[branch], rng)
        for row in range(branches):
            for column in range(branches):
                fuse = f"{module}.fuse_layers.{row}.{column}"
                if column > row:
                    _conv(tensors, f"{fuse}.0", (width[row], width[column], 1, 1), rng)
                    _norm(tensors, f"{fuse}.1", width[row], rng)
                elif column < row:
                    for step in range(row - column):
                        out = width[row] if step == row - column - 1 else width[column]
                        _conv(tensors, f"{fuse}.{step}.0", (out, width[column], 3, 3), rng)
                        _norm(tensors, f"{fuse}.{step}.1", out, rng)
        previous = width[:branches]
    head = [HEAD_WIDTH * 2**branch for branch in range(4)]
    for index in range(4):
        _bottleneck(tensors, f"incre_modules.{index}.0", width[index], head[index], rng)
    for index in range(3):
        _conv(tensors, f"downsamp_modules.{index}.0", (4 * head[index + 1], 4 * head[index], 3, 3), rng, bias=True)
        _norm(tensors, f"downsamp_modules.{index}.1", 4 * head[index + 1], rng)
    _conv(tensors, "final_layer.0", (64, 4 * head[3], 1, 1), rng, bias=True)
    _norm(tensors, "final_layer.1", 64, rng)
    tensors["classifier.weight"] = rng.standard_normal((5, 64)).astype(np.float32)
    tensors["classifier.bias"] = rng.standard_normal(5).astype(np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    config = {
        "architecture": "hrnet_w18",
        "num_classes": 5,
        "pretrained_cfg": {
            "input_size": [3, image, image],
            "crop_pct": 0.95,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "interpolation": "bilinear",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config, layout, convolution sources and checkpoint as the build reads them."""
    model_dir = _checkpoint(tmp_path)
    raw = model_module._read_config(model_dir)
    checkpoint = Checkpoint.open(model_dir)
    layout = model_module._layout(checkpoint)
    return (
        model_module._preprocess_config(raw),
        layout,
        model_module._conv_sources(checkpoint, layout),
        checkpoint,
        model_dir,
    )


def _quantized(sources):
    return [key for key in sources if key != "stem.0"]


def _scales(sources, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in _quantized(sources)}


def _context(config, layout, sources, checkpoint, precision="fp16", quantization_name="fp8"):
    return create_quant_context(
        config,
        layout,
        sources,
        checkpoint,
        lambda key: model_module._fold(checkpoint, *sources[key], np.float32),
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


def test_quantize_fp8_weight_keeps_a_tiny_channel_finite() -> None:
    """A channel whose amax / 448 underflows float32 gets the floor scale, not NaN weights."""
    weight = np.random.default_rng(2).standard_normal((3, 4, 1, 1)).astype(np.float32)
    weight[1] = 1e-42
    weight[2, 0] = 1e-30
    packed, scales = quantize_fp8_weight(weight)
    assert np.all(scales >= quantization.WEIGHT_SCALE_MIN)
    assert scales[1] == pytest.approx(quantization.WEIGHT_SCALE_MIN)
    assert np.all(np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)))


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    """Values at the scale boundary clip to the largest finite fp8 value."""
    packed, _ = quantize_fp8_weight(np.full((4, 4, 1, 1), 3.0, dtype=np.float32))
    assert not np.isnan(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).any()


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_quantize_fp8_weight_rejects_unusable_tensors(value) -> None:
    """An all-zero or non-finite weight is refused."""
    with pytest.raises(ValueError):
        quantize_fp8_weight(np.full((2, 2, 1, 1), value, dtype=np.float32))


def test_every_convolution_but_the_first_stem_one_is_quantized(tiny) -> None:
    """All graph convolutions are listed in build order; only ``stem.0`` stays fp16."""
    _, _, sources, checkpoint, _ = tiny
    names = quantized_convolutions(sources)
    assert names == _quantized(sources)
    assert names[0] == "stem.1" and names[-1] == "final"
    assert "stage4.0.fuse_layers.3.0.2" in names and "incre.3.downsample" in names
    convolutions = {name for name in checkpoint.names if name.endswith(".weight")}
    convolutions = {name for name in convolutions if checkpoint.tensor(name).ndim == 4}
    assert {conv for conv, _ in sources.values()} == convolutions


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path: Path) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    config, layout, sources, checkpoint, _ = tiny
    key = scale_key(config, layout, sources, checkpoint)
    assert key.startswith(f"hrnet-l1-1m1x1-1m1x1x1-1m1x1x1x1-n{len(sources) - 1}-s64x64-w")
    assert scale_key({**config, "image_height": 96}, layout, sources, checkpoint) != key
    other = tmp_path / "other"
    other.mkdir()
    _checkpoint(other)
    tensors = {name: Checkpoint.open(other).tensor(name) for name in Checkpoint.open(other).names}
    tensors["conv1.weight"] *= 2.0
    save_file(tensors, str(other / "model.safetensors"))
    assert scale_key(config, layout, sources, Checkpoint.open(other)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    config, layout, sources, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(scale_key(config, layout, sources, checkpoint))


def test_committed_scales_cover_the_quantized_convolutions() -> None:
    """Every committed entry has a usable scale for every convolution but the first."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("hrnet-l4-1m4x4-4m4x4x4-3m4x4x4x4-n324-s224x224-"), key
        assert len(scales) == 324, key
        assert "stem.0" not in scales and "stem.1" in scales, key
        assert all(value is None or value >= FP16_MIN_NORMAL for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_folded_weights(tiny, monkeypatch) -> None:
    """Each quantized convolution holds its folded weight in FP8 with per-channel scales."""
    config, layout, sources, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales(sources))
    ctx = _context(config, layout, sources, checkpoint)
    assert sorted(ctx.convolutions) == sorted(_quantized(sources))
    assert not ctx.should_quantize("stem.0")
    for name in ("stage3.0.fuse_layers.2.0.1", "incre.2.conv2", "final"):
        weight, bias = model_module._fold(checkpoint, *sources[name], np.float32)
        packed, scales = quantize_fp8_weight(weight)
        conv = ctx.convolutions[name]
        assert np.array_equal(conv.packed, packed)
        assert np.array_equal(conv.weight_scales, scales)
        np.testing.assert_allclose(conv.bias, bias)
        assert conv.input_scale == pytest.approx(0.02, rel=1e-3)


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (outlier input) leaves that convolution in fp16 on purpose."""
    config, layout, sources, checkpoint, _ = tiny
    scales = _scales(sources, null=("stage2.0.branches.1.0.conv2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = _context(config, layout, sources, checkpoint)
    assert not ctx.should_quantize("stage2.0.branches.1.0.conv2")
    assert len(ctx.convolutions) == len(sources) - 2


def test_convolution_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A convolution missing from the file fails the build and names the calibration tool."""
    config, layout, sources, checkpoint, _ = tiny
    scales = _scales(sources)
    del scales["incre.0.downsample"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"incre\.0\.downsample.*calibrate_fp8_scales\.py"):
        _context(config, layout, sources, checkpoint)


def test_scale_for_an_unknown_convolution_is_refused(tiny, monkeypatch) -> None:
    """The first stem convolution in the table is a mismatch, not a partial build."""
    config, layout, sources, checkpoint, _ = tiny
    scales = {**_scales(sources), "stem.0": 0.02}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"stem\.0"):
        _context(config, layout, sources, checkpoint)


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), 1e-6])
def test_unusable_scale_is_refused(tiny, monkeypatch, value) -> None:
    """A zero, negative, NaN or sub-fp16 scale is refused."""
    config, layout, sources, checkpoint, _ = tiny
    scales = {**_scales(sources), "final": value}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"final"):
        _context(config, layout, sources, checkpoint)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, precision) -> None:
    """FP8 is built on the fp16 engine only, checked before any weight is read."""
    config, layout, sources, checkpoint, _ = tiny
    with pytest.raises(ValueError, match="precision fp16"):
        _context(config, layout, sources, checkpoint, precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    config, layout, sources, checkpoint, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        _context(config, layout, sources, checkpoint, quantization_name="nvfp4")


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
        task="classification",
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
        tensors["layer1.0.conv1.input_scale"] = np.ones(1, dtype=np.float32)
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


def test_graph_keys_map_timm_modules_to_build_names(tiny) -> None:
    """A timm Conv2d module path maps to the graph key of the same convolution."""
    _, _, sources, _, _ = tiny
    keys = calibrate_fp8_scales.graph_keys(sources)
    assert keys["conv2"] == "stem.1"
    assert keys["incre_modules.1.0.conv2"] == "incre.1.conv2"
    assert keys["incre_modules.1.0.downsample.0"] == "incre.1.downsample"
    assert keys["downsamp_modules.0.0"] == "downsamp.0"
    assert keys["final_layer.0"] == "final"
    assert keys["transition1.1.0.0"] == "transition1.1.0"
    assert keys["stage4.0.fuse_layers.3.0.2.0"] == "stage4.0.fuse_layers.3.0.2"
    assert "classifier" not in keys


def test_outlier_inputs_become_null() -> None:
    """A scale above 20x the median is stored as null, the others are kept."""
    scales = {f"layer1.{index}.conv1": 0.05 for index in range(10)}
    scales["layer1.4.conv1"] = 2.0
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["layer1.4.conv1"]
    assert table["layer1.4.conv1"] is None
    assert table["layer1.5.conv1"] == 0.05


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
def test_branch_feeding_two_fuse_convolutions_gets_one_quantize(tiny, monkeypatch) -> None:
    """Two fuse convolutions reading one branch output share one Quantize."""
    config, layout, sources, checkpoint, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales(sources))
    ctx = _context(config, layout, sources, checkpoint)
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tensor = network.add_input("x", trt.float16, (1, WIDTH, 16, 16))
    down = ctx.convolution(network, tensor, "stage3.0.fuse_layers.1.0.0", stride=2, padding=1)
    first = ctx.convolution(network, tensor, "stage3.0.fuse_layers.2.0.0", stride=2, padding=1)
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert [layer.type for layer in layers].count(trt.LayerType.QUANTIZE) == 1
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 3  # the shared input and the two weights
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert tuple(down.shape) == (1, 2 * WIDTH, 8, 8)
    assert tuple(first.shape) == (1, WIDTH, 8, 8)


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_convolutions(tiny, monkeypatch) -> None:
    """The quantized engine builds from the real build path and keeps the same I/O tensors."""
    *_, model_dir = tiny
    sources = model_module._conv_sources(Checkpoint.open(model_dir), model_module._layout(Checkpoint.open(model_dir)))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales(sources))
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
