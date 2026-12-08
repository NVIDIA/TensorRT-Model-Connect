# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_crossvit FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool, engine."""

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
from ..checkpoint import Checkpoint  # noqa: E402
from ..quantization import (  # noqa: E402
    BLOCK_PROJECTIONS,
    FUSION_PROJECTIONS,
    calibrate_crossvit,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
)

# Wide enough that FP8 weight savings dominate the per-layer Q/DQ plan overhead.
WIDTHS, DEPTHS, CLASSES, IMAGE = (64, 128), (1, 2), 16, 64
PATCHES = (16, 8)


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _linear(tensors, rng, name, out_features, in_features):
    tensors[f"{name}.weight"] = _rand(rng, out_features, in_features)
    tensors[f"{name}.bias"] = _rand(rng, out_features)


def _norm(tensors, rng, name, width):
    tensors[f"{name}.weight"] = np.ones(width, np.float32)
    tensors[f"{name}.bias"] = _rand(rng, width)


def _write_tiny_crossvit(path: Path, seed: int = 0) -> None:
    """Write a small two-branch CrossViT checkpoint (one stage) and its config."""
    rng = np.random.default_rng(seed)
    config = {
        "architecture": "crossvit_9_240",
        "num_classes": CLASSES,
        "pretrained_cfg": {"input_size": [3, IMAGE, IMAGE]},
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors: dict[str, np.ndarray] = {}
    for branch, (width, patch) in enumerate(zip(WIDTHS, PATCHES)):
        grid = IMAGE // patch if branch == 0 else 7
        tensors[f"patch_embed.{branch}.proj.weight"] = _rand(rng, width, 3, patch, patch)
        tensors[f"patch_embed.{branch}.proj.bias"] = _rand(rng, width)
        tensors[f"cls_token_{branch}"] = _rand(rng, 1, 1, width)
        tensors[f"pos_embed_{branch}"] = _rand(rng, 1, grid * grid + 1, width)
        _norm(tensors, rng, f"norm.{branch}", width)
        _linear(tensors, rng, f"head.{branch}", CLASSES, width)
        for index in range(DEPTHS[branch]):
            prefix = f"blocks.0.blocks.{branch}.{index}"
            _norm(tensors, rng, f"{prefix}.norm1", width)
            _norm(tensors, rng, f"{prefix}.norm2", width)
            _linear(tensors, rng, f"{prefix}.attn.qkv", 3 * width, width)
            _linear(tensors, rng, f"{prefix}.attn.proj", width, width)
            _linear(tensors, rng, f"{prefix}.mlp.fc1", 4 * width, width)
            _linear(tensors, rng, f"{prefix}.mlp.fc2", width, 4 * width)
        other = WIDTHS[(branch + 1) % 2]
        _norm(tensors, rng, f"blocks.0.projs.{branch}.0", width)
        _linear(tensors, rng, f"blocks.0.projs.{branch}.2", other, width)
        _norm(tensors, rng, f"blocks.0.revert_projs.{branch}.0", other)
        _linear(tensors, rng, f"blocks.0.revert_projs.{branch}.2", width, other)
        fusion = f"blocks.0.fusion.{branch}"
        _norm(tensors, rng, f"{fusion}.norm1", other)
        for leaf in ("wq", "wk", "wv", "proj"):
            _linear(tensors, rng, f"{fusion}.attn.{leaf}", other, other)
    save_file(tensors, str(path / "model.safetensors"))


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny checkpoint, its layout and the scale-file key the build derives for it."""
    _write_tiny_crossvit(tmp_path)
    raw = model_module._read_config(tmp_path)
    config = model_module._preprocess_config(raw)
    checkpoint = Checkpoint.open(tmp_path)
    layout = model_module._layout(checkpoint)
    weights = model_module._weights(checkpoint, layout, np.float16)
    key = model_module.fp8_scale_key(config, checkpoint, layout, weights)
    return checkpoint, layout, key, tmp_path


def _reader(checkpoint):
    """The fp32 ``[out, in]`` weight of a module, as the build reads it."""
    return lambda name: checkpoint.tensor(f"{name}.weight")


def _all_scales(layout: dict, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(layout)}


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


def test_projection_names_cover_blocks_and_cross_attention(tiny) -> None:
    """Four linears per encoder block and the key and value projections per fusion block."""
    _, layout, _, _ = tiny
    names = projection_names(layout)
    assert len(names) == sum(layout["depths"][0]) * len(BLOCK_PROJECTIONS) + 2 * len(
        FUSION_PROJECTIONS
    )
    assert "blocks.0.blocks.1.1.attn.qkv" in names
    assert "blocks.0.fusion.1.attn.wk" in names and "blocks.0.fusion.0.attn.wv" in names
    # One-token linears and the heads are not quantized.
    assert not any(".wq" in name or "projs" in name or name.startswith("head") for name in names)
    # The attention output projection follows the fused attention layer: TensorRT 11.4 cannot
    # compile an FP8 Quantize there.
    assert not any(name.endswith("attn.proj") for name in names)


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path_factory) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    _, _, key, _ = tiny
    assert key.startswith("crossvit-w64x128-p16x8-t17x50-d1x2-i256x512-n4-s64x64-w")
    other = tmp_path_factory.mktemp("other")
    _write_tiny_crossvit(other, seed=1)
    raw = model_module._read_config(other)
    checkpoint = Checkpoint.open(other)
    layout = model_module._layout(checkpoint)
    weights = model_module._weights(checkpoint, layout, np.float16)
    other_key = model_module.fp8_scale_key(
        model_module._preprocess_config(raw), checkpoint, layout, weights
    )
    assert other_key != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    _, _, key, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(key)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its blocks."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        depths = [
            [int(depth) for depth in stage.split("x")]
            for stage in key.split("-d")[1].split("-")[0].split(".")
        ]
        layout = {"branches": len(depths[0]), "depths": depths}
        assert set(scales) == set(projection_names(layout)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key
        for name, value in scales.items():
            if name.endswith("attn.wv"):  # one shared Quantize/Dequantize for key and value
                assert value == scales[name[:-1] + "k"], name


def test_context_quantizes_the_checkpoint_weights(tiny, monkeypatch) -> None:
    """Each module gets an FP8 weight of the checkpoint shape, quantized from the fp32 tensor."""
    checkpoint, layout, key, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(layout))
    ctx = calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision="fp16")

    assert len(ctx.scales) == len(projection_names(layout))
    qkv = ctx.scales["blocks.0.blocks.1.1.attn.qkv"]
    assert qkv.input_scale == pytest.approx(0.02)
    assert (qkv.weight.in_features, qkv.weight.out_features) == (WIDTHS[1], 3 * WIDTHS[1])
    fc2 = ctx.scales["blocks.0.blocks.0.0.mlp.fc2"].weight
    assert (fc2.in_features, fc2.out_features) == (4 * WIDTHS[0], WIDTHS[0])
    wk = ctx.scales["blocks.0.fusion.0.attn.wk"].weight
    assert (wk.in_features, wk.out_features) == (WIDTHS[1], WIDTHS[1])

    source = _reader(checkpoint)("blocks.0.fusion.0.attn.wv")
    packed, scale = quantize_fp8_weight(np.ascontiguousarray(source.T))
    assert np.array_equal(ctx.scales["blocks.0.fusion.0.attn.wv"].weight.packed, packed)
    assert ctx.scales["blocks.0.fusion.0.attn.wv"].weight.weight_scale == pytest.approx(scale)
    assert ctx.should_quantize("blocks.0.blocks.0.0.attn.qkv")
    assert not ctx.should_quantize("blocks.0.fusion.0.attn.wq")


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    checkpoint, layout, key, _ = tiny
    scales = _all_scales(layout, null=("blocks.0.blocks.1.0.mlp.fc2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision="fp16")
    assert not ctx.should_quantize("blocks.0.blocks.1.0.mlp.fc2")
    assert ctx.should_quantize("blocks.0.blocks.1.1.mlp.fc2")
    assert len(ctx.scales) == len(projection_names(layout)) - 1


def test_tiny_weight_scale_keeps_the_projection_in_fp16(tiny, monkeypatch, capsys) -> None:
    """A weight scale below the smallest normal fp16 value is not quantized, and the build says so."""
    checkpoint, layout, key, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(layout))
    reader = _reader(checkpoint)
    small = "blocks.0.blocks.0.0.mlp.fc1"
    ctx = calibrate_crossvit(
        layout,
        key,
        lambda name: reader(name) * (1e-4 if name == small else 1.0),
        "fp8",
        precision="fp16",
    )
    assert not ctx.should_quantize(small)
    assert ctx.should_quantize("blocks.0.blocks.0.0.mlp.fc2")
    assert small in capsys.readouterr().err


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    checkpoint, layout, key, _ = tiny
    scales = _all_scales(layout)
    del scales["blocks.0.fusion.1.attn.wk"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"fusion\.1\.attn\.wk.*calibrate_fp8_scales\.py"):
        calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more blocks than the model is a mismatch, not a silent partial build."""
    checkpoint, layout, key, _ = tiny
    scales = _all_scales(layout)
    scales["blocks.9.blocks.0.0.mlp.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"blocks\.9\.blocks\.0\.0\.mlp\.fc1"):
        calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision="fp16")


def test_key_and_value_must_share_one_input_scale(tiny, monkeypatch) -> None:
    """The two projections read one tensor; different stored scales would be a stale file."""
    checkpoint, layout, key, _ = tiny
    scales = _all_scales(layout)
    scales["blocks.0.fusion.0.attn.wv"] = 0.03
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match="share one input scale"):
        calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    checkpoint, layout, key, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(layout))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_crossvit(layout, key, _reader(checkpoint), "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    checkpoint, layout, key, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_crossvit(layout, key, _reader(checkpoint), "nvfp4", precision="fp16")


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


def test_build_refuses_an_unknown_model_config(tiny) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(model_dir), _Writer())


def test_build_refuses_fp8_with_fp32_precision(tiny, monkeypatch) -> None:
    """FP8 needs the fp16 graph."""
    checkpoint, layout, key, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(layout))
    with pytest.raises(ValueError, match="precision fp16"):
        model_module.build(_request(model_dir, precision="fp32"), _Writer())


def test_build_refuses_other_quantization(tiny) -> None:
    """A quantization other than fp8 or none is rejected."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(model_dir, quantization="nvfp4"), _Writer())


def test_build_refuses_an_already_quantized_checkpoint(tiny) -> None:
    """A checkpoint that says it is quantized is refused instead of quantized twice."""
    *_, model_dir = tiny
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "modelopt"}
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="already|original"):
        model_module.build(_request(model_dir), _Writer())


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


def test_projection_name_matches_only_quantized_modules() -> None:
    """Only the block linears and the cross-attention key and value are calibrated."""
    name = calibrate_fp8_scales.projection_name
    for stem in BLOCK_PROJECTIONS:
        assert name(f"blocks.2.blocks.1.0.{stem}") == f"blocks.2.blocks.1.0.{stem}"
    assert name("blocks.2.blocks.1.0.attn.proj") is None
    for stem in FUSION_PROJECTIONS:
        assert name(f"blocks.2.fusion.1.{stem}") == f"blocks.2.fusion.1.{stem}"
    assert name("head.0") is None
    assert name("blocks.0.blocks.0.0.norm1") is None
    assert name("blocks.0.fusion.0.attn.wq") is None
    assert name("blocks.0.fusion.0.attn.proj") is None
    assert name("blocks.0.projs.0.2") is None
    assert name("blocks.0.blocks.0.0.attn.qkv.input_quantizer") is None
    assert name("patch_embed.0.proj") is None


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"blocks.0.blocks.1.{index}.mlp.fc2": 0.01 for index in range(6)}
    scales.update({f"blocks.0.blocks.1.{index}.attn.qkv": 0.02 for index in range(6)})
    scales["blocks.0.blocks.1.3.mlp.fc2"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["blocks.0.blocks.1.3.mlp.fc2"]
    assert table["blocks.0.blocks.1.3.mlp.fc2"] is None
    assert table["blocks.0.blocks.1.2.mlp.fc2"] == 0.01
    assert table["blocks.0.blocks.1.3.attn.qkv"] == 0.02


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
    ctx = quantization.CrossVitQuantContext(
        scales={"m": quantization._LayerScales(0.1, quantization._FP8Weight(packed, scale, 64, 32))}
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
    """The quantized engine builds from the real build path, stores FP8 weights and is smaller."""
    _, layout, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(layout))
    plain, quantized = _Writer(), _Writer()
    model_module.build(_request(model_dir, quantization=None), plain)
    model_module.build(_request(model_dir), quantized)

    plain_plan, fp8_plan = plain.files["engine.plan"], quantized.files["engine.plan"]
    assert len(fp8_plan) < 0.9 * len(plain_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(fp8_plan)
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "pixel_values",
        "logits",
    }
