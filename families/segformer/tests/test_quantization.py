# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""segformer FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool, engine."""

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
    PROJECTIONS,
    calibrate_segformer,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

DEPTHS = [1, 2, 1, 1]
HIDDEN = [32, 64, 128, 256]
HEADS = [1, 2, 4, 8]
SR = [8, 4, 2, 1]
DECODER, CLASSES, IMAGE = 64, 5, 64
BLOCKS = sum(DEPTHS)


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _write_tiny_segformer(path: Path, seed: int = 0) -> None:
    """Write a small SegFormer checkpoint (64 px input) with its config files."""
    rng = np.random.default_rng(seed)
    config = {
        "model_type": "segformer",
        "depths": DEPTHS,
        "hidden_sizes": HIDDEN,
        "num_attention_heads": HEADS,
        "sr_ratios": SR,
        "mlp_ratios": [4, 4, 4, 4],
        "patch_sizes": [7, 3, 3, 3],
        "strides": [4, 2, 2, 2],
        "decoder_hidden_size": DECODER,
        "num_labels": CLASSES,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-6,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "preprocessor_config.json").write_text(
        json.dumps({"size": {"height": IMAGE, "width": IMAGE}}), encoding="utf-8"
    )
    t: dict[str, np.ndarray] = {}
    previous = 3
    for s in range(4):
        h, patch = HIDDEN[s], config["patch_sizes"][s]
        pe = f"segformer.encoder.patch_embeddings.{s}"
        t[f"{pe}.proj.weight"] = _rand(rng, h, previous, patch, patch)
        t[f"{pe}.proj.bias"] = _rand(rng, h)
        t[f"{pe}.layer_norm.weight"] = np.ones(h, np.float32)
        t[f"{pe}.layer_norm.bias"] = _rand(rng, h)
        for b in range(DEPTHS[s]):
            p = f"segformer.encoder.block.{s}.{b}"
            for norm in ("layer_norm_1", "layer_norm_2"):
                t[f"{p}.{norm}.weight"] = np.ones(h, np.float32)
                t[f"{p}.{norm}.bias"] = _rand(rng, h)
            for proj in ("query", "key", "value"):
                t[f"{p}.attention.self.{proj}.weight"] = _rand(rng, h, h)
                t[f"{p}.attention.self.{proj}.bias"] = _rand(rng, h)
            t[f"{p}.attention.output.dense.weight"] = _rand(rng, h, h)
            t[f"{p}.attention.output.dense.bias"] = _rand(rng, h)
            if SR[s] > 1:
                t[f"{p}.attention.self.sr.weight"] = _rand(rng, h, h, SR[s], SR[s])
                t[f"{p}.attention.self.sr.bias"] = _rand(rng, h)
                t[f"{p}.attention.self.layer_norm.weight"] = np.ones(h, np.float32)
                t[f"{p}.attention.self.layer_norm.bias"] = _rand(rng, h)
            t[f"{p}.mlp.dense1.weight"] = _rand(rng, 4 * h, h)
            t[f"{p}.mlp.dense1.bias"] = _rand(rng, 4 * h)
            t[f"{p}.mlp.dense2.weight"] = _rand(rng, h, 4 * h)
            t[f"{p}.mlp.dense2.bias"] = _rand(rng, h)
            t[f"{p}.mlp.dwconv.dwconv.weight"] = _rand(rng, 4 * h, 1, 3, 3)
            t[f"{p}.mlp.dwconv.dwconv.bias"] = _rand(rng, 4 * h)
        t[f"segformer.encoder.layer_norm.{s}.weight"] = np.ones(h, np.float32)
        t[f"segformer.encoder.layer_norm.{s}.bias"] = _rand(rng, h)
        t[f"decode_head.linear_c.{s}.proj.weight"] = _rand(rng, DECODER, h)
        t[f"decode_head.linear_c.{s}.proj.bias"] = _rand(rng, DECODER)
        previous = h
    t["decode_head.linear_fuse.weight"] = _rand(rng, DECODER, 4 * DECODER, 1, 1)
    t["decode_head.batch_norm.weight"] = np.ones(DECODER, np.float32)
    t["decode_head.batch_norm.bias"] = _rand(rng, DECODER)
    t["decode_head.batch_norm.running_mean"] = _rand(rng, DECODER)
    t["decode_head.batch_norm.running_var"] = np.ones(DECODER, np.float32)
    t["decode_head.classifier.weight"] = _rand(rng, CLASSES, DECODER, 1, 1)
    t["decode_head.classifier.bias"] = _rand(rng, CLASSES)
    save_file(t, str(path / "model.safetensors"))


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config, loaded weights and directory as the build loads them."""
    _write_tiny_segformer(tmp_path)
    config = ModelConfig.from_dir(tmp_path)
    weights = model_module._SegformerModel().load_weights(str(tmp_path), config)
    return config, config.raw, weights, tmp_path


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


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    """Values at the scale boundary clip to the largest finite fp8 value."""
    packed, _ = quantize_fp8_weight(np.full((4, 4), 3.0, dtype=np.float32))
    assert not np.isnan(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).any()


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    """An all-zero weight has no usable scale and is refused."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path_factory) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    _, raw, weights, _ = tiny
    key = scale_key(raw, weights)
    assert key.startswith("segformer-d1-2-1-1-h32-64-128-256-n1-2-4-8-r8-4-2-1-s64-w")
    other = tmp_path_factory.mktemp("other")
    _write_tiny_segformer(other, seed=1)
    other_config = ModelConfig.from_dir(other)
    other_weights = model_module._SegformerModel().load_weights(str(other), other_config)
    assert scale_key(other_config.raw, other_weights) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    _, raw, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(raw, weights)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its blocks."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        depths = [int(d) for d in key.split("-d")[1].split("-h")[0].split("-")]
        assert set(scales) == set(projection_names({"depths": depths})), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_every_encoder_linear_is_a_quantized_module() -> None:
    """q, k and v (kv) and both Mix-FFN linears are quantized; the output projection is not."""
    assert PROJECTIONS == ("attn.q", "attn.kv", "mlp.fc1", "mlp.fc2")


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each module gets an FP8 weight of the loaded shape; kv gives two, one per k and v."""
    _, raw, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    ctx = calibrate_segformer(raw, weights, "fp8", precision="fp16")

    assert len(ctx.scales) == BLOCKS * len(PROJECTIONS)
    kv = ctx.scales["stage1.block1.attn.kv"]
    assert kv.input_scale == pytest.approx(0.02)
    assert len(kv.weights) == 2
    assert all((w.in_features, w.out_features) == (HIDDEN[1], HIDDEN[1]) for w in kv.weights)
    fc2 = ctx.scales["stage2.block0.mlp.fc2"].weights[0]
    assert (fc2.in_features, fc2.out_features) == (4 * HIDDEN[2], HIDDEN[2])

    packed, scale = quantize_fp8_weight(
        np.asarray(weights["stage1.block1.attn.v.weight"], dtype=np.float32)
    )
    assert np.array_equal(kv.weights[1].packed, packed)
    assert kv.weights[1].weight_scale == pytest.approx(scale)
    assert not ctx.should_quantize("stage0.block0.attn.o")


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    _, raw, weights, _ = tiny
    scales = _all_scales(raw, null=("stage1.block1.mlp.fc2",))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = calibrate_segformer(raw, weights, "fp8", precision="fp16")
    assert not ctx.should_quantize("stage1.block1.mlp.fc2")
    assert ctx.should_quantize("stage1.block0.mlp.fc2")
    assert len(ctx.scales) == BLOCKS * len(PROJECTIONS) - 1


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    _, raw, weights, _ = tiny
    scales = _all_scales(raw)
    del scales["stage0.block0.mlp.fc2"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"stage0\.block0\.mlp\.fc2.*calibrate_fp8_scales\.py"):
        calibrate_segformer(raw, weights, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more blocks than the model is a mismatch, not a silent partial build."""
    _, raw, weights, _ = tiny
    scales = _all_scales(raw)
    scales["stage3.block9.mlp.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"stage3\.block9\.mlp\.fc1"):
        calibrate_segformer(raw, weights, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    _, raw, weights, _ = tiny
    weights["stage0.block0.mlp.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_segformer(raw, weights, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    _, raw, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_segformer(raw, weights, "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    _, raw, weights, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_segformer(raw, weights, "nvfp4", precision="fp16")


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
        task="segmentation",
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


def test_build_refuses_fp8_with_tensor_parallelism(tiny) -> None:
    """Tensor-parallel FP8 is not implemented."""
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
    """Only the block linears are calibrated; the decode head, convolutions and norms are not."""
    name = calibrate_fp8_scales.projection_name
    prefix = "segformer.stages.2.blocks.17"
    assert name(f"{prefix}.attention.q_proj") == "stage2.block17.attn.q"
    assert name(f"{prefix}.attention.k_proj") == "stage2.block17.attn.kv"
    assert name(f"{prefix}.attention.o_proj") is None  # stays fp16 on TensorRT 11.4
    assert name(f"{prefix}.mlp.fc1") == "stage2.block17.mlp.fc1"
    assert name(f"{prefix}.mlp.fc2") == "stage2.block17.mlp.fc2"
    assert name(f"{prefix}.attention.v_proj") is None  # shares the key entry
    assert name(f"{prefix}.attention.sequence_reduction.sequence_reduction") is None
    assert name(f"{prefix}.mlp.dwconv.dwconv") is None
    assert name("decode_head.linear_c.0.proj") is None
    assert name(f"{prefix}.mlp.fc1.input_quantizer") is None
    # older transformers releases
    assert name("segformer.encoder.block.2.17.attention.self.query") == "stage2.block17.attn.q"
    assert name("segformer.encoder.block.1.3.mlp.dense2") == "stage1.block3.mlp.fc2"


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"stage1.block{block}.mlp.fc2": 0.01 for block in range(6)}
    scales.update({f"stage1.block{block}.attn.q": 0.02 for block in range(6)})
    scales["stage1.block3.mlp.fc2"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["stage1.block3.mlp.fc2"]
    assert table["stage1.block3.mlp.fc2"] is None
    assert table["stage1.block2.mlp.fc2"] == 0.01
    assert table["stage1.block3.attn.q"] == 0.02


def test_split_indices_spread_calibration_and_hold_out_the_rest() -> None:
    """Calibration and evaluation images are disjoint and both span the whole set."""
    calibration, held_out = calibrate_fp8_scales.split_indices(2000, 200)
    assert len(calibration) == 200 and calibration[-1] > 1900
    assert not set(calibration) & set(held_out)
    assert len(calibration) + len(held_out) == 2000


def test_preprocess_resizes_and_normalizes() -> None:
    """The calibration input is a normalized float32 CHW array at the model input size."""
    from PIL import Image

    picture = Image.new("RGB", (30, 20), (255, 255, 255))
    array = calibrate_fp8_scales.preprocess(picture, 16, [0.5] * 3, [0.5] * 3)
    assert array.shape == (3, 16, 16) and array.dtype == np.float32
    assert np.allclose(array, 1.0)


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
    activation = network.add_input("x", trt.float16, (8, 64))
    packed, scale = quantize_fp8_weight(
        np.random.default_rng(0).standard_normal((64, 32)).astype("f")
    )
    ctx = quantization.SegformerQuantContext(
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
    """The quantized engine builds from the real build path, stores FP8 weights and is smaller."""
    _, raw, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(raw))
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
