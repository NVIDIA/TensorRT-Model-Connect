# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PixArt FP8 self-quantization of the T5 encoder: scales, the scale table, the tool, the build."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt

from .. import calibrate_fp8_scales, model
from .. import quantization as quantization_module
from .. import t5_encoder_builder as t5
from ..checkpoint_mapper import WeightDict
from ..quantization import (
    ACTIVATION_SCALES_FILENAME,
    T5_PROJECTIONS,
    PixArtQuantContext,
    calibrate_t5,
    configure_build,
    is_quantized_checkpoint,
    quantize_fp8_weight,
    t5_projection_names,
    t5_scale_key,
)

D_MODEL, HEADS, D_KV, D_FF, LAYERS, VOCAB, SEQ = 64, 4, 16, 128, 2, 40, 8
SHAPE = {"d_model": D_MODEL, "num_layers": LAYERS, "d_ff": D_FF}


def _weights(seed: int = 0) -> WeightDict:
    """Random T5 encoder weights (``[in, out]`` projections) with every key the engine reads."""
    rng = np.random.default_rng(seed)

    def mat(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    inner = HEADS * D_KV
    weights = WeightDict()
    weights["shared.weight"] = mat(VOCAB, D_MODEL)
    weights["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = mat(32, HEADS)
    for layer in range(LAYERS):
        p = f"encoder.block.{layer}"
        for proj in ("q", "k", "v"):
            weights[f"{p}.layer.0.SelfAttention.{proj}.weight"] = mat(D_MODEL, inner)
        weights[f"{p}.layer.0.SelfAttention.o.weight"] = mat(inner, D_MODEL)
        weights[f"{p}.layer.1.DenseReluDense.wi_0.weight"] = mat(D_MODEL, D_FF)
        weights[f"{p}.layer.1.DenseReluDense.wi_1.weight"] = mat(D_MODEL, D_FF)
        weights[f"{p}.layer.1.DenseReluDense.wo.weight"] = mat(D_FF, D_MODEL)
        weights[f"{p}.layer.0.layer_norm.weight"] = np.ones(D_MODEL, np.float32)
        weights[f"{p}.layer.1.layer_norm.weight"] = np.ones(D_MODEL, np.float32)
    weights["encoder.final_layer_norm.weight"] = np.ones(D_MODEL, np.float32)
    return weights


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()) -> dict[str, float | None]:
    return {name: (None if name in null else value) for name in t5_projection_names(LAYERS)}


@pytest.fixture
def fake_scales(monkeypatch):
    """Use scales for the tiny config instead of the committed table."""
    scales = _all_scales()
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda *args: scales)
    return scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is amax / 448 and the bytes decode to the weight within e4m3 precision."""
    weight = np.random.default_rng(1).normal(0.0, 0.3, (32, 16)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    decoded = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(decoded - weight).max() <= float(np.abs(weight).max()) / 8


def test_all_zero_weight_is_rejected() -> None:
    """A weight with no positive amax has no scale to derive."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_six_t5_linears_get_a_scale(fake_scales) -> None:
    """q, k, v, wi_0, wi_1 and wo of every block are quantized; nothing else is."""
    assert T5_PROJECTIONS == (
        "layer.0.SelfAttention.q",
        "layer.0.SelfAttention.k",
        "layer.0.SelfAttention.v",
        "layer.1.DenseReluDense.wi_0",
        "layer.1.DenseReluDense.wi_1",
        "layer.1.DenseReluDense.wo",
    )
    ctx = calibrate_t5(_weights(), quantization="fp8", **SHAPE)
    assert len(ctx.scales) == LAYERS * 6
    for layer in range(LAYERS):
        for stem in T5_PROJECTIONS:
            assert ctx.should_quantize(f"encoder.block.{layer}.{stem}")
    for other in (
        "shared",
        "encoder.block.0.layer.0.SelfAttention.o",
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias",
        "encoder.block.0.layer.0.layer_norm",
        "encoder.final_layer_norm",
    ):
        assert not ctx.should_quantize(other)


def test_null_scale_stays_unquantized(monkeypatch) -> None:
    """A null entry (massive activation) leaves that projection unquantized on purpose."""
    scales = _all_scales(null=("encoder.block.1.layer.1.DenseReluDense.wo",))
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda *args: scales)
    ctx = calibrate_t5(_weights(), quantization="fp8", **SHAPE)
    assert not ctx.should_quantize("encoder.block.1.layer.1.DenseReluDense.wo")
    assert ctx.should_quantize("encoder.block.0.layer.1.DenseReluDense.wo")


def test_missing_or_extra_scale_is_rejected(monkeypatch) -> None:
    """A projection missing from the file, or a scale for another projection, is an error."""
    scales = _all_scales()
    del scales["encoder.block.0.layer.0.SelfAttention.k"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda *args: scales)
    with pytest.raises(ValueError, match=r"SelfAttention\.k.*calibrate_fp8_scales"):
        calibrate_t5(_weights(), quantization="fp8", **SHAPE)
    scales = dict(_all_scales(), **{"encoder.block.0.layer.0.SelfAttention.o": 0.02})
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda *args: scales)
    with pytest.raises(ValueError, match=r"SelfAttention\.o"):
        calibrate_t5(_weights(), quantization="fp8", **SHAPE)


def test_tiny_scale_is_rejected(monkeypatch) -> None:
    """A scale below the smallest normal fp16 value is a broken calibration."""
    scales = _all_scales(value=1e-9)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda *args: scales)
    with pytest.raises(ValueError, match="2\\*\\*-14"):
        calibrate_t5(_weights(), quantization="fp8", **SHAPE)


def test_already_quantized_checkpoint_is_rejected(fake_scales) -> None:
    """A text encoder that declares a quantization config is not quantized a second time."""
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_t5(_weights(), quantization="fp8", quantized_checkpoint=True, **SHAPE)
    assert is_quantized_checkpoint({"quantization_config": {"quant_method": "fp8"}})
    assert not is_quantized_checkpoint({"num_layers": 24})


def test_missing_weight_is_rejected(fake_scales) -> None:
    """A scale for a projection the checkpoint lacks fails loudly."""
    weights = _weights()
    del weights["encoder.block.1.layer.1.DenseReluDense.wi_1.weight"]
    with pytest.raises(ValueError, match="encoder.block.1.layer.1.DenseReluDense.wi_1"):
        calibrate_t5(weights, quantization="fp8", **SHAPE)


def test_unsupported_format_is_rejected() -> None:
    """Only fp8 is implemented."""
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_t5(_weights(), quantization="nvfp4", **SHAPE)


def test_unknown_checkpoint_has_a_clear_error() -> None:
    """A checkpoint with no committed scales names its key and the calibration tool."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_t5(_weights(), quantization="fp8", **SHAPE)


def test_scale_key_names_the_config_and_weights() -> None:
    """Encoders of the same config with other weights get another key."""
    key = t5_scale_key(D_MODEL, LAYERS, D_FF, _weights())
    assert key.startswith(f"t5-d{D_MODEL}-l{LAYERS}-f{D_FF}-w")
    assert t5_scale_key(D_MODEL, LAYERS, D_FF, _weights(seed=1)) != key


def test_committed_scales_cover_every_quantized_projection() -> None:
    """Every committed checkpoint has a scale (or null) for each quantized projection."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        assert key.startswith("t5-"), key
        layers = int(key.split("-l")[1].split("-")[0])
        assert set(scales) == set(t5_projection_names(layers)), key
        values = [v for v in scales.values() if v is not None]
        assert values and all(np.isfinite(v) and v >= 2.0**-14 for v in values), key


def test_quantized_plan_keeps_layer_details() -> None:
    """A quantized build asks for detailed profiling so the FP8 kernels can be inspected."""
    config = SimpleNamespace(profiling_verbosity=None)
    configure_build(config)
    assert config.profiling_verbosity is not None


def test_calibration_tool_maps_module_names_to_engine_names() -> None:
    """T5 module paths keep their names; embeddings, norms, ``o`` and the rest are skipped."""
    weight_name = calibrate_fp8_scales.weight_name
    for stem in T5_PROJECTIONS:
        assert weight_name(f"encoder.block.23.{stem}") == f"encoder.block.23.{stem}"
    for other in (
        "shared",
        "encoder.embed_tokens",
        "encoder.block.0.layer.0.SelfAttention.o",
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias",
        "encoder.block.0.layer.0.layer_norm",
        "encoder.final_layer_norm",
        "encoder.block.0.layer.1.DenseReluDense.wo.input_quantizer",
    ):
        assert weight_name(other) is None


def test_calibration_tool_outlier_rule() -> None:
    """A scale above 20x the median of the same projection becomes null."""
    wo, q = "layer.1.DenseReluDense.wo", "layer.0.SelfAttention.q"
    scales = {f"encoder.block.{i}.{wo}": 0.2 for i in range(5)}
    scales.update({f"encoder.block.{i}.{q}": 0.01 for i in range(5)})
    scales[f"encoder.block.4.{wo}"] = 9.0
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [f"encoder.block.4.{wo}"] and table[f"encoder.block.4.{wo}"] is None
    assert table[f"encoder.block.0.{wo}"] == 0.2 and table[f"encoder.block.4.{q}"] == 0.01
    with pytest.raises(ValueError, match="not a T5 block projection"):
        calibrate_fp8_scales.split_outlier_scales({"shared": 0.1})


def test_calibration_tool_cli_parses_its_options(monkeypatch, tmp_path: Path) -> None:
    """The command line reaches ``calibrate`` with the parsed values."""
    seen = {}
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: seen.update(args=args))
    monkeypatch.setattr("sys.argv", ["tool", "--model-dir", str(tmp_path), "--prompts", "3"])
    calibrate_fp8_scales.main()
    assert seen["args"] == (tmp_path, 3)
    monkeypatch.setattr("sys.argv", ["tool", "--model-dir", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert seen["args"] == (tmp_path, 128)


def _request(model_dir: Path, **overrides):
    values = {
        "model_dir": str(model_dir),
        "task": "image_generation",
        "precision": "fp16",
        "quantization": "fp8",
        "dynamic_kv_cache": False,
        "max_sequence_length": None,
        "video_num_frames": None,
        "context_parallel_size": 1,
        "tensor_parallel_size": 1,
        "fp32_layers": [0],
        "mtp_seq_len": None,
        "max_prefill_tokens": None,
        "image_height": None,
        "image_width": None,
        "max_batch_size": 1,
        "verbose": False,
        "backend": "trt",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_rejects_unknown_quantization(tmp_path: Path) -> None:
    """Quantization formats other than fp8 are refused."""
    with pytest.raises(NotImplementedError, match="nvfp4"):
        model.build(_request(tmp_path, quantization="nvfp4"), Mock())


def test_build_rejects_fp8_with_fp32_precision(tmp_path: Path) -> None:
    """FP8 is measured and supported with precision fp16 only."""
    with pytest.raises(ValueError, match="fp16"):
        model.build(_request(tmp_path, precision="fp32"), Mock())


def test_build_requires_the_fp32_t5_graph(tmp_path: Path) -> None:
    """FP8 needs the T5 encoder in fp32 (fp32_layers=[0]): the fp16 T5 graph overflows."""
    for sub in ("transformer", "text_encoder", "vae"):
        (tmp_path / sub).mkdir()
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "PixArtSigmaPipeline"}))
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"num_layers": 2}))
    with pytest.raises(ValueError, match=r"fp32_layers=\[0\]"):
        model.build(_request(tmp_path, fp32_layers=[]), Mock())


class _RecordingNetwork:
    """Counts the FP8 layers a quantized projection adds, without building an engine."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str):
        def add(*args, **kwargs):
            self.calls.append(name)
            return SimpleNamespace(get_output=lambda _index: SimpleNamespace(dtype="out"))

        return add


def test_quantized_projection_uses_quantize_dequantize_matmul() -> None:
    """A quantized projection adds two fp32 Dequantize, one Quantize and a matmul, no cast."""
    name = "encoder.block.0.layer.1.DenseReluDense.wo"
    ctx = PixArtQuantContext(scales={name: 0.05})
    network = _RecordingNetwork()
    weight = np.random.default_rng(2).normal(0.0, 0.1, (32, 16)).astype(np.float32)
    ctx.matmul(network, SimpleNamespace(dtype=trt.float32), weight, name)
    assert network.calls.count("add_dequantize") == 2
    assert network.calls.count("add_quantize") == 1
    assert network.calls.count("add_matrix_multiply") == 1
    assert "add_cast" not in network.calls
    packed = [array for array in ctx.keep_alive if array.dtype == np.uint8]
    assert len(packed) == 1 and packed[0].shape == (32, 16)
    assert all(array.dtype == np.float32 for array in ctx.keep_alive if array.dtype != np.uint8)
    with pytest.raises(ValueError, match="fp32 input"):
        ctx.matmul(network, SimpleNamespace(dtype=trt.float16), weight, name)


class _SpyContext(PixArtQuantContext):
    """Records which projections are quantized."""

    def __init__(self, scales):
        super().__init__(scales=scales)
        self.seen: dict[str, float] = {}

    def matmul(self, network, x, w_io, name):
        self.seen[name] = float(np.abs(w_io).max())
        return super().matmul(network, x, w_io, name)


def _build_t5(quant_ctx) -> int:
    plan = t5.build_t5_encoder_engine(
        _weights(),
        d_model=D_MODEL,
        num_heads=HEADS,
        d_kv=D_KV,
        d_ff=D_FF,
        num_layers=LAYERS,
        vocab_size=VOCAB,
        max_seq_len=SEQ,
        precision="fp32",
        quant_ctx=quant_ctx,
    )
    return len(plan)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_t5_engine_builds_and_is_smaller() -> None:
    """The tiny FP8 T5 encoder builds, quantizes the six linears and is smaller than fp32."""
    ctx = _SpyContext({name: 0.02 for name in t5_projection_names(LAYERS)})
    fp32_size = _build_t5(None)
    fp8_size = _build_t5(ctx)
    assert fp8_size < fp32_size
    assert set(ctx.seen) == set(t5_projection_names(LAYERS))
    key = "encoder.block.1.layer.1.DenseReluDense.wo"
    assert ctx.seen[key] == pytest.approx(float(np.abs(_weights()[f"{key}.weight"]).max()))
    assert "encoder.block.0.layer.0.SelfAttention.o" not in ctx.seen


@pytest.mark.gpu
@pytest.mark.trt
def test_subset_leaves_other_projections_unquantized() -> None:
    """Only the projections that have a scale are quantized."""
    ctx = _SpyContext({"encoder.block.1.layer.1.DenseReluDense.wi_1": 0.02})
    _build_t5(ctx)
    assert set(ctx.seen) == {"encoder.block.1.layer.1.DenseReluDense.wi_1"}
