# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron-BERT FP8 self-quantization: weight quantizer, scales, context, calibration, engine."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from .. import calibrate_fp8_scales, model as model_module, quantization
from ..model import EncoderConfig, _load_checkpoint
from ..quantization import (
    PROJECTIONS,
    load_activation_scales,
    module_names,
    quantize_checkpoint,
    quantize_fp8_weight,
    scale_key,
)

# Wide enough that FP8 weight savings dominate the per-layer Q/DQ plan overhead.
HIDDEN, INTER, LAYERS, HEADS, VOCAB, SEQ = 256, 512, 3, 4, 64, 32


def _write_tiny_checkpoint(path: Path, seed: int = 0) -> None:
    """Write a small Megatron-BERT checkpoint (``bert.`` prefix) and its config."""
    import torch

    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.05

    config = {
        "model_type": "megatron-bert",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "max_position_embeddings": SEQ,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    state = {
        "bert.embeddings.word_embeddings.weight": rand(VOCAB, HIDDEN),
        "bert.embeddings.position_embeddings.weight": rand(SEQ, HIDDEN),
        "bert.embeddings.token_type_embeddings.weight": rand(2, HIDDEN),
        "bert.encoder.ln.weight": 1 + rand(HIDDEN),
        "bert.encoder.ln.bias": rand(HIDDEN),
    }
    for layer in range(LAYERS):
        prefix = f"bert.encoder.layer.{layer}"
        for norm in ("attention.ln", "ln"):
            state[f"{prefix}.{norm}.weight"] = 1 + rand(HIDDEN)
            state[f"{prefix}.{norm}.bias"] = rand(HIDDEN)
        for name, (rows, columns) in {
            "attention.self.query": (HIDDEN, HIDDEN),
            "attention.self.key": (HIDDEN, HIDDEN),
            "attention.self.value": (HIDDEN, HIDDEN),
            "attention.output.dense": (HIDDEN, HIDDEN),
            "intermediate.dense": (INTER, HIDDEN),
            "output.dense": (HIDDEN, INTER),
        }.items():
            state[f"{prefix}.{name}.weight"] = rand(rows, columns)
            state[f"{prefix}.{name}.bias"] = rand(rows)
    torch.save(state, path / "pytorch_model.bin")


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config and weights as the build loads them."""
    _write_tiny_checkpoint(tmp_path)
    return EncoderConfig.load(tmp_path), _load_checkpoint(tmp_path), tmp_path


def _all_scales(layers: int, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in module_names(layers)}


def _patch_scales(monkeypatch, scales) -> None:
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)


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


def test_module_names_cover_every_layer_but_not_attention_output() -> None:
    """Five projections per layer; the attention output projection stays fp16."""
    names = module_names(4)
    assert len(names) == 4 * len(PROJECTIONS) == 20
    assert "layer.3.attention.self.value" in names and "layer.3.output.dense" in names
    assert not any("attention.output" in name for name in names)


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path_factory) -> None:
    """The key holds the config values and weight sums, so other weights get another key."""
    config, weights, _ = tiny
    key = scale_key(config, weights)
    assert key.startswith(f"megatron_bert-h{HIDDEN}-l{LAYERS}-i{INTER}-n{HEADS}-v{VOCAB}-w")
    other = tmp_path_factory.mktemp("other")
    _write_tiny_checkpoint(other, seed=1)
    assert scale_key(config, _load_checkpoint(other)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    config, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(config, weights)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its model."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert set(scales) == set(module_names(layers)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each projection gets its own FP8 weight in [out, in] layout and weight scale."""
    config, weights, _ = tiny
    _patch_scales(monkeypatch, _all_scales(LAYERS))
    context = quantize_checkpoint(config, weights, "fp8", precision="fp16")
    assert len(context.scales) == LAYERS * len(PROJECTIONS)
    for stem in PROJECTIONS:
        entry = context.scales[f"layer.1.{stem}"]
        matrix = weights[f"encoder.layer.1.{stem}.weight"].float().numpy()
        assert entry.input_scale == pytest.approx(0.02)
        assert entry.weight.packed.shape == matrix.shape
        assert entry.weight.weight_scale == pytest.approx(float(np.abs(matrix).max()) / 448.0)
        assert np.array_equal(entry.weight.packed, quantize_fp8_weight(matrix)[0])
    assert "layer.0.attention.output.dense" not in context.scales


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection fp16 on purpose."""
    config, weights, _ = tiny
    name = "layer.1.output.dense"
    _patch_scales(monkeypatch, _all_scales(LAYERS, null=(name,)))
    context = quantize_checkpoint(config, weights, "fp8", precision="fp16")
    assert name not in context.scales and "layer.0.output.dense" in context.scales
    assert len(context.scales) == LAYERS * len(PROJECTIONS) - 1


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    config, weights, _ = tiny
    scales = _all_scales(LAYERS)
    del scales["layer.0.intermediate.dense"]
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match=r"layer\.0\.intermediate\.dense.*calibrate_fp8"):
        quantize_checkpoint(config, weights, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    config, weights, _ = tiny
    scales = _all_scales(LAYERS)
    scales["layer.9.output.dense"] = 0.02
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match=r"layer\.9\.output\.dense"):
        quantize_checkpoint(config, weights, "fp8", precision="fp16")


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan")])
def test_non_positive_scale_is_refused(tiny, monkeypatch, value) -> None:
    """A stored scale must be finite and positive."""
    config, weights, _ = tiny
    scales = _all_scales(LAYERS)
    scales["layer.2.attention.self.key"] = value
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="finite and positive"):
        quantize_checkpoint(config, weights, "fp8", precision="fp16")


def test_fp8_needs_fp16_and_fp8_only(tiny, monkeypatch) -> None:
    """FP8 is built on the fp16 engine only, and only fp8 is implemented."""
    config, weights, _ = tiny
    _patch_scales(monkeypatch, _all_scales(LAYERS))
    with pytest.raises(ValueError, match="precision fp16"):
        quantize_checkpoint(config, weights, "fp8", precision="fp32")
    with pytest.raises(NotImplementedError, match="fp8"):
        quantize_checkpoint(config, weights, "nvfp4", precision="fp16")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint carrying FP8 scale tensors is refused."""
    config, weights, _ = tiny
    _patch_scales(monkeypatch, _all_scales(LAYERS))
    weights = dict(weights)
    weights["encoder.layer.0.output.dense.weight_scale"] = weights["encoder.ln.weight"][:1]
    with pytest.raises(ValueError, match="already quantized"):
        quantize_checkpoint(config, weights, "fp8", precision="fp16")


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
    from tensorrt_model_connect import BuildRequest

    values = dict(
        model_dir=model_dir,
        output_path=model_dir / "encoder.trtmc",
        family="megatron_bert",
        task="encoding",
        precision="fp16",
        quantization="fp8",
        max_sequence_length=SEQ,
    )
    values.update(overrides)
    return BuildRequest(**values)


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"precision": "fp32"}, ValueError, "precision fp16"),
        ({"quantization": "nvfp4"}, NotImplementedError, "fp8 or none"),
    ],
)
def test_build_refuses_before_reading_weights(tiny, monkeypatch, overrides, error, match) -> None:
    """FP8 on the FP32 engine, or another quantization, fails before the checkpoint is read."""
    *_, model_dir = tiny
    monkeypatch.setattr(
        model_module, "_load_checkpoint", lambda *_: pytest.fail("must fail before loading")
    )
    with pytest.raises(error, match=match):
        model_module.build(_request(model_dir, **overrides), _Writer())


# --- calibration tool ---------------------------------------------------------------------


def test_projection_name_matches_only_quantized_projections() -> None:
    """Only q/k/v and the two feed-forward projections are calibrated, under either root."""
    name = calibrate_fp8_scales.projection_name
    for stem in PROJECTIONS:
        assert name(f"encoder.layer.11.{stem}") == f"layer.11.{stem}"
        assert name(f"bert.encoder.layer.3.{stem}") == f"layer.3.{stem}"
    assert name("encoder.layer.2.attention.output.dense") is None
    assert name("encoder.layer.0.ln") is None
    assert name("encoder.layer.0.output.dense.input_quantizer") is None


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"layer.{layer}.output.dense": 0.01 for layer in range(6)}
    scales.update({f"layer.{layer}.intermediate.dense": 0.02 for layer in range(6)})
    scales["layer.3.output.dense"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["layer.3.output.dense"]
    assert table["layer.3.output.dense"] is None
    assert table["layer.2.output.dense"] == 0.01
    assert table["layer.3.intermediate.dense"] == 0.02


def test_passages_are_disjoint_runs_of_the_requested_lengths() -> None:
    """Passages take consecutive tokens across lines and never reuse a token."""
    lines = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    assert calibrate_fp8_scales.passages(lines, [2, 4, 2]) == [[1, 2], [3, 4, 5, 6], [7, 8]]
    assert calibrate_fp8_scales.passages(lines, [5, 5]) == [[1, 2, 3, 4, 5]]


def test_calibration_lengths_mix_short_and_long() -> None:
    """Short passages have 16 to the longest body; the long ones come last."""
    lengths = calibrate_fp8_scales.calibration_lengths(100, 3, 510)
    assert len(lengths) == 103
    assert all(16 <= length <= 510 for length in lengths[:100])
    assert lengths[100:] == [510] * 3
    assert lengths == calibrate_fp8_scales.calibration_lengths(100, 3, 510)


def test_calibration_cli(monkeypatch) -> None:
    """The command line passes the model directory and passage counts."""
    seen = {}
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: seen.update(c=args))
    monkeypatch.setattr(
        "sys.argv", ["x", "--model-dir", "m", "--short-passages", "5", "--long-passages", "1"]
    )
    calibrate_fp8_scales.main()
    assert seen["c"] == (Path("m"), 5, 1)


# --- engine -------------------------------------------------------------------------------


@pytest.mark.trt
def test_layer_shares_one_quantize_for_query_key_value(tiny, monkeypatch) -> None:
    """One layer has three Quantize layers (q/k/v shared, fc1, fc2), all Dequantize fp16."""
    import tensorrt as trt

    from ..network import EncoderGraph

    config, weights, _ = tiny
    scales = _all_scales(LAYERS)
    scales["layer.0.attention.self.key"] = 0.03  # the shared input takes the largest scale
    _patch_scales(monkeypatch, scales)
    context = quantize_checkpoint(config, weights, "fp8", precision="fp16")
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = EncoderGraph(network, config, weights, SEQ, precision="fp16", quant=context)
    hidden = network.add_input("x", trt.float16, (SEQ, HIDDEN))
    mask = network.add_input("m", trt.float16, (1, 1, SEQ))
    out = graph.layer(hidden, 0, mask)
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    quantize = [layer for layer in layers if layer.type == trt.LayerType.QUANTIZE]
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(quantize) == 3
    assert len(dequantize) == 3 + len(PROJECTIONS)
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out.dtype == trt.float16
    shared = [layer for layer in quantize if layer.get_input(0).name == hidden.name]
    assert len(shared) == 0  # q/k/v read the normalized input, not the residual


@pytest.mark.trt
def test_engine_builds_with_fp8_weights(tiny, monkeypatch) -> None:
    """The quantized engine builds from the real build path, stores FP8 weights and is smaller."""
    import tensorrt as trt

    *_, model_dir = tiny
    _patch_scales(monkeypatch, _all_scales(LAYERS))
    monkeypatch.setattr(model_module, "_tokenizer", lambda *_: (b"{}", 1, 2))
    plain, quantized = _Writer(), _Writer()
    model_module.build(_request(model_dir, quantization=None), plain)
    model_module.build(_request(model_dir), quantized)
    plain_plan, fp8_plan = plain.files["engine.plan"], quantized.files["engine.plan"]
    assert len(fp8_plan) < 0.8 * len(plain_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(fp8_plan)
    assert engine is not None
    assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
    inspector = engine.create_engine_inspector()
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    assert "Quantize" in layers or "fp8" in layers.lower() or "e4m3" in layers.lower()
