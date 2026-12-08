# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""deformable_detr FP8 self-quantization: weight quantizer, scale lookup, context, tool, engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import (  # noqa: E402
    calibrate_fp8_scales,
    decoder_builder,
    encoder_builder,
    graph as g,
    model as model_module,
    quantization,
)
from ..quantization import (  # noqa: E402
    CANDIDATE_GROUPS,
    RECIPE_GROUPS,
    calibrate_deformable_detr,
    candidate_names,
    group_of,
    load_activation_scales,
    quantize_fp8_weight,
    scale_key,
)

# A small model config; the wide real one has d_model 256, 6 + 6 layers, 300 queries.
D, FFN, HEADS, POINTS, LEVELS, QUERIES, LABELS = 64, 128, 4, 2, 2, 8, 5
CFG = {
    "d_model": D,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "encoder_attention_heads": HEADS,
    "decoder_attention_heads": HEADS,
    "encoder_n_points": POINTS,
    "decoder_n_points": POINTS,
    "num_feature_levels": LEVELS,
    "num_queries": QUERIES,
    "num_labels": LABELS,
    "box_head_layers": 3,
}


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _attention_weights(rng, weights, prefix):
    for stem, out in (
        ("value_proj", D),
        ("output_proj", D),
        ("sampling_offsets", HEADS * LEVELS * POINTS * 2),
        ("attention_weights", HEADS * LEVELS * POINTS),
    ):
        weights[f"{prefix}.{stem}.weight"] = _rand(rng, out, D)
        weights[f"{prefix}.{stem}.bias"] = _rand(rng, out)


def _tiny_weights(seed: int = 0) -> dict:
    """Random weights with every tensor name the encoder, decoder and heads read."""
    rng = np.random.default_rng(seed)
    weights = {}
    for layer in range(CFG["encoder_layers"]):
        base = f"model.encoder.layers.{layer}"
        _attention_weights(rng, weights, f"{base}.self_attn")
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            weights[f"{base}.{norm}.weight"] = np.ones(D, np.float32)
            weights[f"{base}.{norm}.bias"] = _rand(rng, D)
        weights[f"{base}.mlp.fc1.weight"] = _rand(rng, FFN, D)
        weights[f"{base}.mlp.fc1.bias"] = _rand(rng, FFN)
        weights[f"{base}.mlp.fc2.weight"] = _rand(rng, D, FFN)
        weights[f"{base}.mlp.fc2.bias"] = _rand(rng, D)
    for layer in range(CFG["decoder_layers"]):
        base = f"model.decoder.layers.{layer}"
        for stem in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{base}.self_attn.{stem}.weight"] = _rand(rng, D, D)
            weights[f"{base}.self_attn.{stem}.bias"] = _rand(rng, D)
        _attention_weights(rng, weights, f"{base}.encoder_attn")
        for norm in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
            weights[f"{base}.{norm}.weight"] = np.ones(D, np.float32)
            weights[f"{base}.{norm}.bias"] = _rand(rng, D)
        weights[f"{base}.mlp.fc1.weight"] = _rand(rng, FFN, D)
        weights[f"{base}.mlp.fc1.bias"] = _rand(rng, FFN)
        weights[f"{base}.mlp.fc2.weight"] = _rand(rng, D, FFN)
        weights[f"{base}.mlp.fc2.bias"] = _rand(rng, D)
    weights["model.query_position_embeddings.weight"] = _rand(rng, QUERIES, 2 * D)
    weights["model.reference_points.weight"] = _rand(rng, 2, D)
    weights["model.reference_points.bias"] = _rand(rng, 2)
    weights["class_embed.0.weight"] = _rand(rng, LABELS, D)
    weights["class_embed.0.bias"] = _rand(rng, LABELS)
    sizes = [(D, D), (D, D), (4, D)]
    for index, (out, inp) in enumerate(sizes):
        weights[f"bbox_embed.0.layers.{index}.weight"] = _rand(rng, out, inp)
        weights[f"bbox_embed.0.layers.{index}.bias"] = _rand(rng, out)
    return weights


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in candidate_names(CFG)}


@pytest.fixture
def tiny():
    return _tiny_weights()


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


def test_candidate_names_match_the_groups() -> None:
    """Every candidate belongs to exactly one group and every group has members."""
    names = candidate_names(CFG)
    assert len(names) == len(set(names)) == 2 * 6 + 2 * 10 + 4
    assert all(group_of(name) is not None for name in names)
    assert {group_of(name) for name in names} == set(CANDIDATE_GROUPS)
    assert set(RECIPE_GROUPS) <= set(CANDIDATE_GROUPS)
    assert group_of("model.backbone.model.conv1") is None
    assert group_of("model.input_proj.0.0") is None


def test_scale_key_names_the_model_config_and_weights(tiny) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    key = scale_key(CFG, tiny)
    assert key.startswith(f"deformable_detr-d{D}-e2-d2-h{HEADS}-p{POINTS}-l{LEVELS}-q{QUERIES}")
    assert scale_key(CFG, _tiny_weights(seed=1)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(CFG, tiny)


def test_committed_scales_cover_every_candidate() -> None:
    """Every committed entry has a positive scale, or null, for every candidate linear."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        cfg = dict(CFG)
        cfg["d_model"], cfg["encoder_layers"], cfg["decoder_layers"] = (
            int(part[1:]) for part in key.split("-")[1:4]
        )
        assert set(scales) == set(candidate_names(cfg)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        recipe = [n for n in scales if group_of(n) in RECIPE_GROUPS]
        assert recipe and any(scales[n] is not None for n in recipe), key


def test_context_quantizes_the_recipe_groups_only(tiny, monkeypatch) -> None:
    """Only the recipe groups get an FP8 weight of the loaded shape; the rest stay fp16."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16")
    expected = {n for n in candidate_names(CFG) if group_of(n) in RECIPE_GROUPS}
    assert set(ctx.scales) == expected
    name = sorted(expected)[0]
    entry = ctx.scales[name]
    assert entry.input_scale == pytest.approx(0.02)
    source = tiny[f"{name}.weight"]
    assert (entry.weight.out_features, entry.weight.in_features) == source.shape
    packed, scale = quantize_fp8_weight(source)
    assert np.array_equal(entry.weight.packed, packed)
    assert entry.weight.weight_scale == pytest.approx(scale)
    assert ctx.should_quantize(name)
    assert not ctx.should_quantize("class_embed.0")


def test_groups_select_modules(tiny, monkeypatch) -> None:
    """An explicit group list quantizes exactly those modules; an unknown group is an error."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16", groups=("head_box",))
    assert set(ctx.scales) == {f"bbox_embed.0.layers.{i}" for i in range(3)}
    with pytest.raises(ValueError, match="unknown"):
        calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16", groups=("nope",))


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    target = "model.encoder.layers.1.mlp.fc2"
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda *_: _all_scales(null=(target,))
    )
    ctx = calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16")
    assert not ctx.should_quantize(target)
    assert ctx.should_quantize("model.encoder.layers.0.mlp.fc2")


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A recipe projection missing from the file fails the build and names the tool."""
    scales = _all_scales()
    del scales["model.encoder.layers.0.mlp.fc2"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.fc2.*calibrate_fp8_scales\.py"):
        calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    scales = _all_scales()
    scales["model.encoder.layers.9.mlp.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"layers\.9\.mlp\.fc1"):
        calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    tiny["model.encoder.layers.0.mlp.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_deformable_detr(CFG, tiny, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_deformable_detr(CFG, tiny, "fp8", precision=precision)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_deformable_detr(CFG, tiny, "nvfp4", precision="fp16")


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
        task="object_detection",
        backend="trt",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        video_num_frames=None,
        max_sequence_length=None,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        precision="fp16",
        image_height=None,
        image_width=None,
        model_dir=str(model_dir),
        verbose=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_checkpoint_stub(path: Path, **config) -> None:
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_build_refuses_other_quantization(tmp_path) -> None:
    """A quantization other than fp8 or none is rejected."""
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(tmp_path, quantization="nvfp4"), _Writer())


def test_build_refuses_fp8_with_fp32(tmp_path) -> None:
    """FP8 needs the fp16 build; the check runs before any weight is read."""
    from safetensors.numpy import save_file

    _write_checkpoint_stub(tmp_path)
    weights = {
        "model.backbone.conv_encoder.model.conv1.weight": np.zeros((1,), np.float32),
        "model.level_embed": np.zeros((1,), np.float32),
        "model.query_position_embeddings.weight": np.zeros((1,), np.float32),
        "class_embed.0.weight": np.zeros((1,), np.float32),
    }
    save_file(weights, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="precision fp16"):
        model_module.build(_request(tmp_path, precision="fp32"), _Writer())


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


def test_module_names_map_onto_builder_names() -> None:
    """transformers module paths map to the builder names the scale file uses."""
    name = calibrate_fp8_scales.module_to_name
    assert name("model.encoder.layers.3.fc1") == "model.encoder.layers.3.mlp.fc1"
    assert name("model.decoder.layers.0.self_attn.out_proj") == (
        "model.decoder.layers.0.self_attn.o_proj"
    )
    assert name("model.encoder.layers.0.self_attn.value_proj") == (
        "model.encoder.layers.0.self_attn.value_proj"
    )
    assert name("class_embed.0") == "class_embed.0"


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {f"model.encoder.layers.{layer}.mlp.fc2": 0.01 for layer in range(6)}
    scales.update({f"model.encoder.layers.{layer}.mlp.fc1": 0.02 for layer in range(6)})
    scales["bbox_embed.0.layers.0"] = 5.0  # a head is its own kind, never an outlier
    scales["model.encoder.layers.3.mlp.fc2"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["model.encoder.layers.3.mlp.fc2"]
    assert table["model.encoder.layers.3.mlp.fc2"] is None
    assert table["model.encoder.layers.2.mlp.fc2"] == 0.01
    assert table["model.encoder.layers.3.mlp.fc1"] == 0.02
    assert table["bbox_embed.0.layers.0"] == 5.0


def test_split_indices_spread_calibration_and_hold_out_the_rest() -> None:
    """Calibration and evaluation images are disjoint and both span the whole set."""
    calibration, held_out = calibrate_fp8_scales.split_indices(800, 256)
    assert len(calibration) == 256 and calibration[-1] > 700
    assert not set(calibration) & set(held_out)
    assert len(calibration) + len(held_out) == 800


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
        np.random.default_rng(0).standard_normal((32, 64)).astype("f")
    )
    ctx = quantization.DeformableDetrQuantContext(
        scales={"m": quantization._LayerScales(0.1, quantization._FP8Weight(packed, scale, 32, 64))}
    )
    out = g.add_linear(network, activation, None, None, np.float16, quant=ctx, name="m")
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert trt.LayerType.CAST not in [layer.type for layer in layers]
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 2
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert tuple(out.shape) == (1, 8, 32)
    assert out.dtype == trt.float16


def _build_tiny_engine(weights, quant) -> bytes:
    """Encoder, decoder and heads over two tiny dynamic feature levels."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    levels = [network.add_input(f"level_{i}", trt.float16, (1, D, -1, -1)) for i in range(LEVELS)]
    shapes = [g.shape_of(network, level, [2, 3]) for level in levels]
    hidden = g.concat(network, [g.spatial_to_tokens(network, x) for x in levels], axis=1)
    position = network.add_cast(
        g.add_constant(network, (1, 1, D), np.full((1, 1, D), 0.01, np.float32)), trt.float16
    ).get_output(0)
    memory = encoder_builder.build_encoder(
        network, hidden, position, weights, shapes, CFG, dtype=np.float16, quant=quant
    )
    decoded, reference = decoder_builder.build_decoder(
        network, memory, weights, shapes, CFG, dtype=np.float16, quant=quant
    )
    logits, boxes = decoder_builder.build_heads(
        network, decoded, reference, weights, CFG, dtype=np.float16, quant=quant
    )
    for tensor, name in ((logits, "logits"), (boxes, "boxes")):
        tensor.name = name
        network.mark_output(tensor)
    config = builder.create_builder_config()
    quantization.configure_fp8_build(config, quant)
    profile = builder.create_optimization_profile()
    for level in levels:
        profile.set_shape(level.name, (1, D, 1, 1), (1, D, 4, 4), (1, D, 8, 8))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    return bytes(plan)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_engine_builds_with_fp8_everywhere(tiny, monkeypatch) -> None:
    """Every candidate group (attention output projections included) builds as FP8."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales())
    ctx = calibrate_deformable_detr(
        CFG, tiny, "fp8", precision="fp16", groups=tuple(CANDIDATE_GROUPS)
    )
    assert len(ctx.scales) == len(candidate_names(CFG))
    plain = _build_tiny_engine(tiny, None)
    quantized = _build_tiny_engine(tiny, ctx)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def layer_details(plan: bytes) -> str:
        loaded = runtime.deserialize_cuda_engine(plan)
        inspector = loaded.create_engine_inspector()
        return inspector.get_engine_information(trt.LayerInformationFormat.JSON).lower()

    # The tiny weights are too small for the plan to shrink; the layer details show FP8.
    assert "fp8" in layer_details(quantized)
    assert "fp8" not in layer_details(plain)
    engine = runtime.deserialize_cuda_engine(quantized)
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "level_0",
        "level_1",
        "logits",
        "boxes",
    }
