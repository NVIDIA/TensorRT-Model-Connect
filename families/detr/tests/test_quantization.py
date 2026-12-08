# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""detr FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool, engine."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from .. import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    PARTS,
    calibrate_detr,
    load_activation_scales,
    part_modules,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

# A DETR with the real ResNet-50 channel layout (one block per stage) and a small transformer.
D_MODEL, FFN, HEADS, LAYERS, QUERIES, LABELS = 64, 128, 4, 2, 10, 5
_STAGES = ((1, 64, 256), (2, 128, 512), (3, 256, 1024), (4, 512, 2048))
_BACKBONE = "model.backbone.conv_encoder.model"


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _bn(tensors, rng, prefix, channels):
    tensors[f"{prefix}.weight"] = np.ones(channels, np.float32)
    tensors[f"{prefix}.bias"] = _rand(rng, channels)
    tensors[f"{prefix}.running_mean"] = np.zeros(channels, np.float32)
    tensors[f"{prefix}.running_var"] = np.ones(channels, np.float32)


def _attention(tensors, rng, prefix):
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        tensors[f"{prefix}.{name}.weight"] = _rand(rng, D_MODEL, D_MODEL)
        tensors[f"{prefix}.{name}.bias"] = _rand(rng, D_MODEL)


def _norm(tensors, rng, prefix):
    tensors[f"{prefix}.weight"] = np.ones(D_MODEL, np.float32)
    tensors[f"{prefix}.bias"] = _rand(rng, D_MODEL)


def _linear(tensors, rng, prefix, out_features, in_features):
    tensors[f"{prefix}.weight"] = _rand(rng, out_features, in_features)
    tensors[f"{prefix}.bias"] = _rand(rng, out_features)


def _write_tiny_detr(path: Path, seed: int = 0) -> None:
    """Write a small DETR checkpoint (pytorch_model.bin) and its config."""
    rng = np.random.default_rng(seed)
    config = {
        "model_type": "detr",
        "architectures": ["DetrForObjectDetection"],
        "num_queries": QUERIES,
        "num_labels": LABELS,
        "d_model": D_MODEL,
        "encoder_layers": LAYERS,
        "decoder_layers": LAYERS,
        "encoder_attention_heads": HEADS,
        "decoder_attention_heads": HEADS,
        "encoder_ffn_dim": FFN,
        "decoder_ffn_dim": FFN,
        "position_embedding_type": "sine",
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    t: dict[str, np.ndarray] = {}
    t[f"{_BACKBONE}.conv1.weight"] = _rand(rng, 64, 3, 7, 7)
    _bn(t, rng, f"{_BACKBONE}.bn1", 64)
    in_ch = 64
    for layer, width, out_ch in _STAGES:
        p = f"{_BACKBONE}.layer{layer}.0"
        t[f"{p}.conv1.weight"] = _rand(rng, width, in_ch, 1, 1)
        _bn(t, rng, f"{p}.bn1", width)
        t[f"{p}.conv2.weight"] = _rand(rng, width, width, 3, 3)
        _bn(t, rng, f"{p}.bn2", width)
        t[f"{p}.conv3.weight"] = _rand(rng, out_ch, width, 1, 1)
        _bn(t, rng, f"{p}.bn3", out_ch)
        t[f"{p}.downsample.0.weight"] = _rand(rng, out_ch, in_ch, 1, 1)
        _bn(t, rng, f"{p}.downsample.1", out_ch)
        in_ch = out_ch
    t["model.input_projection.weight"] = _rand(rng, D_MODEL, 2048, 1, 1)
    t["model.input_projection.bias"] = _rand(rng, D_MODEL)
    t["model.query_position_embeddings.weight"] = _rand(rng, QUERIES, D_MODEL)
    for layer in range(LAYERS):
        p = f"model.encoder.layers.{layer}"
        _attention(t, rng, f"{p}.self_attn")
        _norm(t, rng, f"{p}.self_attn_layer_norm")
        _linear(t, rng, f"{p}.fc1", FFN, D_MODEL)
        _linear(t, rng, f"{p}.fc2", D_MODEL, FFN)
        _norm(t, rng, f"{p}.final_layer_norm")
        p = f"model.decoder.layers.{layer}"
        _attention(t, rng, f"{p}.self_attn")
        _norm(t, rng, f"{p}.self_attn_layer_norm")
        _attention(t, rng, f"{p}.encoder_attn")
        _norm(t, rng, f"{p}.encoder_attn_layer_norm")
        _linear(t, rng, f"{p}.fc1", FFN, D_MODEL)
        _linear(t, rng, f"{p}.fc2", D_MODEL, FFN)
        _norm(t, rng, f"{p}.final_layer_norm")
    _norm(t, rng, "model.decoder.layernorm")
    _linear(t, rng, "class_labels_classifier", LABELS + 1, D_MODEL)
    _linear(t, rng, "bbox_predictor.layers.0", D_MODEL, D_MODEL)
    _linear(t, rng, "bbox_predictor.layers.1", D_MODEL, D_MODEL)
    _linear(t, rng, "bbox_predictor.layers.2", 4, D_MODEL)
    torch.save({k: torch.from_numpy(v) for k, v in t.items()}, path / "pytorch_model.bin")


def _load(path: Path):
    config = ModelConfig.from_dir(path)
    weights = model_module._DetrModel().load_weights(str(path), config, precision="fp16")
    return config, config.raw["_detr_config"], weights


@pytest.fixture
def tiny(tmp_path: Path):
    """The tiny model's config, resolved geometry and fp16 weights as the build loads them."""
    _write_tiny_detr(tmp_path)
    config, cfg, weights = _load(tmp_path)
    return config, cfg, weights, tmp_path


def _all_scales(cfg: dict, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(cfg)}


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


def test_parts_list_the_linears_of_the_checkpoint(tiny) -> None:
    """Every listed module has a weight in the checkpoint; the parts do not overlap."""
    _, cfg, weights, _ = tiny
    names = projection_names(cfg)
    assert len(names) == len(set(names))
    assert all(f"{name}.weight" in weights for name in names)
    assert len(part_modules(cfg, "encoder_mlp")) == LAYERS * 2
    assert len(part_modules(cfg, "encoder_attention")) == LAYERS * 3
    assert len(part_modules(cfg, "decoder_self_attention")) == LAYERS * 3
    assert len(part_modules(cfg, "decoder_cross_attention")) == LAYERS * 3
    assert len(part_modules(cfg, "decoder_mlp")) == LAYERS * 2
    assert len(part_modules(cfg, "attention_output")) == LAYERS * 3
    assert part_modules(cfg, "heads")[0] == "class_labels_classifier"
    assert len(names) == LAYERS * 16 + 4
    with pytest.raises(ValueError, match="unknown detr part"):
        part_modules(cfg, "backbone")


def test_scale_key_names_the_model_config_and_weights(tiny, tmp_path_factory) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    _, cfg, weights, _ = tiny
    key = scale_key(cfg, weights)
    assert key.startswith(
        f"detr-d{D_MODEL}-e{LAYERS}-d{LAYERS}-fe{FFN}-fd{FFN}-h{HEADS}x{HEADS}-q{QUERIES}-w"
    )
    other = tmp_path_factory.mktemp("other")
    _write_tiny_detr(other, seed=1)
    _, other_cfg, other_weights = _load(other)
    assert scale_key(other_cfg, other_weights) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    _, cfg, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(cfg, weights)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every linear of its model."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        match = re.match(r"detr-d(\d+)-e(\d+)-d(\d+)-fe(\d+)-fd(\d+)-h(\d+)x(\d+)-q(\d+)-w", key)
        assert match, key
        cfg = {"encoder_layers": int(match[2]), "decoder_layers": int(match[3])}
        assert set(scales) == set(projection_names(cfg)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each module gets an FP8 weight of the loaded [in, out] shape with its own weight scale."""
    _, cfg, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    ctx = calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=PARTS)

    assert len(ctx.scales) == len(projection_names(cfg))
    fc1 = ctx.scales["model.decoder.layers.1.fc1"]
    assert fc1.input_scale == pytest.approx(0.02)
    assert (fc1.weight.in_features, fc1.weight.out_features) == (D_MODEL, FFN)
    head = ctx.scales["class_labels_classifier"].weight
    assert (head.in_features, head.out_features) == (D_MODEL, LABELS + 1)

    name = "model.decoder.layers.0.encoder_attn.k_proj"
    source = np.asarray(weights[f"{name}.weight"], dtype=np.float32).T
    packed, scale = quantize_fp8_weight(source)
    assert np.array_equal(ctx.scales[name].weight.packed, packed)
    assert ctx.scales[name].weight.weight_scale == pytest.approx(scale)
    assert ctx.should_quantize("model.encoder.layers.0.self_attn.out_proj")


def test_parts_select_what_is_quantized(tiny, monkeypatch) -> None:
    """Only the linears of the requested parts become FP8; the scale file may hold more."""
    _, cfg, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    ctx = calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=("encoder_mlp",))
    assert set(ctx.scales) == set(part_modules(cfg, "encoder_mlp"))
    assert not ctx.should_quantize("model.decoder.layers.0.fc1")
    assert not ctx.should_quantize("model.encoder.layers.0.self_attn.q_proj")
    assert not ctx.should_quantize("class_labels_classifier")


def test_default_recipe_quantizes_only_the_mlps(tiny, monkeypatch) -> None:
    """The recipe quantizes fc1 and fc2 of the encoder and decoder, nothing else."""
    _, cfg, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    ctx = calibrate_detr(cfg, weights, "fp8", precision="fp16")
    assert set(ctx.scales) == set(projection_names(cfg, quantization.RECIPE_PARTS))
    assert len(ctx.scales) == LAYERS * 4
    for module in (
        "model.encoder.layers.0.self_attn.q_proj",
        "model.decoder.layers.0.self_attn.v_proj",
        "model.decoder.layers.0.encoder_attn.k_proj",
        "model.decoder.layers.0.self_attn.out_proj",
        "model.encoder.layers.1.self_attn.out_proj",
        "class_labels_classifier",
        "bbox_predictor.layers.2",
    ):
        assert not ctx.should_quantize(module)
    assert ctx.should_quantize("model.decoder.layers.1.fc1")
    assert ctx.should_quantize("model.encoder.layers.1.fc2")


def test_recipe_parts_are_known_parts() -> None:
    """The build recipe only names parts that exist."""
    assert set(quantization.RECIPE_PARTS) <= set(PARTS)


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection in fp16 on purpose."""
    _, cfg, weights, _ = tiny
    off = "model.decoder.layers.1.fc2"
    scales = _all_scales(cfg, null=(off,))
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    ctx = calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=PARTS)
    assert not ctx.should_quantize(off)
    assert ctx.should_quantize("model.decoder.layers.0.fc2")
    assert len(ctx.scales) == len(projection_names(cfg)) - 1


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    _, cfg, weights, _ = tiny
    scales = _all_scales(cfg)
    del scales["model.encoder.layers.0.fc2"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(
        ValueError, match=r"model\.encoder\.layers\.0\.fc2.*calibrate_fp8_scales\.py"
    ):
        calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=PARTS)


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    _, cfg, weights, _ = tiny
    scales = _all_scales(cfg)
    scales["model.encoder.layers.9.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"model\.encoder\.layers\.9\.fc1"):
        calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=PARTS)


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    _, cfg, weights, _ = tiny
    weights["model.encoder.layers.0.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_detr(cfg, weights, "fp8", precision="fp16", parts=PARTS)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(tiny, monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    _, cfg, weights, _ = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_detr(cfg, weights, "fp8", precision=precision, parts=PARTS)


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    _, cfg, weights, _ = tiny
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_detr(cfg, weights, "nvfp4", precision="fp16")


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
        image_height=64,
        image_width=64,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="image_to_boxes",
        model_dir=str(model_dir),
        precision="fp16",
        max_sequence_length=1,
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


def test_build_refuses_an_unknown_model_config(tiny) -> None:
    """The committed table has no entry for the tiny model, so the FP8 build raises."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(model_dir), _Writer())


def test_build_refuses_other_quantization(tiny) -> None:
    """A quantization other than fp8 or none is rejected."""
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(model_dir, quantization="nvfp4"), _Writer())


def test_build_refuses_fp8_with_fp32_precision(tiny, monkeypatch) -> None:
    """FP8 needs the fp16 build; the fp32 build fails before any engine work."""
    _, cfg, *_, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    with pytest.raises(ValueError, match="precision fp16"):
        model_module.build(_request(model_dir, precision="fp32"), _Writer())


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


def test_checkpoint_name_maps_transformers_module_names() -> None:
    """Both naming conventions of transformers map to the checkpoint's names."""
    name = calibrate_fp8_scales.checkpoint_name
    assert name("model.decoder.layers.2.self_attn.o_proj") == (
        "model.decoder.layers.2.self_attn.out_proj"
    )
    assert name("model.decoder.layers.2.encoder_attn.o_proj") == (
        "model.decoder.layers.2.encoder_attn.out_proj"
    )
    assert name("model.encoder.layers.0.mlp.fc1") == "model.encoder.layers.0.fc1"
    assert name("model.encoder.layers.5.mlp.fc2") == "model.encoder.layers.5.fc2"
    for unchanged in (
        "model.encoder.layers.1.self_attn.q_proj",
        "model.encoder.layers.1.fc1",
        "model.encoder.layers.1.self_attn.out_proj",
        "class_labels_classifier",
        "bbox_predictor.layers.1",
    ):
        assert name(unchanged) == unchanged


def test_kind_of_drops_the_layer_index() -> None:
    """Projections of the same kind in different layers share one kind."""
    kind = calibrate_fp8_scales.kind_of
    assert kind("model.encoder.layers.3.fc1") == kind("model.encoder.layers.5.fc1")
    assert kind("model.encoder.layers.3.fc1") != kind("model.decoder.layers.3.fc1")
    assert kind("class_labels_classifier") == "class_labels_classifier"


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null; heads are never outliers."""
    scales = {f"model.encoder.layers.{layer}.fc2": 0.01 for layer in range(6)}
    scales.update({f"model.decoder.layers.{layer}.fc2": 0.02 for layer in range(6)})
    scales["model.encoder.layers.3.fc2"] = 0.5
    scales["class_labels_classifier"] = 9.0
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["model.encoder.layers.3.fc2"]
    assert table["model.encoder.layers.3.fc2"] is None
    assert table["model.encoder.layers.2.fc2"] == 0.01
    assert table["model.decoder.layers.3.fc2"] == 0.02
    assert table["class_labels_classifier"] == 9.0


def test_coco_category_ids_are_the_80_classes_in_detr_id_space() -> None:
    """80 increasing ids inside DETR's 1..90 range, as in the dataset's class order."""
    ids = calibrate_fp8_scales.COCO_CATEGORY_IDS
    assert len(ids) == 80 and list(ids) == sorted(set(ids))
    assert ids[0] == 1 and ids[-1] == 90 and ids[11] == 13 and 12 not in ids


def test_coco_ground_truth_maps_boxes_and_classes() -> None:
    """xyxy pixel boxes become xywh, class index 0 becomes id 1, files follow the fetch names."""
    rows = [
        {"width": 640, "height": 480, "boxes": [[10.0, 20.0, 110.0, 70.0]], "labels": [0]},
        {
            "width": 320,
            "height": 240,
            "boxes": [[0.0, 0.0, 4.0, 5.0], [1.0, 1.0, 3.0, 2.0]],
            "labels": [79, 11],
        },
    ]
    truth = calibrate_fp8_scales.coco_ground_truth(rows)
    assert [image["file_name"] for image in truth["images"]] == ["img_00000.jpg", "img_00001.jpg"]
    first, second, third = truth["annotations"]
    assert first["bbox"] == [10.0, 20.0, 100.0, 50.0] and first["category_id"] == 1
    assert first["area"] == 5000.0 and first["image_id"] == 1 and first["iscrowd"] == 0
    assert second["category_id"] == 90 and third["category_id"] == 13
    assert third["image_id"] == 2
    assert len(truth["categories"]) == 80


def test_split_indices_take_every_other_image_and_hold_out_the_rest() -> None:
    """Calibration is every step-th image; the held-out images are all the others."""
    calibration, held_out = calibrate_fp8_scales.split_indices(800, 300)
    assert calibration == list(range(0, 600, 2))
    assert not set(calibration) & set(held_out)
    assert len(calibration) + len(held_out) == 800
    assert calibrate_fp8_scales.split_indices(100, 10)[0] == list(range(0, 100, 10))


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


def _context(names: dict[str, float]):
    """A context with one random FP8 weight of 64 x 32 per name and the given input scales."""
    scales = {}
    for name, input_scale in names.items():
        weight = np.random.default_rng(0).standard_normal((64, 32)).astype("f")
        packed, scale = quantize_fp8_weight(weight)
        scales[name] = quantization._LayerScales(
            input_scale, quantization._FP8Weight(packed, scale, 64, 32)
        )
    return quantization.DetrQuantContext(scales=scales)


@pytest.mark.gpu
@pytest.mark.trt
def test_dequantize_layers_output_fp16() -> None:
    """Both Dequantize layers of a projection output fp16, and no Cast is added."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (8, 64))
    ctx = _context({"m": 0.1})
    out = ctx.matmul(network, ctx.quantize_input(network, activation, "m"), "m")
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert trt.LayerType.CAST not in [layer.type for layer in layers]
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 2
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out.dtype == trt.float16


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_with_one_input_and_scale_share_one_quantize_pair() -> None:
    """q and k read one tensor with one scale: one Quantize layer; a different scale adds one."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (8, 64))
    ctx = _context({"q": 0.1, "k": 0.1, "v": 0.2})

    def quantizers():
        layers = [network.get_layer(i) for i in range(network.num_layers)]
        return sum(layer.type == trt.LayerType.QUANTIZE for layer in layers)

    ctx.quantize_input(network, activation, "q")
    ctx.quantize_input(network, activation, "k")
    assert quantizers() == 1
    ctx.quantize_input(network, activation, "v")
    assert quantizers() == 2


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_weights(tiny, monkeypatch) -> None:
    """The quantized engine builds from the real build path and keeps the plan's I/O."""
    _, cfg, _, model_dir = tiny
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(cfg))
    quantized = _Writer()
    model_module.build(_request(model_dir), quantized)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        quantized.files["engine.plan"]
    )
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "pixel_values",
        "logits",
        "pred_boxes",
    }
    inspector = engine.create_engine_inspector()
    details = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    assert re.search(r"e4m3|fp8|FP8", details, re.IGNORECASE)


def test_fp8_e2e_case_bounds() -> None:
    from families.detr.tests.test_e2e import CASES, _assert_parity

    _, manifest, case = CASES["detr-resnet-50-fp8"]
    assert manifest["quantization"] == "fp8" and case["premerge"] is True
    reference = [
        {"score": 0.99, "label": 3, "box": [10.0, 10.0, 110.0, 110.0]},
        {"score": 0.55, "label": 77, "box": [200.0, 200.0, 300.0, 300.0]},
    ]

    def check(*detections) -> None:
        actual = {
            "image_height": 400,
            "image_width": 400,
            "boxes": [value for item in detections for value in item[2]],
            "scores": [item[0] for item in detections],
            "classes": [item[1] for item in detections],
        }
        _assert_parity(actual, reference, case)

    good = (0.985, 3, [10.0, 10.0, 110.0, 110.5])
    check(good, (0.56, 77, [200.0, 200.0, 300.0, 300.0]))
    check(good)  # the near-tie detection may vanish
    check(good, (0.505, 77, [200.0, 200.0, 300.0, 300.0]))  # or move within the margin
    with pytest.raises(AssertionError, match="score error"):
        check(good, (0.68, 77, [200.0, 200.0, 300.0, 300.0]))
    with pytest.raises(AssertionError, match="missed"):
        check((0.56, 77, [200.0, 200.0, 300.0, 300.0]))
    with pytest.raises(AssertionError, match="IoU"):
        check((0.985, 3, [13.0, 10.0, 110.0, 110.0]))
    with pytest.raises(AssertionError, match="score error"):
        check((0.95, 3, [10.0, 10.0, 110.0, 110.0]))
    with pytest.raises(AssertionError, match="no reference match"):
        check(good, (0.9, 1, [300.0, 0.0, 390.0, 90.0]))
