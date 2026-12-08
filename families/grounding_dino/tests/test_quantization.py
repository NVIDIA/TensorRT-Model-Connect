# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""grounding_dino FP8 self-quantization: weight quantizer, scale lookup, context, calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, graph, model as model_module, quantization  # noqa: E402
from ..quantization import (  # noqa: E402
    DEFAULT_PARTS,
    PARTS,
    GroundingDinoQuantContext,
    calibrate_grounding_dino,
    load_activation_scales,
    projections,
    quantize_fp8_weight,
    scale_key,
    split_outlier_scales,
)

# A reduced model config: every part exists, with one or two layers each.
CFG = {
    "swin": {"depths": [1, 2], "num_heads": [3, 6]},
    "text": {"num_hidden_layers": 2},
    "d_model": 32,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "image_size": 800,
}
# The real tiny checkpoint: Swin-T, BERT-base, 6 + 6 layers.
REAL = {
    "swin": {"depths": [2, 2, 6, 2], "num_heads": [3, 6, 12, 24]},
    "text": {"num_hidden_layers": 12},
    "d_model": 256,
    "encoder_layers": 6,
    "decoder_layers": 6,
    "image_size": 800,
}


def _weights(cfg: dict, seed: int = 0) -> dict:
    """Small random weights for every quantizable projection plus the key's four tensors."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name in projections(cfg, PARTS):
        weights[f"{name}.weight"] = (rng.standard_normal((8, 16)) * 0.05).astype(np.float32)
        weights[f"{name}.bias"] = np.zeros(8, np.float32)
    weights[f"{quantization.SWIN_PREFIX}.embeddings.patch_embeddings.projection.weight"] = (
        rng.standard_normal((4, 3, 4, 4)).astype(np.float32)
    )
    return weights


def _all_scales(cfg: dict, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projections(cfg, PARTS)}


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


def test_projection_counts_of_the_real_model_config() -> None:
    """Each part lists the projections its docstring names, for the 12 + 12 + 6 + 6 layers."""
    counts = {part: len(projections(REAL, (part,))) for part in PARTS}
    assert counts == {
        "swin": 12 * 6,
        "text": 12 * 6,
        "fusion": 6 * 6,
        "enhancer": 6 * 6,
        "enc_deformable": 6 * 4,
        "dec_self": 6 * 4,
        "dec_text": 6 * 4,
        "dec_deformable": 6 * 2,
        "dec_ffn": 6 * 2,
        "heads": 7,
    }
    names = projections(REAL, PARTS)
    assert len(names) == len(set(names))


def test_offsets_and_attention_weights_are_never_quantized() -> None:
    """The tiny sampling_offsets / attention_weights outputs and the 4-output box layer stay fp16."""
    names = projections(REAL, PARTS)
    assert not [n for n in names if "sampling_offsets" in n or "attention_weights" in n]
    assert "bbox_embed.0.layers.2" not in names
    assert "model.text_projection" not in names


def test_unknown_part_is_refused() -> None:
    """A part name that does not exist is an error, not an empty list."""
    with pytest.raises(ValueError, match="unknown"):
        projections(REAL, ("swin", "lm_head"))


def test_scale_key_names_the_model_config_and_weights() -> None:
    """The key holds config values and weight sums, so other weights get another key."""
    weights = _weights_for_key(REAL)
    key = scale_key(REAL, weights)
    assert key.startswith("grounding_dino-s96d2-2-6-2-t768x12-m256e6d6-i800-w")
    other = _weights_for_key(REAL, seed=1)
    assert scale_key(REAL, other) != key
    assert scale_key(dict(REAL, image_size=640), weights) != key


def _weights_for_key(cfg: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        f"{quantization.SWIN_PREFIX}.embeddings.patch_embeddings.projection.weight": rng.standard_normal(
            (96, 3, 4, 4)
        ).astype(np.float32),
        f"{quantization.TEXT_PREFIX}.encoder.layer.0.attention.self.query.weight": rng.standard_normal(
            (768, 768)
        ).astype(np.float32),
        "model.encoder.layers.0.fusion_layer.attn.vision_proj.weight": rng.standard_normal(
            (1024, 256)
        ).astype(np.float32),
        "model.decoder.layers.0.fc1.weight": rng.standard_normal((2048, 256)).astype(np.float32),
    }


def test_unknown_model_config_is_refused() -> None:
    """A model config without committed scales fails and names the calibration tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(REAL, _weights_for_key(REAL))


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its model."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        match = re.match(r"grounding_dino-s\d+d([\d-]+)-t\d+x(\d+)-m\d+e(\d+)d(\d+)-i(\d+)-w", key)
        assert match, key
        depths = [int(v) for v in match.group(1).split("-")]
        cfg = {
            "swin": {"depths": depths},
            "text": {"num_hidden_layers": int(match.group(2))},
            "encoder_layers": int(match.group(3)),
            "decoder_layers": int(match.group(4)),
        }
        assert set(scales) == set(projections(cfg, PARTS)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_default_parts_are_valid_parts() -> None:
    """The parts built by quantization=fp8 exist."""
    assert DEFAULT_PARTS and set(DEFAULT_PARTS) <= set(PARTS)


def test_context_quantizes_the_loaded_weights(monkeypatch) -> None:
    """Each module gets an FP8 weight of the loaded shape and its own weight scale."""
    weights = _weights(CFG)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(CFG))
    ctx = calibrate_grounding_dino(weights, CFG, "fp8", precision="fp16")
    assert len(ctx.scales) == len(projections(CFG, DEFAULT_PARTS))
    name = projections(CFG, ("text",))[0]
    entry = ctx.scales[name]
    assert entry.input_scale == pytest.approx(0.02)
    assert (entry.weight.out_features, entry.weight.in_features) == (8, 16)
    packed, scale = quantize_fp8_weight(np.asarray(weights[f"{name}.weight"]))
    assert np.array_equal(entry.weight.packed, packed)
    assert entry.weight.weight_scale == pytest.approx(scale)
    assert ctx.should_quantize(name)
    assert not ctx.should_quantize("model.text_projection")
    assert not ctx.should_quantize(None)


def test_parts_select_projections(monkeypatch) -> None:
    """Only the requested parts are quantized."""
    weights = _weights(CFG)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(CFG))
    ctx = calibrate_grounding_dino(weights, CFG, "fp8", precision="fp16", parts=("dec_ffn",))
    assert set(ctx.scales) == set(projections(CFG, ("dec_ffn",)))


def test_null_entry_stays_unquantized(monkeypatch) -> None:
    """A null scale (outlier) leaves that projection in fp16 on purpose."""
    weights = _weights(CFG)
    target = projections(CFG, DEFAULT_PARTS)[0]
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda *_: _all_scales(CFG, null=(target,))
    )
    ctx = calibrate_grounding_dino(weights, CFG, "fp8", precision="fp16")
    assert not ctx.should_quantize(target)
    assert len(ctx.scales) == len(projections(CFG, DEFAULT_PARTS)) - 1


def test_projection_without_a_scale_is_refused(monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    scales = _all_scales(CFG)
    del scales["model.text_backbone.encoder.layer.0.output.dense"]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"layer\.0\.output\.dense.*calibrate_fp8_scales\.py"):
        calibrate_grounding_dino(_weights(CFG), CFG, "fp8", precision="fp16")


def test_scale_for_an_unknown_projection_is_refused(monkeypatch) -> None:
    """A table with more layers than the model is a mismatch, not a silent partial build."""
    scales = _all_scales(CFG)
    scales["model.decoder.layers.9.fc1"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=r"decoder\.layers\.9\.fc1"):
        calibrate_grounding_dino(_weights(CFG), CFG, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    weights = _weights(CFG)
    weights["model.decoder.layers.0.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(CFG))
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_grounding_dino(weights, CFG, "fp8", precision="fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fp8_needs_fp16_precision(monkeypatch, precision) -> None:
    """FP8 is built on the fp16 engine only."""
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _all_scales(CFG))
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_grounding_dino(_weights(CFG), CFG, "fp8", precision=precision)


def test_unsupported_quantization_is_refused() -> None:
    """Only fp8 is implemented."""
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_grounding_dino(_weights(CFG), CFG, "nvfp4", precision="fp16")


def test_outlier_projections_become_none() -> None:
    """A scale above 20x the median of its kind is None, the others are kept."""
    scales = {f"model.decoder.layers.{i}.fc2": 0.01 for i in range(6)}
    scales.update({f"model.decoder.layers.{i}.fc1": 0.02 for i in range(6)})
    scales["model.decoder.layers.3.fc2"] = 0.5
    table = split_outlier_scales(scales)
    assert table["model.decoder.layers.3.fc2"] is None
    assert table["model.decoder.layers.2.fc2"] == 0.01
    assert table["model.decoder.layers.3.fc1"] == 0.02


def test_outlier_kind_ignores_layer_and_block_index() -> None:
    """Blocks of every Swin stage and every BERT layer count as one kind."""
    kind = quantization._kind
    stage = f"{quantization.SWIN_PREFIX}.encoder.layers.{{}}.blocks.{{}}.output.dense"
    assert kind(stage.format(0, 1)) == kind(stage.format(3, 0))
    assert kind("model.text_backbone.encoder.layer.4.output.dense") == kind(
        "model.text_backbone.encoder.layer.9.output.dense"
    )
    assert kind("bbox_embed.0.layers.0") != kind("bbox_embed.0.layers.1")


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
        image_height=800,
        image_width=800,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="image_text_to_boxes",
        model_dir=str(model_dir),
        precision="fp16",
        max_sequence_length=None,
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


@pytest.fixture
def stub_model_dir(tmp_path: Path) -> Path:
    """A model directory with the tensors ``build`` reads first, not a runnable model."""
    config = {
        "model_type": "grounding-dino",
        "two_stage": True,
        "embedding_init_target": True,
        "backbone_config": {"model_type": "swin"},
        "text_config": {},
        "max_text_len": 256,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    prefix = quantization.SWIN_PREFIX
    one = np.ones((4, 4), np.float32)
    tensors = {
        f"{prefix}.embeddings.patch_embeddings.projection.weight": np.ones(
            (96, 3, 4, 4), np.float32
        ),
        "model.text_backbone.embeddings.word_embeddings.weight": one,
        "model.text_projection.weight": one,
        "model.level_embed": one,
        "model.query_position_embeddings.weight": one,
        "bbox_embed.0.layers.0.weight": one,
        f"{quantization.TEXT_PREFIX}.encoder.layer.0.attention.self.query.weight": one,
        "model.encoder.layers.0.fusion_layer.attn.vision_proj.weight": one,
        "model.decoder.layers.0.fc1.weight": one,
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path


def test_build_refuses_an_unknown_model_config(stub_model_dir) -> None:
    """The committed table has no entry for this model, so the FP8 build raises."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_module.build(_request(stub_model_dir), _Writer())


def test_build_refuses_fp8_on_the_fp32_engine(stub_model_dir) -> None:
    """FP8 is fp16-only; the fp32 engine is not quantized."""
    with pytest.raises((ValueError, NotImplementedError), match="fp16|calibrated"):
        model_module.build(_request(stub_model_dir, precision="fp32"), _Writer())


def test_build_refuses_other_quantization(stub_model_dir) -> None:
    """A quantization other than fp8 or none is rejected."""
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(stub_model_dir, quantization="nvfp4"), _Writer())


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


def test_prompt_has_present_and_one_absent_category() -> None:
    """The prompt lists the largest present categories once each and one absent category."""
    names = ["dog", "cat", "zebra", "tv", "car", "bus", "bed", "cup"]
    prompt = calibrate_fp8_scales.build_prompt(
        ["dog", "cat", "dog", "car", "bus", "bed", "cup"], [9, 8, 7, 1, 2, 3, 4], names, seed=3
    )
    phrases = [p.strip() for p in prompt.split(".") if p.strip()]
    assert prompt.endswith(".") and len(phrases) == len(set(phrases)) == 6
    assert phrases.count("zebra") + phrases.count("tv") == 1
    assert "car" not in phrases  # the sixth largest is cut at five
    assert calibrate_fp8_scales.build_prompt(["dog"], [1], names, seed=3) == (
        calibrate_fp8_scales.build_prompt(["dog"], [1], names, seed=3)
    )


def test_load_images_resizes_to_the_engine_size(tmp_path: Path) -> None:
    """Images come back square at the engine size with their own prompt."""
    from PIL import Image

    Image.new("RGB", (64, 40)).save(tmp_path / "img_0000.jpg")
    Image.new("RGB", (30, 50)).save(tmp_path / "img_0001.jpg")
    (tmp_path / "prompts.txt").write_text("cat. dog.\nbus.\n", encoding="utf-8")
    pictures, texts = calibrate_fp8_scales.load_images(tmp_path, 0, 5, 32)
    assert [p.size for p in pictures] == [(32, 32), (32, 32)]
    assert texts == ["cat. dog.", "bus."]


def test_calibration_cli_has_fetch_and_calibrate(monkeypatch, tmp_path: Path) -> None:
    """The command line dispatches to fetch and to calibrate with its arguments."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_images", lambda out, n: seen.update(f=(out, n))
    )
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda m, i, n, s: seen.update(c=(m, i, n, s))
    )
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path), "--count", "10"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", "m", "--images", "i", "--calib-images", "5"]
    )
    calibrate_fp8_scales.main()
    assert seen["f"] == (tmp_path, 10)
    assert seen["c"] == (Path("m"), Path("i"), 5, 800)


# --- engine -------------------------------------------------------------------------------


def _context(name: str, in_features: int, out_features: int, input_scale: float):
    weight = np.random.default_rng(0).standard_normal((out_features, in_features)).astype("f")
    packed, scale = quantize_fp8_weight(weight)
    entry = quantization._LayerScales(
        input_scale, quantization._FP8Weight(packed, scale, out_features, in_features)
    )
    return GroundingDinoQuantContext(scales={name: entry}), packed, scale


@pytest.mark.gpu
@pytest.mark.trt
def test_dequantize_layers_output_fp16() -> None:
    """Both Dequantize layers of a projection output fp16, and no Cast is added."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (1, 8, 64))
    ctx, _, _ = _context("m", 64, 32, 0.1)
    out = graph.add_linear(
        network, activation, None, np.zeros(32, np.float32), np.float16, quant=ctx, module="m"
    )
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    assert trt.LayerType.CAST not in [layer.type for layer in layers]
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 2
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out.dtype == trt.float16


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_sharing_an_input_share_one_quantize() -> None:
    """q, k and v of one input add one Quantize/Dequantize pair, not three."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (1, 8, 64))
    ctx, _, _ = _context("a", 64, 32, 0.1)
    other, _, _ = _context("b", 64, 32, 0.1)
    ctx.scales["b"] = other.scales["b"]
    for module in ("a", "b"):
        graph.add_linear(network, activation, None, None, np.float16, quant=ctx, module=module)
    kinds = [network.get_layer(i).type for i in range(network.num_layers)]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1
    assert kinds.count(trt.LayerType.DEQUANTIZE) == 3  # one input, two weights


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_linear_matches_the_dequantized_reference() -> None:
    """The FP8 engine of one projection agrees with numpy on the quantized weight and input."""
    import torch

    ctx, packed, scale = _context("m", 64, 32, 0.1)
    bias = np.linspace(-1, 1, 32).astype(np.float32)
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float16, (1, 8, 64))
    out = graph.add_linear(network, activation, None, bias, np.float16, quant=ctx, module="m")
    out.name = "y"
    network.mark_output(out)
    config = builder.create_builder_config()
    quantization.configure_fp8_build(config, ctx)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = torch.randn(1, 8, 64, device="cuda", dtype=torch.float16)
    y = torch.zeros(1, 8, 32, device="cuda", dtype=torch.float16)
    context.set_tensor_address("x", x.data_ptr())
    context.set_tensor_address("y", y.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    w = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    quantized_x = (
        np.clip(x.float().cpu().numpy() / 0.1, -448, 448)
        .astype(ml_dtypes.float8_e4m3fn)
        .astype("f")
        * 0.1
    )
    expected = quantized_x @ w.T + bias
    assert np.abs(y.float().cpu().numpy() - expected).max() < 0.05 * np.abs(expected).max()
