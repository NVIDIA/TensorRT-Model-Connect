# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VideoMAE FP8 quantization: weight scaling, projection coverage, calibration tool, FP8 engine."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.videomae import calibrate_fp8_scales, model  # noqa: E402
from families.videomae import config as config_module  # noqa: E402
from families.videomae import quantization as quantization_module  # noqa: E402
from families.videomae.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

# The resolved geometry of MCG-NJU/videomae-base that the FP8 path reads.
_CFG = {
    "encoder": {"width": 768, "layers": 12, "intermediate": 3072},
    "decoder": {"width": 384, "layers": 4, "intermediate": 1536},
    "num_frames": 16,
    "image_size": 224,
}


def _tensors(cfg: dict = _CFG) -> dict[str, np.ndarray]:
    """One small weight per quantizable projection (shapes do not matter for the context)."""
    return {f"{name}.weight": np.ones((4, 4), np.float32) for name in projections(cfg)}


@pytest.fixture
def scales(monkeypatch):
    """Activation scales for every projection, in place of the committed table."""
    table = {name: 0.05 for name in projections(_CFG)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


def test_fp8_weight_scale_is_amax_over_448() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """A zero or near-zero weight gets the floor scale, never 0 (which would make 0/0 = NaN)."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()
        assert np.abs(restored - weight).max() <= 1e-7


def test_fp8_weight_rejects_non_finite() -> None:
    weight = np.ones((4, 4), np.float32)
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_encoder_and_decoder_projections_are_quantized(scales) -> None:
    """Six projections in each of the 12 encoder and 4 decoder layers, nothing else."""
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert len(ctx.input_scales) == (12 + 4) * len(LAYER_PROJECTIONS)
    assert ctx.has_fp8_weights
    assert ctx.should_quantize("videomae.encoder.layer.0.attention.attention.key")
    assert ctx.should_quantize("decoder.decoder_layers.3.output.dense")
    assert not ctx.should_quantize("encoder_to_decoder")
    assert not ctx.should_quantize("decoder.head")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["decoder.decoder_layers.1.output.dense"] = None
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert not ctx.should_quantize("decoder.decoder_layers.1.output.dense")
    assert ctx.should_quantize("decoder.decoder_layers.1.attention.output.dense")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales["videomae.encoder.layer.0.attention.attention.value"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales["decoder.decoder_layers.4.output.dense"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_tensors(), _CFG, "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["videomae.encoder.layer.0.intermediate.dense"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    tensors = _tensors()
    tensors["decoder.decoder_layers.0.output.dense.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(tensors, _CFG, "fp8")


def test_unsupported_format_is_rejected(scales) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_tensors(), _CFG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    other = {**_CFG, "num_frames": 8}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(other), other, "fp8")


def test_scale_key_comes_from_the_resolved_config() -> None:
    assert scale_key(_CFG) == "videomae-e768x12-i3072-d384x4-i1536-f16-s224"


def test_committed_scales_cover_every_projection() -> None:
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"videomae-e(\d+)x(\d+)-i(\d+)-d(\d+)x(\d+)-i(\d+)-f(\d+)-s(\d+)", key)
        assert match, key
        encoder_layers, decoder_layers = int(match.group(2)), int(match.group(5))
        assert len(values) == (encoder_layers + decoder_layers) * len(LAYER_PROJECTIONS), key
        for stem in LAYER_PROJECTIONS:
            for layer in range(encoder_layers):
                assert f"videomae.encoder.layer.{layer}.{stem}" in values, (key, layer, stem)
            for layer in range(decoder_layers):
                assert f"decoder.decoder_layers.{layer}.{stem}" in values, (key, layer, stem)
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    assert name("videomae.encoder.layer.3.output.dense") == "videomae.encoder.layer.3.output.dense"
    assert name("decoder.decoder_layers.0.attention.attention.query") is not None
    assert name("decoder.decoder_layers.0.attention.output.dense") is not None
    assert name("videomae.embeddings.patch_embeddings.projection") is None
    assert name("encoder_to_decoder") is None
    assert name("decoder.head") is None


def test_calibration_tool_marks_outliers_per_stack_and_kind() -> None:
    table = {name: 0.01 for name in projections(_CFG)}
    table["decoder.decoder_layers.2.output.dense"] = 0.5
    table["decoder.decoder_layers.2.attention.output.dense"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["decoder.decoder_layers.2.output.dense"] is None
    assert marked["decoder.decoder_layers.2.attention.output.dense"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_tube_mask_is_the_pretraining_mask() -> None:
    mask = calibrate_fp8_scales.tube_mask(196, 8, seed=3)
    assert mask.shape == (196 * 8,)
    plane = mask[:196]
    assert int(plane.sum()) == int(0.9 * 196)
    assert all(np.array_equal(plane, mask[t * 196 : (t + 1) * 196]) for t in range(8))


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--videos", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, tmp_path, 128)]


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="videomae",
        task="masked_video_text_to_video",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="supports quantization fp8"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_fp8_engine_tracks_transformers_float32(tmp_path, precision) -> None:
    """A tiny FP8 engine with scales measured on its own input follows the float32 reference."""
    import torch

    from .test_model import _run_plan, _selections, _tiny_checkpoint

    reference = _tiny_checkpoint(tmp_path, use_mean_pooling=False, seed=7)
    cfg = config_module.resolve(tmp_path)
    weights = model._open_checkpoint(tmp_path, cfg)
    rng = np.random.default_rng(11)
    pixel_values = rng.standard_normal((1, 4, 3, 32, 32)).astype(np.float32)
    selections = _selections(cfg["tubes"], rng)
    # Calibrate on the same splits: max |input| / 448 of every projection. The reference applies
    # query, key and value functionally, so their shared input is read at the attention module.
    amax: dict[str, float] = {}

    def hook(names):
        def record(_module, args):
            for name in names:
                amax[name] = max(amax.get(name, 0.0), float(args[0].abs().max()))

        return record

    wanted = set(projections(cfg))
    handles = []
    for module_name, module in reference.named_modules():
        if module_name.endswith("attention.attention"):
            names = [f"{module_name}.{kind}" for kind in ("query", "key", "value")]
        else:
            names = [module_name]
        names = [name for name in names if name in wanted]
        if names:
            handles.append(module.register_forward_pre_hook(hook(names)))
    with torch.no_grad():
        expected = {
            name: reference(
                torch.from_numpy(pixel_values), bool_masked_pos=torch.from_numpy(masked)[None]
            ).logits.numpy()
            for name, masked in selections.items()
        }
    for handle in handles:
        handle.remove()
    assert set(amax) == set(projections(cfg))
    ctx = quantization_module.VideoMAEQuantContext({k: v / 448.0 for k, v in amax.items()})
    plan = model.build_engine(weights, cfg, precision=precision, quant_ctx=ctx)
    for name, masked in selections.items():
        actual = _run_plan(
            plan,
            {
                "pixel_values": pixel_values,
                "visible_index": np.flatnonzero(~masked).astype(np.int32),
                "masked_index": np.flatnonzero(masked).astype(np.int32),
            },
        )
        assert np.isfinite(actual).all(), name
        reference_logits = expected[name]
        cosine = float(
            np.dot(actual.ravel(), reference_logits.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(reference_logits))
        )
        assert cosine > 0.95, (name, cosine)
