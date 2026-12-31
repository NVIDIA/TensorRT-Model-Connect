# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PE-AV FP8: weight scaling, scale table coverage, calibration tool, tiny engines."""

import json
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.pe_audio_video import calibrate_fp8_scales, quantization
from families.pe_audio_video.model import build
from families.pe_audio_video.quantization import (
    ACTIVATION_SCALES_FILENAME,
    WEIGHT_SCALE_FLOOR,
    projections,
    quantize,
    quantize_fp8_weight,
    scale_key,
)
from tools.variant_coverage import covers_variant


def config(audio=28, video=4, fusion=6, depth=None, architecture="vit_pe_core_large_patch14_336"):
    """The parts of a PE-AV model config that the FP8 recipe reads."""
    vision = dict(architecture=architecture, model_args={} if depth is None else dict(depth=depth))
    return dict(
        audio_video_config=dict(
            hidden_size=1792,
            intermediate_size=4800,
            num_hidden_layers=fusion,
            audio_config=dict(num_hidden_layers=audio),
            video_config=dict(num_hidden_layers=video, vision_config=vision),
        )
    )


LARGE = config()


def test_weight_scale_is_amax_over_448():
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.array([[np.nan]], np.float32))


def test_weight_scale_has_a_floor():
    packed, scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()


def test_recipe_covers_the_media_engines_only():
    names = projections(LARGE)
    assert len(names) == 28 * 7 + 24 * 4 + 4 * 7 + 6 * 7
    assert not any(name.startswith("text_model.") for name in names)
    assert "video_model.video_encoder.embedder.vision_model.timm_model.blocks.23.mlp.fc2" in names
    assert "audio_video_encoder.layers.5.mlp.down_proj" in names
    assert len(projections(config(depth=2))) == 28 * 7 + 2 * 4 + 4 * 7 + 6 * 7
    with pytest.raises(NotImplementedError, match="no recipe"):
        projections(config(architecture="vit_base_patch16_224"))


def test_scale_table_covers_the_published_config():
    path = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert list(table) == [scale_key(LARGE)]
    scales = table[scale_key(LARGE)]
    assert sorted(scales) == sorted(projections(LARGE))
    assert all(value is None or 2.0**-14 <= value < 64 for value in scales.values())
    marked = calibrate_fp8_scales.mark_outliers({k: v for k, v in scales.items() if v})
    assert all(value is not None for value in marked.values())


def test_unknown_config_is_an_error():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.load_activation_scales(config(audio=12))


def _tiny(monkeypatch, scales):
    small = config(audio=1, video=1, fusion=1, depth=1)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: scales)
    generator = np.random.default_rng(0)
    weights = {}
    for name in projections(small):
        weights[name + ".weight"] = generator.normal(0, 0.05, (32, 32)).astype(np.float32)
    return small, weights


def test_quantize_every_projection_and_skip_outliers(monkeypatch):
    names = projections(config(audio=1, video=1, fusion=1, depth=1))
    scales = {name: 0.01 for name in names}
    scales[names[-1]] = None
    small, weights = _tiny(monkeypatch, scales)
    context = quantize(weights, small)
    assert sorted(context.projections) == sorted(set(names) - {names[-1]})
    entry = context.projections[names[0]]
    assert entry.input_scale == 0.01 and entry.packed.shape == (32, 32)
    audio = context.strip("audio_model.")
    assert len(audio.projections) == 7
    assert all(name.startswith("audio_encoder.layers.0.") for name in audio.projections)


def test_quantize_rejects_mismatched_tables_and_quantized_checkpoints(monkeypatch):
    names = projections(config(audio=1, video=1, fusion=1, depth=1))
    small, weights = _tiny(monkeypatch, {name: 0.01 for name in names[1:]})
    with pytest.raises(ValueError, match="does not match"):
        quantize(weights, small)
    small, weights = _tiny(monkeypatch, {name: 0.01 for name in names})
    weights[names[0] + ".input_scale"] = np.float32(1)
    with pytest.raises(ValueError, match="already quantized"):
        quantize(weights, small)
    small, weights = _tiny(monkeypatch, {name: 1e-6 for name in names})
    with pytest.raises(ValueError, match="normal FP16"):
        quantize(weights, small)


def test_fp8_needs_fp16(tmp_path):
    def request(precision, quantization):
        return BuildRequest(
            tmp_path,
            tmp_path / "test.bundle",
            "pe_audio_video",
            "audio_video_text_embedding",
            precision,
            quantization=quantization,
        )

    with pytest.raises(NotImplementedError, match="needs precision fp16"):
        build(request("fp32", "fp8"), None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        build(request("fp16", "nvfp4"), None)


def test_calibration_tool_names_outliers_and_clips():
    name = calibrate_fp8_scales.projection_name
    assert name("audio_video_encoder.embedder.audio_encoder.layers.3.mlp.down_proj") == (
        "audio_model.audio_encoder.layers.3.mlp.down_proj"
    )
    assert name("audio_video_encoder.embedder.video_encoder.layers.1.self_attn.q_proj") == (
        "video_model.video_encoder.layers.1.self_attn.q_proj"
    )
    assert name("audio_video_encoder.layers.0.self_attn.o_proj") == (
        "audio_video_encoder.layers.0.self_attn.o_proj"
    )
    assert name("audio_model.audio_encoder.layers.3.mlp") is None
    assert name("text_model.layers.3.mlp.Wo") is None
    scales = {f"audio_model.audio_encoder.layers.{i}.mlp.down_proj": 1.0 for i in range(5)}
    scales["audio_model.audio_encoder.layers.4.mlp.down_proj"] = 30.0
    scales["audio_video_encoder.layers.0.mlp.down_proj"] = 30.0
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["audio_model.audio_encoder.layers.4.mlp.down_proj"] is None
    assert marked["audio_model.audio_encoder.layers.0.mlp.down_proj"] == 1.0
    assert marked["audio_video_encoder.layers.0.mlp.down_proj"] == 30.0
    short = calibrate_fp8_scales.clip(np.ones(10, np.float32))
    assert short.shape == (96000,) and short[:10].sum() == 10 and not short[10:].any()


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engines(monkeypatch):
    """Tiny FP16 + FP8 media engines run FP8 kernels and stay close to the PyTorch model."""
    import tensorrt as trt
    import torch
    from families.pe_audio_video.model import compile_engine
    from families.pe_audio_video.tests.math_check import tiny_model
    from families.pe_audio_video.tests.test_precision import cosine, run_engine

    c, model, weights = tiny_model()
    tiny = c.to_dict()
    model = model.cuda()
    amax = {}
    hooks = [
        module.register_forward_pre_hook(
            lambda _m, args, key=key: amax.__setitem__(
                key, max(amax.get(key, 0.0), float(args[0].abs().max()))
            )
        )
        for module_name, module in model.named_modules()
        if (key := calibrate_fp8_scales.projection_name(module_name))
    ]
    torch.manual_seed(11)
    pixels = torch.randn(2, 3, 28, 28, device="cuda")
    audio = torch.randn(1, 1, 320, device="cuda") * 0.2
    with torch.inference_mode():
        audio_hidden = model.audio_model.audio_encoder(audio).last_hidden_state
        logits = model.video_model.video_encoder.embedder.vision_model(pixels).logits
        video = model.video_model.video_encoder(pixel_values_videos=pixels[None])
        fused = model.audio_video_encoder(input_values=audio, pixel_values_videos=pixels[None])
        expected = {
            "audio": audio_hidden,
            "vision": logits,
            "video": video.last_hidden_state,
            "fusion": model.audio_video_head(fused.pooler_output),
        }
    for hook in hooks:
        hook.remove()
    # The tiny random model has small activations; keep every scale a normal FP16 value.
    scales = {k: max(v / 448, 2.0**-14) for k, v in amax.items()}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _c: scales)
    quant = quantize(weights, tiny)
    assert len(quant.projections) == len(projections(tiny))
    cases = {
        "audio": (dict(input_values=audio.reshape(1, 1, 320, 1)), "audio_hidden"),
        "vision": (dict(pixel_values=pixels), "vision_logits"),
        "video": (dict(vision_logits=logits[None]), "video_hidden"),
        "fusion": (
            dict(audio_hidden=audio_hidden, video_hidden=video.last_hidden_state),
            "embedding",
        ),
    }
    for mode, (inputs, output) in cases.items():
        plan = compile_engine(
            weights, tiny, mode, samples=320, frames=2, capacity=16, precision="fp16", quant=quant
        )
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
        layers = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        assert "FP8" in layers.upper(), mode
        actual = run_engine(plan, inputs, output)
        wanted = expected[mode].cpu().numpy().reshape(actual.shape)
        assert np.isfinite(actual).all(), mode
        assert cosine(actual, wanted).min() > 0.99, mode
