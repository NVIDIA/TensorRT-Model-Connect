# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""X-CLIP FP8 quantization: weight scaling, projection coverage, calibration tool, FP8 linear."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales  # noqa: E402
from .. import config as c  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..graph import Graph  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate_x_clip,
    projections,
    quantize_fp8_weight,
    scale_key,
)

VISION = "vision_model.encoder.layers"
TEXT = "text_model.encoder.layers"


def _config() -> dict:
    return json.loads(json.dumps(c.MODEL_CONFIG))


def _weights(cfg: dict, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights for every quantizable projection at the checkpoint's shapes."""
    rng = np.random.default_rng(seed)
    weights = {}
    for tower, prefix in (("vision_config", VISION), ("text_config", TEXT)):
        width = cfg[tower]["hidden_size"]
        inner = cfg[tower]["intermediate_size"]
        shapes = {
            "self_attn.q_proj": (width, width),
            "self_attn.k_proj": (width, width),
            "self_attn.v_proj": (width, width),
            "self_attn.out_proj": (width, width),
            "mlp.fc1": (inner, width),
            "mlp.fc2": (width, inner),
        }
        for layer in range(cfg[tower]["num_hidden_layers"]):
            for stem, shape in shapes.items():
                weights[f"{prefix}.{layer}.{stem}.weight"] = rng.normal(0, 0.02, shape).astype(
                    np.float32
                )
    return weights


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture(scope="module")
def weights():
    return _weights(_config())


@pytest.fixture
def tiny(weights, monkeypatch):
    """Weights, the config, and activation scales for every projection."""
    cfg = _config()
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return dict(weights), cfg


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """An all-zero or nearly zero weight gets the floor scale and finite bytes, never NaN."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-30, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        assert np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).all()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.full((2, 2), np.nan, np.float32))


def test_both_encoders_are_quantized_and_the_rest_is_not(tiny) -> None:
    """The six projections of every image and text layer; message, MIT and prompt stay."""
    weights, cfg = tiny
    ctx = calibrate_x_clip(weights, cfg, "fp8")
    assert len(ctx.scales) == 2 * c.LAYERS * len(LAYER_PROJECTIONS)
    assert ctx.scales[f"{VISION}.3.mlp.fc1"].weight.packed.shape == (4 * c.VISION, c.VISION)
    for name in (
        f"{VISION}.0.message_fc",
        f"{VISION}.0.message_attn.q_proj",
        "mit.encoder.layers.0.mlp.fc1",
        "prompts_generator.decoder.0.mlp.0",
        "visual_projection",
        "text_projection",
    ):
        assert not ctx.should_quantize(name)
    assert ctx.has_fp8_weights


def test_null_scale_keeps_an_outlier_projection_unquantized(weights, monkeypatch) -> None:
    """A projection stored as null (an outlier) stays in the work precision."""
    cfg = _config()
    scales = _all_scales(cfg)
    scales[f"{TEXT}.0.mlp.fc2"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    ctx = calibrate_x_clip(weights, cfg, "fp8")
    assert ctx.matmul(f"{TEXT}.0.mlp.fc2") is None
    assert ctx.should_quantize(f"{TEXT}.0.mlp.fc1")


def test_missing_or_stale_scales_raise_and_name_the_tool(weights, monkeypatch) -> None:
    """A projection with no entry, or an entry with no projection, is an error."""
    cfg = _config()
    scales = _all_scales(cfg)
    del scales[f"{TEXT}.1.self_attn.k_proj"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_x_clip(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[f"{VISION}.12.mlp.fc1"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_x_clip(weights, cfg, "fp8")


def test_invalid_scales_raise(weights, monkeypatch) -> None:
    """Non-positive or non-finite scales, and fp16-unsafe tiny scales, are rejected."""
    cfg = _config()
    name = f"{VISION}.0.mlp.fc1"
    for bad in (0.0, float("nan")):
        scales = _all_scales(cfg)
        scales[name] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match="finite and positive"):
            calibrate_x_clip(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[name] = 1e-6
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="fp16"):
        calibrate_x_clip(weights, cfg, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, cfg = tiny
    weights[f"{VISION}.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_x_clip(weights, cfg, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_x_clip(weights, cfg, "nvfp4")


def test_unknown_model_config_is_reported(weights) -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    cfg = _config()
    cfg["vision_config"]["num_frames"] = 8
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_x_clip(weights, cfg, "fp8")


def test_scale_key_comes_from_the_config() -> None:
    """The key names both towers, the patch, the image size and the frame count."""
    assert scale_key(_config()) == "x_clip-v768x12m3072p16i224f32-t512x12m2048w77"


def test_committed_scales_cover_every_projection() -> None:
    """The committed table has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert scale_key(_config()) in table
    for key, scales in table.items():
        match = re.fullmatch(
            r"x_clip-v(\d+)x(\d+)m(\d+)p(\d+)i(\d+)f(\d+)-t(\d+)x(\d+)m(\d+)w(\d+)", key
        )
        assert match, key
        cfg = {
            "vision_config": {"num_hidden_layers": int(match.group(2))},
            "text_config": {"num_hidden_layers": int(match.group(8))},
        }
        assert sorted(scales) == sorted(projections(cfg)), key
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key
        assert any(v is not None for v in scales.values()), key


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only the encoder projections are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name(f"{VISION}.3.mlp.fc1") == f"{VISION}.3.mlp.fc1"
    assert name(f"{TEXT}.0.self_attn.out_proj") is not None
    assert name(f"{VISION}.0.message_attn.q_proj") is None
    assert name(f"{VISION}.0.message_fc") is None
    assert name("mit.encoder.layers.0.mlp.fc1") is None
    assert name("prompts_generator.decoder.0.cross_attn.q_proj") is None


def test_calibration_tool_builds_pan_clips() -> None:
    """A pan clip is 32 frames of 224 x 224 that move one pixel per frame."""
    from PIL import Image

    picture = Image.fromarray(
        np.arange(300 * 400 * 3, dtype=np.uint32).reshape(300, 400, 3).astype(np.uint8)
    )
    clip = calibrate_fp8_scales.pan_clip(picture)
    assert clip.shape == (32, 224, 224, 3) and clip.dtype == np.uint8
    assert np.array_equal(clip[1][:-1, :-1], clip[0][1:, 1:])
    pixels = calibrate_fp8_scales.clip_pixels(clip)
    assert tuple(pixels.shape) == (1, 32, 3, 224, 224)


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv", ["calibrate", "fetch", "--out", str(tmp_path / "images"), "--count", "10"]
    )
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path / "images", 10), (tmp_path, tmp_path, 128, 8)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_fp8_linear_tracks_the_plain_linear(weights, monkeypatch, precision) -> None:
    """An FP8 projection on rank-3 rows builds, is finite and tracks the plain projection."""
    torch = pytest.importorskip("torch")
    cfg = _config()
    monkeypatch.setattr(
        quantization_module, "load_activation_scales", lambda _cfg: _all_scales(cfg, 4.0 / 448)
    )
    name = f"{VISION}.0.mlp.fc1"
    ctx = calibrate_x_clip(weights, cfg, "fp8", precision=precision)
    work = np.float16 if precision == "fp16" else np.float32
    work_trt = trt.float16 if precision == "fp16" else trt.float32
    rows = np.random.default_rng(2).normal(0, 1, (2, 5, c.VISION)).astype(np.float32)
    outputs = []
    for quant in (None, ctx):
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        bias = {f"{name}.bias": np.zeros(4 * c.VISION, np.float32)}
        graph = Graph(network, dict(weights, **bias), work, quant)
        source = network.add_input("x", trt.float32, rows.shape)
        out = graph.cast(graph.linear(graph.cast(source, work_trt), name), trt.float32)
        out.name = "y"
        network.mark_output(out)
        config = builder.create_builder_config()
        plan = builder.build_serialized_network(network, config)
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        x = torch.from_numpy(rows).cuda()
        y = torch.empty((2, 5, 4 * c.VISION), device="cuda")
        context.set_tensor_address("x", x.data_ptr())
        context.set_tensor_address("y", y.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(y.reshape(-1))
    assert torch.isfinite(outputs[1]).all()
    assert torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item() > 0.99
