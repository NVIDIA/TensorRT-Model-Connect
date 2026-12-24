# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TIPSv2 FP8 quantization: weight scaling, scale table, calibration tool, engine build."""

from __future__ import annotations

import json
from pathlib import Path
import re

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.tipsv2 import calibrate_fp8_scales, model  # noqa: E402
from families.tipsv2 import quantization as quantization_module  # noqa: E402
from families.tipsv2.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    BLOCK_PROJECTIONS,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

KEY = "tiny"
# A tiny TIPSv2 vision tower: 64 wide, 4 heads, 2 blocks, a 4 x 4 patch grid.
VISION = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_layers": 2,
    "num_heads": 4,
    "head_dim": 16,
    "patch_size": 8,
    "grid": 4,
    "image_size": 32,
    "num_positions": 17,
    "num_register_tokens": 1,
    "eps": 1e-6,
}
LAYERS = VISION["num_layers"]
RELEASED = {
    "hidden_size": 1152,
    "num_layers": 27,
    "intermediate_size": 4304,
    "num_heads": 16,
    "image_size": 448,
}


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the vision engine reads, at the tiny geometry."""
    rng = np.random.default_rng(seed)
    width, inner, patch = VISION["hidden_size"], VISION["intermediate_size"], VISION["patch_size"]

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    prefix = "vision_encoder"
    weights = {
        f"{prefix}.cls_token": normal(1, 1, width, scale=0.5),
        f"{prefix}.register_tokens": normal(1, 1, width, scale=0.5),
        f"{prefix}.pos_embed": normal(1, VISION["num_positions"], width, scale=0.5),
        f"{prefix}.patch_embed.proj.weight": normal(width, 3, patch, patch),
        f"{prefix}.patch_embed.proj.bias": normal(width),
        f"{prefix}.norm.weight": np.ones(width, np.float32),
        f"{prefix}.norm.bias": normal(width),
    }
    for index in range(LAYERS):
        block = f"{prefix}.blocks.{index}."
        weights.update(
            {
                block + "attn.qkv.weight": normal(3 * width, width),
                block + "attn.qkv.bias": normal(3 * width),
                block + "attn.proj.weight": normal(width, width),
                block + "attn.proj.bias": normal(width),
                block + "mlp.fc1.weight": normal(inner, width),
                block + "mlp.fc1.bias": normal(inner),
                block + "mlp.fc2.weight": normal(width, inner),
                block + "mlp.fc2.bias": normal(width),
                block + "ls1.gamma": np.ones(width, np.float32),
                block + "ls2.gamma": np.ones(width, np.float32),
            }
        )
        for norm in ("norm1", "norm2"):
            weights[block + f"{norm}.weight"] = np.ones(width, np.float32)
            weights[block + f"{norm}.bias"] = normal(width)
    return weights


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and a scale table for every projection."""
    scales: dict[str, float | None] = {name: 0.05 for name in projections(LAYERS)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _key: scales)
    return tiny_weights(), scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """An all-zero weight gets the floor scale, not 0 (which would divide by zero)."""
    packed, scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == quantization_module.WEIGHT_SCALE_FLOOR
    assert not packed.any()


def test_every_projection_is_quantized(tiny) -> None:
    """Four projections per vision block are FP8; nothing else is."""
    weights, _ = tiny
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert len(ctx.input_scales) == LAYERS * len(BLOCK_PROJECTIONS) == len(projections(LAYERS))
    weight = weights["vision_encoder.blocks.1.mlp.fc1.weight"]
    assert ctx.matmul("vision_encoder.blocks.1.mlp.fc1", weight) is not None
    assert ctx.matmul("vision_encoder.patch_embed.proj", weight) is None
    assert ctx.matmul("text_encoder.transformer.resblocks.0.mlp.c_fc", weight) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection is built unquantized."""
    weights, scales = tiny
    name = "vision_encoder.blocks.1.mlp.fc2"
    scales[name] = None
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert ctx.matmul(name, weights[name + ".weight"]) is None
    other = "vision_encoder.blocks.0.mlp.fc2"
    assert ctx.matmul(other, weights[other + ".weight"]) is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["vision_encoder.blocks.0.attn.qkv"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["vision_encoder.blocks.7.mlp.fc1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["vision_encoder.blocks.0.mlp.fc1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["vision_encoder.blocks.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(weights, KEY, LAYERS, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(tiny_weights(), scale_key(VISION), LAYERS, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    """The released model config has a finite positive scale for every projection."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    released = scale_key(RELEASED)
    assert released == "tipsv2-h1152-l27-i4304-n16-s448"
    assert released in table
    for key, scales in table.items():
        match = re.fullmatch(r"tipsv2-h(\d+)-l(\d+)-i(\d+)-n(\d+)-s(\d+)", key)
        assert match, key
        assert list(scales) == projections(int(match.group(2))), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.75 * len(scales), f"{key}: too many projections left unquantized"
    assert all(value is not None for value in table[released].values())


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only vision block projections of the reference model are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name("vision_encoder.blocks.3.mlp.fc1") == "vision_encoder.blocks.3.mlp.fc1"
    assert name("vision_encoder.blocks.0.attn.qkv") == "vision_encoder.blocks.0.attn.qkv"
    assert name("vision_encoder.blocks.26.attn.proj") == "vision_encoder.blocks.26.attn.proj"
    assert name("vision_encoder.blocks.0.attn") is None
    assert name("vision_encoder.patch_embed.proj") is None
    assert name("text_encoder.transformer.resblocks.0.mlp.c_fc") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other blocks becomes None."""
    scales = {name: 0.01 for name in projections(5)}
    scales["vision_encoder.blocks.4.mlp.fc2"] = 0.5
    scales["vision_encoder.blocks.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["vision_encoder.blocks.4.mlp.fc2"] is None
    assert marked["vision_encoder.blocks.4.mlp.fc1"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_config_enables_the_vision_modules() -> None:
    """The entries that disable modules named like ``*vision*`` are removed, nothing else."""
    base = {"quant_cfg": {"*weight_quantizer": {"num_bits": 8}, "*vision*": {"enable": False}}}
    assert calibrate_fp8_scales.calibration_config(base)["quant_cfg"] == {
        "*weight_quantizer": {"num_bits": 8}
    }
    listed = {"quant_cfg": [{"quantizer_name": "*vision*", "enable": False}, {"a": 1}]}
    assert calibrate_fp8_scales.calibration_config(listed)["quant_cfg"] == [{"a": 1}]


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
    assert calls == [(tmp_path / "images", 10), (tmp_path, tmp_path, 512)]


def _run_vision(plan: bytes, torch, pixels):
    """The class embedding of ``plan`` for ``pixels``."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    for name in ("pixel_values", "image_embeds"):
        assert engine.get_tensor_dtype(name) == trt.float32, name
    context = engine.create_execution_context()
    output = torch.empty(tuple(engine.get_tensor_shape("image_embeds")), device="cuda")
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    context.set_tensor_address("image_embeds", output.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output.reshape(-1)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_vision_engine_tracks_float32(tiny) -> None:
    """The FP8 vision engine builds, keeps float32 I/O and tracks the float32 engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    cfg = {"vision": VISION}
    size = VISION["image_size"]
    pixels = torch.rand(1, 3, size, size, device="cuda")
    reference = _run_vision(model.build_vision_engine(weights, cfg, np.float32), torch, pixels)
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    fp8 = model.build_vision_engine(weights, cfg, np.float16, quant=ctx)
    actual = _run_vision(fp8, torch, pixels)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.9, cosine
