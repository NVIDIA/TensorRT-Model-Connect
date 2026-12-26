# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C-RADIO FP8 quantization: weight scaling, scale table, calibration tool, engine build."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import checkpoint as ckpt  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from .test_precision import (  # noqa: E402
    GRID,
    LAYERS,
    PATCH,
    run_engine,
    tiny_weights,
    use_tiny_geometry,
)
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    BLOCK_PROJECTIONS,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

KEY = "tiny"


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and a scale table for every projection, at the tiny geometry."""
    use_tiny_geometry(monkeypatch)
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
    """Four projections per block are FP8; nothing else is."""
    weights, _ = tiny
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert len(ctx.input_scales) == LAYERS * len(BLOCK_PROJECTIONS) == len(projections(LAYERS))
    assert ctx.has_fp8_weights
    weight = weights["model.blocks.1.mlp.fc1.weight"]
    assert ctx.matmul("model.blocks.1.mlp.fc1", weight) is not None
    assert ctx.matmul("model.patch_generator.embedder", weight) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection is built unquantized."""
    weights, scales = tiny
    scales["model.blocks.1.mlp.fc2"] = None
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert ctx.matmul("model.blocks.1.mlp.fc2", weights["model.blocks.1.mlp.fc2.weight"]) is None
    assert ctx.matmul("model.blocks.0.mlp.fc2", weights["model.blocks.0.mlp.fc2.weight"])


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["model.blocks.0.attn.qkv"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["model.blocks.7.mlp.fc1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["model.blocks.0.mlp.fc1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["model.blocks.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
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
        make_quant_context(tiny_weights(), scale_key(64, LAYERS, 256, 4, 64), LAYERS, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    """The released model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    released = scale_key(ckpt.HIDDEN, ckpt.LAYERS, ckpt.MLP_WIDTH, ckpt.HEADS, ckpt.IMAGE_SIZE)
    assert released == "radio-h1280-l32-i5120-n16-s432"
    assert released in table
    for key, scales in table.items():
        match = re.fullmatch(r"radio-h(\d+)-l(\d+)-i(\d+)-n(\d+)-s(\d+)", key)
        assert match, key
        assert list(scales) == projections(int(match.group(2))), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.75 * len(scales), f"{key}: too many projections left unquantized"
    kept = quantization_module.UNQUANTIZED_BLOCKS[released]
    assert kept == (0, 27, 28, 29, 30, 31)
    for name, value in table[released].items():
        assert (value is None) == (int(name.split(".")[2]) in kept), name


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only block projections of the PyTorch model are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name("radio_model.model.blocks.3.mlp.fc1") == "model.blocks.3.mlp.fc1"
    assert name("radio_model.model.blocks.0.attn.qkv") == "model.blocks.0.attn.qkv"
    assert name("radio_model.model.blocks.31.attn.proj") == "model.blocks.31.attn.proj"
    assert name("radio_model.model.blocks.0.attn") is None
    assert name("radio_model.model.blocks.0.mlp.norm") is None
    assert name("radio_model.model.patch_generator.embedder") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other blocks becomes None."""
    scales = {name: 0.01 for name in projections(5)}
    scales["model.blocks.4.mlp.fc2"] = 0.5
    scales["model.blocks.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["model.blocks.4.mlp.fc2"] is None
    assert marked["model.blocks.4.mlp.fc1"] == 0.15
    assert marked["model.blocks.0.mlp.fc2"] == 0.01
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_leaves_the_listed_blocks_unquantized() -> None:
    """Every projection of a listed block becomes None; other entries keep their scale."""
    scales = {name: 0.01 for name in projections(4)}
    scales["model.blocks.2.mlp.fc1"] = None
    dropped = calibrate_fp8_scales.drop_blocks(scales, (0, 3))
    assert [name for name, value in dropped.items() if value is None] == [
        *(f"model.blocks.0.{stem}" for stem in BLOCK_PROJECTIONS),
        "model.blocks.2.mlp.fc1",
        *(f"model.blocks.3.{stem}" for stem in BLOCK_PROJECTIONS),
    ]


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


def test_calibration_images_are_engine_inputs(tmp_path: Path) -> None:
    """Shortest edge to 432, centre crop, HWC float32 RGB in [0, 1]."""
    from PIL import Image

    path = tmp_path / "wide.png"
    Image.new("RGB", (900, 600), (255, 0, 51)).save(path)
    pixels = calibrate_fp8_scales.load_pixels(path, 432)
    assert pixels.shape == (432, 432, 3) and pixels.dtype == np.float32
    np.testing.assert_allclose(pixels[216, 216], [1.0, 0.0, 0.2], atol=1e-6)


def _request(**overrides):
    fields = {
        "dynamic_kv_cache": False,
        "task": "image_to_token_and_pooled_features",
        "precision": "fp16",
        "backend": "trt",
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "quantization": "fp8",
        "fp32_layers": None,
        "mtp_seq_len": None,
        "graph_transform": None,
        "max_sequence_length": None,
        "video_num_frames": None,
        "image_height": None,
        "image_width": None,
        "model_dir": "/nonexistent",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_build_requires_fp16_for_fp8() -> None:
    """The FP8 scales and measurements are for the fp16 graph."""
    with pytest.raises(ValueError, match="fp16 only"):
        model.build(_request(precision="fp32"), None)


def test_build_refuses_other_quantization_formats() -> None:
    """Only fp8 is accepted."""
    with pytest.raises(ValueError, match="Unsupported"):
        model.build(_request(quantization="nvfp4"), None)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engine_tracks_float32(tiny) -> None:
    """The FP8 engine builds, keeps float32 I/O and tracks the float32 engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    pixels = torch.rand(1, 3, GRID * PATCH, GRID * PATCH, device="cuda")
    reference = run_engine(
        model.build_engine(weights, verbose=False, precision="fp32"), torch, pixels
    )
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    fp8 = model.build_engine(weights, verbose=False, precision="fp16", quant=ctx)
    actual = run_engine(fp8, torch, pixels)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.9, cosine
