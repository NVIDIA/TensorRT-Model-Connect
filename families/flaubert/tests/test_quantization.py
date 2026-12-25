# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlauBERT FP8 quantization: weight scaling, projection coverage, calibration tool, engine."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..checkpoint import Config, weight_shapes  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    projections,
    quantize_flaubert,
    quantize_fp8_weight,
    scale_key,
)

CONFIG = Config(
    width=64, heads=4, layers=2, vocab=96, positions=16, epsilon=1e-12, pad_id=2, mask_id=5
)


def _tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights of a tiny model, keyed by checkpoint name."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in weight_shapes(CONFIG).items():
        if "layer_norm" in name and name.endswith(".weight"):
            weights[name] = (1.0 + rng.normal(0.0, 0.05, shape)).astype(np.float32)
        else:
            weights[name] = rng.normal(0.0, 0.08, shape).astype(np.float32)
    return weights


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and activation scales for every projection."""
    scales = {name: 0.02 for name in projections(CONFIG.layers)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _config: scales)
    return _tiny_weights(), scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_rejects_all_zero() -> None:
    """A weight with no positive amax has no scale."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_every_encoder_projection_is_quantized(tiny) -> None:
    """Six projections per layer get an FP8 weight of the checkpoint's shape; others do not."""
    weights, _ = tiny
    ctx = quantize_flaubert(weights, CONFIG, "fp8")
    assert len(ctx.scales) == CONFIG.layers * len(LAYER_PROJECTIONS)
    entry = ctx.scales["transformer.ffns.1.lin1"]
    assert entry.weight.packed.shape == (4 * CONFIG.width, CONFIG.width)
    assert ctx.has_fp8_weights
    assert ctx.matmul("transformer.attentions.0.out_lin") is not None
    for name in ("transformer.embeddings", "pred_layer.proj"):
        assert ctx.matmul(name) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection keeps the work precision."""
    weights, scales = tiny
    scales["transformer.ffns.1.lin2"] = None
    ctx = quantize_flaubert(weights, CONFIG, "fp8")
    assert ctx.matmul("transformer.ffns.1.lin2") is None
    assert ctx.matmul("transformer.ffns.0.lin2") is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["transformer.attentions.0.k_lin"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        quantize_flaubert(weights, CONFIG, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["transformer.ffns.7.lin1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        quantize_flaubert(weights, CONFIG, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["transformer.ffns.0.lin1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        quantize_flaubert(weights, CONFIG, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["transformer.ffns.0.lin1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantize_flaubert(weights, CONFIG, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantize_flaubert(weights, CONFIG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantize_flaubert({}, CONFIG, "fp8")


def test_scale_key_names_the_model_config() -> None:
    """The key names width, depth and vocabulary size."""
    assert scale_key(CONFIG) == "flaubert-h64-l2-v96"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert "flaubert-h768-l12-v67542" in table
    for key, scales in table.items():
        match = re.fullmatch(r"flaubert-h(\d+)-l(\d+)-v(\d+)", key)
        assert match, key
        assert set(scales) == set(projections(int(match.group(2)))), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.9 * len(scales), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only encoder projections are calibrated, with or without the ``transformer.`` prefix."""
    name = calibrate_fp8_scales.projection_name
    expected = "transformer.ffns.3.lin2"
    assert name("transformer.ffns.3.lin2") == expected
    assert name("ffns.3.lin2") == expected
    for group, stem in LAYER_PROJECTIONS:
        assert name(f"transformer.{group}.0.{stem}") == f"transformer.{group}.0.{stem}"
    assert name("transformer.attentions.0") is None
    assert name("pred_layer.proj") is None
    assert name("transformer.embeddings") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other layers becomes None."""
    scales = {name: 0.01 for name in projections(5)}
    scales["transformer.ffns.4.lin2"] = 0.5
    scales["transformer.ffns.4.lin1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["transformer.ffns.4.lin2"] is None
    assert marked["transformer.ffns.4.lin1"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cuts_long_texts_and_keeps_the_last_token() -> None:
    """Texts longer than the limit keep the first tokens and the closing token."""

    def tokenizer(text, add_special_tokens):
        assert add_special_tokens
        return {"input_ids": [0, 5, 6, 7, 8, 1]}

    assert calibrate_fp8_scales.encode(tokenizer, "x", 4) == [0, 5, 6, 1]
    assert calibrate_fp8_scales.encode(tokenizer, "x", 16) == [0, 5, 6, 7, 8, 1]


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_texts", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path / "t.json")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibrate",
            "calibrate",
            "--model-dir",
            str(tmp_path),
            "--texts",
            str(tmp_path / "t.json"),
        ],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path / "t.json", 384, 128), (tmp_path, tmp_path / "t.json", 512)]


def _run(plan, ids):
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    length = CONFIG.positions
    tokens = torch.full((length,), CONFIG.pad_id, device="cuda", dtype=torch.int32)
    tokens[: len(ids)] = torch.tensor(ids, dtype=torch.int32)
    mask = (torch.arange(length, device="cuda") < len(ids)).int()
    logits = torch.empty(length, CONFIG.vocab, device="cuda")
    for name, tensor in (("input_ids", tokens), ("attention_mask", mask), ("logits", logits)):
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return logits[: len(ids)], engine


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engine_builds_and_tracks_the_unquantized_engine(tiny, precision) -> None:
    """The FP8 engine builds with FP8 GEMMs and stays close to the unquantized engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    ctx = quantize_flaubert(weights, CONFIG, "fp8")
    ids = [0, 9, 17, 5, 23, 40, 77, 1]
    reference, _ = _run(
        model.build_engine(CONFIG, weights, CONFIG.positions, False, precision), ids
    )
    actual, engine = _run(
        model.build_engine(CONFIG, weights, CONFIG.positions, False, precision, ctx), ids
    )
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=-1).min().item()
    assert cosine > 0.95, cosine
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "fp8" in layers.lower() or "e4m3" in layers.lower()


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    """Only fp8 is accepted, before any checkpoint file is read."""
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="flaubert",
        task="masked_text_to_token_scores",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(ValueError, match="none or fp8"):
        model.build(request, None)
