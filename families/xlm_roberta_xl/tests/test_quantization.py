# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""XLM-RoBERTa-XL FP8 quantization: weight scaling, projection coverage, calibration tool, engine."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    projections,
    quantize_fp8_weight,
    quantize_xlm_roberta_xl,
    scale_key,
)

CONFIG = {
    "model_type": "xlm-roberta-xl",
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "max_position_embeddings": 16,
    "vocab_size": 64,
    "type_vocab_size": 1,
    "layer_norm_eps": 1e-5,
    "pad_token_id": 1,
}


def _tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights of a tiny upstream model, keyed by checkpoint name."""
    torch = pytest.importorskip("torch")
    from transformers import XLMRobertaXLConfig, XLMRobertaXLModel

    torch.manual_seed(seed)
    hf = XLMRobertaXLModel(XLMRobertaXLConfig(**CONFIG), add_pooling_layer=False).eval()
    return {"roberta." + name: tensor.numpy().copy() for name, tensor in hf.state_dict().items()}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and activation scales for every projection."""
    scales = {name: 0.02 for name in projections(CONFIG)}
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
    """Six projections per layer get an FP8 weight of the checkpoint's shape; embeddings do not."""
    weights, _ = tiny
    ctx = quantize_xlm_roberta_xl(weights, CONFIG, "fp8")
    assert len(ctx.scales) == CONFIG["num_hidden_layers"] * len(LAYER_PROJECTIONS)
    entry = ctx.scales["roberta.encoder.layer.1.intermediate.dense"]
    assert entry.weight.packed.shape == (CONFIG["intermediate_size"], CONFIG["hidden_size"])
    assert ctx.has_fp8_weights
    assert ctx.matmul("roberta.encoder.layer.0.attention.output.dense") is not None
    for name in ("roberta.embeddings.word_embeddings", "roberta.encoder.LayerNorm"):
        assert ctx.matmul(name) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection keeps the work precision."""
    weights, scales = tiny
    scales["roberta.encoder.layer.1.output.dense"] = None
    ctx = quantize_xlm_roberta_xl(weights, CONFIG, "fp8")
    assert ctx.matmul("roberta.encoder.layer.1.output.dense") is None
    assert ctx.matmul("roberta.encoder.layer.0.output.dense") is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["roberta.encoder.layer.0.attention.self.key"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        quantize_xlm_roberta_xl(weights, CONFIG, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["roberta.encoder.layer.7.intermediate.dense"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        quantize_xlm_roberta_xl(weights, CONFIG, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["roberta.encoder.layer.0.intermediate.dense"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        quantize_xlm_roberta_xl(weights, CONFIG, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["roberta.encoder.layer.0.intermediate.dense.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantize_xlm_roberta_xl(weights, CONFIG, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantize_xlm_roberta_xl(weights, CONFIG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantize_xlm_roberta_xl({}, CONFIG, "fp8")


def test_scale_key_names_the_model_config() -> None:
    """The key names width, depth and MLP width."""
    assert scale_key(CONFIG) == "xlm-roberta-xl-h32-l2-i64"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert "xlm-roberta-xl-h2560-l36-i10240" in table
    for key, scales in table.items():
        match = re.fullmatch(r"xlm-roberta-xl-h(\d+)-l(\d+)-i(\d+)", key)
        assert match, key
        assert set(scales) == set(projections({"num_hidden_layers": int(match.group(2))})), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.9 * len(scales), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only encoder projections are calibrated, with or without the ``roberta.`` prefix."""
    name = calibrate_fp8_scales.projection_name
    expected = "roberta.encoder.layer.3.intermediate.dense"
    assert name("encoder.layer.3.intermediate.dense") == expected
    assert name("roberta.encoder.layer.3.intermediate.dense") == expected
    assert name("encoder.layer.0.attention.self.query") is not None
    assert name("encoder.layer.0.attention.output.dense") is not None
    assert name("encoder.layer.0.output.dense") is not None
    assert name("encoder.layer.0.attention") is None
    assert name("lm_head.dense") is None
    assert name("embeddings.word_embeddings") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other layers becomes None."""
    scales = {name: 0.01 for name in projections({"num_hidden_layers": 5})}
    scales["roberta.encoder.layer.4.output.dense"] = 0.5
    scales["roberta.encoder.layer.4.intermediate.dense"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["roberta.encoder.layer.4.output.dense"] is None
    assert marked["roberta.encoder.layer.4.intermediate.dense"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cuts_long_texts_and_keeps_eos() -> None:
    """Texts longer than the limit keep BOS, the first tokens and EOS."""

    class _Tokens:
        ids = [0, 5, 6, 7, 8, 2]

    class _Tokenizer:
        def encode(self, text):
            return _Tokens()

    assert calibrate_fp8_scales.encode(_Tokenizer(), "x", 4) == [0, 5, 6, 2]
    assert calibrate_fp8_scales.encode(_Tokenizer(), "x", 16) == [0, 5, 6, 7, 8, 2]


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
    assert calls == [(tmp_path / "t.json", 384, 128), (tmp_path, tmp_path / "t.json", 256)]


def _run(plan: bytes, ids):
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    length = 8
    tokens = torch.tensor(ids + [1] * (length - len(ids)), device="cuda", dtype=torch.int32)
    valid = (tokens != 1).int()
    io = {
        "input_ids": tokens,
        "position_ids": (valid.cumsum(0) * valid + 1).int(),
        "attention_mask": valid.float(),
        "hidden_states": torch.empty(length, 32, device="cuda"),
    }
    for name, tensor in io.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return io["hidden_states"][: len(ids)], engine


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engine_builds_and_tracks_the_unquantized_engine(tiny, precision) -> None:
    """The FP8 engine builds with FP8 GEMMs and stays close to the unquantized engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    ctx = quantize_xlm_roberta_xl(weights, CONFIG, "fp8")
    plain = model.compile_engine(CONFIG, weights, 8, precision=precision)
    quant = model.compile_engine(CONFIG, weights, 8, precision=precision, quant=ctx)
    ids = [0, 5, 9, 17, 23, 2]
    reference, _ = _run(plain, ids)
    actual, engine = _run(quant, ids)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=-1).min().item()
    assert cosine > 0.95, cosine
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "fp8" in layers.lower() or "e4m3" in layers.lower()


def _request(tmp_path: Path, **overrides) -> BuildRequest:
    fields = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "b",
        "family": "xlm_roberta_xl",
        "task": "encoding",
        "precision": "fp16",
        "quantization": "fp8",
    }
    fields.update(overrides)
    return BuildRequest(**fields)


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    """Only fp8 is accepted, before any checkpoint file is read."""
    with pytest.raises(NotImplementedError, match="none or fp8"):
        model.build(_request(tmp_path, quantization="nvfp4"), None)
    with pytest.raises(FileNotFoundError):
        model.build(replace(_request(tmp_path), quantization="fp8"), None)
