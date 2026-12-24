# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EuroBERT FP8 quantization: weight scaling, projection coverage, calibration tool, engine."""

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
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    projections,
    quantize_eurobert,
    quantize_fp8_weight,
    scale_key,
)

CONFIG = ModelConfig(
    hidden_size=64,
    num_attention_heads=4,
    head_dim=16,
    intermediate_size=128,
    num_hidden_layers=2,
    max_position_embeddings=32,
    vocab_size=96,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    labels=("O", "B-CHEM", "I-CHEM"),
)


def _tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights of a tiny model, keyed by checkpoint name."""
    rng = np.random.default_rng(seed)
    width, inner = CONFIG.hidden_size, CONFIG.intermediate_size

    def normal(*shape, scale=0.08):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    weights = {
        "model.embed_tokens.weight": normal(CONFIG.vocab_size, width, scale=1.0),
        "model.norm.weight": 1.0 + normal(width),
        "classifier.weight": normal(len(CONFIG.labels), width),
        "classifier.bias": normal(len(CONFIG.labels)),
    }
    for layer in range(CONFIG.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        weights[prefix + "input_layernorm.weight"] = 1.0 + normal(width)
        weights[prefix + "post_attention_layernorm.weight"] = 1.0 + normal(width)
        for name in ("q", "k", "v", "o"):
            weights[prefix + f"self_attn.{name}_proj.weight"] = normal(width, width)
        weights[prefix + "mlp.gate_proj.weight"] = normal(inner, width)
        weights[prefix + "mlp.up_proj.weight"] = normal(inner, width)
        weights[prefix + "mlp.down_proj.weight"] = normal(width, inner)
    return weights


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and activation scales for every projection."""
    scales = {name: 0.02 for name in projections(CONFIG.num_hidden_layers)}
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
    ctx = quantize_eurobert(weights, CONFIG, "fp8")
    assert len(ctx.scales) == CONFIG.num_hidden_layers * len(LAYER_PROJECTIONS)
    entry = ctx.scales["model.layers.1.mlp.gate_proj"]
    assert entry.weight.packed.shape == (CONFIG.intermediate_size, CONFIG.hidden_size)
    assert ctx.has_fp8_weights
    assert ctx.matmul("model.layers.0.self_attn.v_proj") is not None
    for name in ("model.embed_tokens", "model.layers.0.self_attn.o_proj", "classifier"):
        assert ctx.matmul(name) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection keeps the work precision."""
    weights, scales = tiny
    scales["model.layers.1.mlp.down_proj"] = None
    ctx = quantize_eurobert(weights, CONFIG, "fp8")
    assert ctx.matmul("model.layers.1.mlp.down_proj") is None
    assert ctx.matmul("model.layers.0.mlp.down_proj") is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["model.layers.0.self_attn.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        quantize_eurobert(weights, CONFIG, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["model.layers.7.mlp.up_proj"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        quantize_eurobert(weights, CONFIG, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["model.layers.0.mlp.up_proj"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        quantize_eurobert(weights, CONFIG, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["model.layers.0.mlp.up_proj.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantize_eurobert(weights, CONFIG, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantize_eurobert(weights, CONFIG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantize_eurobert({}, CONFIG, "fp8")


def test_scale_key_names_the_model_config() -> None:
    """The key names width, depth and MLP width."""
    assert scale_key(CONFIG) == "eurobert-h64-l2-i128"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert "eurobert-h768-l12-i3072" in table
    for key, scales in table.items():
        match = re.fullmatch(r"eurobert-h(\d+)-l(\d+)-i(\d+)", key)
        assert match, key
        assert set(scales) == set(projections(int(match.group(2)))), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.9 * len(scales), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only encoder projections are calibrated, with or without the ``model.`` prefix."""
    name = calibrate_fp8_scales.projection_name
    expected = "model.layers.3.mlp.down_proj"
    assert name("model.layers.3.mlp.down_proj") == expected
    assert name("layers.3.mlp.down_proj") == expected
    for stem in LAYER_PROJECTIONS:
        assert name(f"model.layers.0.{stem}") == f"model.layers.0.{stem}"
    assert name("model.layers.0.self_attn") is None
    assert name("model.layers.0.self_attn.o_proj") is None
    assert name("classifier") is None
    assert name("model.embed_tokens") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other layers becomes None."""
    scales = {name: 0.01 for name in projections(5)}
    scales["model.layers.4.mlp.down_proj"] = 0.5
    scales["model.layers.4.mlp.up_proj"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["model.layers.4.mlp.down_proj"] is None
    assert marked["model.layers.4.mlp.up_proj"] == 0.15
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


def test_calibration_tool_groups_sentences_into_paragraphs() -> None:
    """Single sentences come first, then paragraphs of consecutive sentences."""
    sentences = [{"words": [f"w{i}"], "tags": [i]} for i in range(7)]
    items = calibrate_fp8_scales.group_sentences(sentences, 2, 2, 2)
    assert items[:2] == sentences[:2]
    assert items[2:] == [
        {"words": ["w2", "w3"], "tags": [2, 3]},
        {"words": ["w4", "w5"], "tags": [4, 5]},
    ]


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


def _engine(weights, precision, quant=None):
    from ..graph import build_network

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = build_network(network, CONFIG, weights, 16, precision, quant)
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1,), (8,), (16,))
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    del graph
    assert plan is not None
    return trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)


def _run(engine, ids):
    import torch

    context = engine.create_execution_context()
    tokens = torch.tensor(ids, device="cuda", dtype=torch.int32)
    logits = torch.empty(len(ids), len(CONFIG.labels), device="cuda")
    context.set_input_shape("input_ids", (len(ids),))
    assert context.set_tensor_address("input_ids", tokens.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return logits


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engine_builds_and_tracks_the_unquantized_engine(tiny, precision) -> None:
    """The FP8 engine builds with FP8 GEMMs and stays close to the unquantized engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    ctx = quantize_eurobert(weights, CONFIG, "fp8")
    ids = [1, 5, 9, 17, 23, 40, 77, 2]
    reference = _run(_engine(weights, precision), ids)
    engine = _engine(weights, precision, ctx)
    actual = _run(engine, ids)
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
        family="eurobert",
        task="text_to_head_scores",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="none or fp8"):
        model.build(request, None)
