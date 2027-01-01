# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reformer FP8 self-quantization: weight scales, build-time calibration and the FP8 engine."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
import torch

from families.reformer import quantization
from families.reformer.config import load_config
from families.reformer.quantization import (
    FP8_E4M3_MAX,
    SCALE_FLOOR,
    FP8Context,
    activation_amax,
    calibration_windows,
    quantize_fp8_weight,
)
from families.reformer.tests.synthetic import default_raw_config, write_synthetic_checkpoint
from families.reformer.weights import load_weights
from tools.variant_coverage import covers_variant


def _synthetic(tmp_path: Path, seed: int = 5):
    write_synthetic_checkpoint(tmp_path, raw_config=default_raw_config(axial=True), seed=seed)
    cfg = load_config(tmp_path)
    return cfg, load_weights(tmp_path, cfg)


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    codes, scale = quantize_fp8_weight(weight)
    assert codes.dtype == np.uint8 and codes.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / FP8_E4M3_MAX)
    restored = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: half an ulp is at most 1/16 of the value (plus subnormals).
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scale * 2.0**-9)


def test_fp8_weight_scale_floor_and_non_finite():
    _, scale = quantize_fp8_weight(np.zeros((4, 16), dtype=np.float32))
    assert scale == SCALE_FLOOR
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.array([[np.inf, 0.0]], dtype=np.float32))


def test_calibration_windows_cover_the_text_at_the_longest_supported_length(tmp_path: Path):
    cfg, _ = _synthetic(tmp_path)
    ids = [byte + 2 for byte in quantization.CALIBRATION_TEXT.encode("utf-8")]
    windows = calibration_windows(cfg)
    assert {len(window) for window in windows} == {cfg.max_supported_sequence_length}
    assert windows[0] == ids[: cfg.max_supported_sequence_length]
    assert windows[-1] == ids[-cfg.max_supported_sequence_length :]
    assert len(windows) == -(-len(ids) // cfg.max_supported_sequence_length)
    assert all(2 <= token <= 257 for window in windows for token in window)


def test_activation_amax_matches_transformers_projection_inputs(tmp_path: Path):
    from transformers import ReformerModelWithLMHead

    cfg, weights = _synthetic(tmp_path)
    windows = calibration_windows(cfg)[:3]
    model = ReformerModelWithLMHead.from_pretrained(tmp_path, local_files_only=True).eval()
    stems = {
        "attention.self_attention.value": "attention",
        "attention.output.dense": "attention_output",
        "feed_forward.dense.dense": "feed_forward",
        "feed_forward.output.dense": "feed_forward_output",
    }
    expected: dict[str, float] = {}
    hooks = []
    for index, layer in enumerate(model.reformer.encoder.layers):
        for path, stem in stems.items():
            name = f"{index}.{stem}"

            def hook(module, inputs, output, name=name):
                expected[name] = max(expected.get(name, 0.0), float(inputs[0].abs().max()))

            hooks.append(layer.get_submodule(path).register_forward_hook(hook))
    with torch.inference_mode():
        for window in windows:
            model(torch.tensor([window]), use_cache=False)
    for hook in hooks:
        hook.remove()

    measured = activation_amax(cfg, weights, windows)
    assert set(measured) == set(expected)
    for name, value in expected.items():
        assert measured[name] == pytest.approx(value, rel=1e-4), name


def test_fp8_context_scales_every_listed_projection_and_keeps_lsh_query_key(tmp_path: Path):
    cfg, weights = _synthetic(tmp_path)
    context = FP8Context.calibrate(cfg, weights)
    expected = []
    for layer in weights.layers:
        names = ["value_weight", "attn_out_weight", "ff_dense_weight", "ff_out_weight"]
        if layer.kind == "local":
            names += ["query_weight", "key_weight"]
        expected += [getattr(layer, name) for name in names]
        if layer.kind == "lsh":
            assert not context.quantizes(layer.query_key_weight)
    assert all(context.quantizes(weight) for weight in expected)
    assert len(context.input_scales) == len(expected)
    assert all(scale > 0.0 for scale in context.input_scales.values())
    assert not context.quantizes(weights.lm_head_weight)


def test_fp8_context_refuses_a_projection_without_amax(tmp_path: Path, monkeypatch):
    cfg, weights = _synthetic(tmp_path)
    monkeypatch.setattr(quantization, "activation_amax", lambda *args: {})
    with pytest.raises(RuntimeError, match="no usable amax for layer 0"):
        FP8Context.calibrate(cfg, weights)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_engine_runs_fp8_gemms_and_tracks_transformers(tmp_path: Path):
    import tensorrt as trt
    from transformers import ReformerModelWithLMHead

    from families.reformer.graph import build_engine
    from families.reformer.tests.test_engine import _run_trt_steps

    if not torch.cuda.is_available():
        pytest.fail("the FP8 engine test needs CUDA")
    cfg, weights = _synthetic(tmp_path, seed=11)
    plan = build_engine(
        cfg, weights, max_cache_length=16, verbose=False, precision="fp16", quantization="fp8"
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    layers = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )["Layers"]
    assert any("FP8" in json.dumps(layer.get("Inputs", "")) for layer in layers)

    model = (
        ReformerModelWithLMHead.from_pretrained(tmp_path, local_files_only=True).to("cuda").eval()
    )
    prompt = [67, 68, 69, 70, 71, 72, 73, 74, 75, 76]
    decode = [77, 78, 79]
    rows = _run_trt_steps(plan, cfg, prompt, decode, torch)
    seq = list(prompt)
    for step, row in enumerate(rows):
        with torch.inference_mode():
            reference = model(torch.tensor([seq], device="cuda"), use_cache=False).logits[0, -1]
        reference = reference.cpu().numpy()
        assert np.isfinite(row).all()
        assert float(np.max(np.abs(row - reference))) < 0.1 * float(np.max(np.abs(reference))), step
        if step < len(decode):
            seq.append(decode[step])
