# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CTRL FP8: weight format, projection coverage, scale table, calibration tool, engines."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.ctrl import calibrate_fp8_scales, model, quantization
from families.ctrl.config import parse_config
from families.ctrl.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)
from families.ctrl.tests.test_graph import small_decoder

_CONFIG = parse_config(
    {"model_type": "ctrl", "n_embd": 8, "n_head": 2, "dff": 16, "n_layer": 2}, None
)


def _weights():
    """One small weight per projection of the checkpoint (shapes do not matter for the context)."""
    return {f"{name}.weight": np.ones((2, 2), np.float32) for name in projections(_CONFIG)}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.01 for name in projections(_CONFIG)}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: table)
    return table


def test_fp8_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(size=(16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    packed, scale = quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()


def test_fp8_build_quantizes_every_block_projection(scales):
    ctx = make_quant_context(_weights(), _CONFIG)
    assert len(ctx.input_scales) == 12
    assert ctx.should_quantize("transformer.h.1.multi_head_attention.dense")
    assert not ctx.should_quantize("transformer.w")
    assert not ctx.should_quantize("lm_head")


def test_null_entry_and_table_mismatch(scales):
    scales["transformer.h.1.ffn.2"] = None
    assert not make_quant_context(_weights(), _CONFIG).should_quantize("transformer.h.1.ffn.2")
    del scales["transformer.h.0.ffn.0"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CONFIG)


def test_invalid_scale_and_quantized_checkpoint_are_rejected(scales):
    scales["transformer.h.0.ffn.0"] = math.inf
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(_weights(), _CONFIG)
    scales["transformer.h.0.ffn.0"] = 0.01
    weights = {**_weights(), "transformer.h.0.ffn.0.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CONFIG)


def test_unknown_model_config_names_the_calibration_tool():
    other = replace(_CONFIG, n_embd=16)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), other)


def test_committed_table_covers_the_released_checkpoint():
    table = json.loads(
        (Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    config = parse_config({"model_type": "ctrl"}, None)
    entries = table[scale_key(config)]
    assert set(entries) == set(projections(config))
    assert all(
        value is not None and math.isfinite(value) and value > 0 for value in entries.values()
    )


def test_quantized_build_needs_a_16_bit_engine(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "ctrl", "text_continuation", "fp32", quantization="fp8"
    )
    with pytest.raises(NotImplementedError, match="fp16 or bf16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model.build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_names_outliers_and_windows():
    name = calibrate_fp8_scales.projection_name
    assert (
        name("transformer.h.3.multi_head_attention.Wv") == "transformer.h.3.multi_head_attention.Wv"
    )
    assert (
        name("transformer.h.3.multi_head_attention.dense")
        == "transformer.h.3.multi_head_attention.dense"
    )
    assert name("transformer.h.3.ffn.2") == "transformer.h.3.ffn.2"
    assert name("transformer.h.3.ffn.1") is None
    assert name("lm_head") is None
    table = {f"transformer.h.{layer}.ffn.2": 1.0 for layer in range(5)}
    table["transformer.h.4.ffn.2"] = 25.0
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["transformer.h.4.ffn.2"] is None and marked["transformer.h.0.ffn.2"] == 1.0
    windows = calibrate_fp8_scales.windows(list(range(100)), 3, 11, -1)
    assert [w[:2] for w in windows] == [[-1, 0], [-1, 45], [-1, 90]] and all(
        len(w) == 11 for w in windows
    )
    with pytest.raises(ValueError, match="fewer"):
        calibrate_fp8_scales.windows(list(range(5)), 2, 11, -1)


def test_calibration_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv", ["calibrate_fp8_scales", "calibrate", "--model-dir", "/m", "--samples", "8"]
    )
    calibrate_fp8_scales.main()
    assert calls == [(Path("/m"), 8, 256)]


def test_small_fp8_decoder_matches_reference():
    """A small FP8 decoder (scales from the reference's own activations) stays close at every step."""
    import torch

    def factory(reference, weights):
        amax, hooks = {}, []
        for name, module in reference.named_modules():
            if calibrate_fp8_scales.projection_name(name):
                hooks.append(
                    module.register_forward_hook(
                        lambda mod, inp, out, name=name: amax.__setitem__(
                            name, max(amax.get(name, 0.0), float(inp[0].abs().max()))
                        )
                    )
                )
        with torch.inference_mode():
            reference(torch.tensor([[5, 7, 9, 11, 13, 17, 19, 23, 29, 31]]))
        for hook in hooks:
            hook.remove()
        ctx = quantization.CtrlQuantContext(
            {name: value / FP8_E4M3_MAX for name, value in amax.items()}
        )
        assert len(ctx.input_scales) == 12
        return ctx

    errors = small_decoder("fp16", factory)
    assert max(errors) < 0.25, errors
