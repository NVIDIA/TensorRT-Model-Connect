# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight quantization, activation scales and build-time calibration inputs."""

import math

import ml_dtypes
import numpy as np
import pytest

from families.exaone4_5 import calibration
from families.exaone4_5.checkpoint import BF16
from families.exaone4_5.quantization import (
    FP8_MAX,
    Fp8Context,
    LayerScales,
    quantization_mode,
    quantize_weight,
)


def test_quantization_modes():
    assert quantization_mode(None) == "none"
    assert quantization_mode("none") == "none"
    assert quantization_mode("fp8") == "fp8"
    for value in ("nvfp4", "int8", "FP8"):
        with pytest.raises(ValueError, match="supports quantization"):
            quantization_mode(value)


def test_weight_scale_is_amax_over_448_and_round_trip_is_close():
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((64, 96)) * 0.05).astype(BF16)
    weight[3, 7] = -1.5
    data, scale = quantize_weight(weight)
    assert data.dtype == np.uint8 and data.shape == weight.shape
    assert math.isclose(scale, 1.5 / FP8_MAX, rel_tol=1e-6)
    restored = data.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    wide = weight.astype(np.float32)
    assert np.abs(restored).max() == pytest.approx(1.5)
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    normal = np.abs(wide) >= scale * 2**-6
    assert np.all(np.abs(restored - wide)[normal] <= np.abs(wide)[normal] / 16 + 1e-9)


def test_weight_quantization_matches_ml_dtypes_rounding():
    rng = np.random.default_rng(1)
    weight = rng.standard_normal((16, 32)).astype(np.float32)
    data, scale = quantize_weight(weight)
    expected = (weight / np.float32(scale)).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    np.testing.assert_array_equal(data, expected)


def test_zero_or_nonfinite_weight_is_refused():
    with pytest.raises(ValueError, match="finite, nonzero"):
        quantize_weight(np.zeros((4, 4), dtype=BF16))
    weight = np.ones((4, 4), dtype=np.float32)
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite, nonzero"):
        quantize_weight(weight)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_layer_scales_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="activation scale"):
        LayerScales(gate_up=bad, down=1.0)


def test_context_applies_the_input_scale_multiplier():
    layers = (LayerScales(gate_up=2.0, down=4.0),)
    assert Fp8Context(layers).scale(0, "down") == 4.0
    assert Fp8Context(layers, input_scale_multiplier=0.5).scale(0, "gate_up") == 1.0


class _Tokenizer:
    def __init__(self):
        self.texts = []

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        self.texts.append(text)
        return type("Encoding", (), {"ids": list(range(len(text)))})()


def test_calibration_prompts_use_the_runtime_chat_format():
    tokenizer = _Tokenizer()
    sequences = calibration._tokens(tokenizer)
    assert len(sequences) == len(calibration.PROMPTS) >= 16
    for (prompt, answer), text in zip(calibration.PROMPTS, tokenizer.texts, strict=True):
        assert text == (
            f"<|user|>\n{prompt}<|endofturn|>\n<|assistant|>\n<think>\n\n</think>\n\n"
            f"{answer}<|endofturn|>\n"
        )
