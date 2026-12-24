# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path

import numpy as np
import pytest

from families.voice_isolator import calibrate_fp8_scales, quantization
from families.voice_isolator.config import OFFLINE_CONFIG


def _weights(scale=1.0):
    rng = np.random.default_rng(3)
    return {
        f"{name}.weight": rng.standard_normal((8, 4)).astype(np.float32) * scale
        for name in quantization.projection_names(OFFLINE_CONFIG)
    }


def test_every_mamba_in_and_out_projection_is_quantized():
    names = quantization.projection_names(OFFLINE_CONFIG)
    assert len(names) == len(set(names)) == 24
    assert names[:4] == [
        "blocks.1.time_mamba.forward_blocks.in_proj",
        "blocks.1.time_mamba.forward_blocks.out_proj",
        "blocks.1.time_mamba.backward_blocks.in_proj",
        "blocks.1.time_mamba.backward_blocks.out_proj",
    ]
    assert all(".freq_mamba." in name or ".time_mamba." in name for name in names)


def test_committed_scales_cover_exactly_the_quantized_projections():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("voice-isolator-w512-tmtmtmt-w")
        assert set(scales) == set(quantization.projection_names(OFFLINE_CONFIG))
        assert all(math.isfinite(value) and value > 0 for value in scales.values())


def test_weight_rows_are_scaled_by_their_own_amax():
    weight = np.array([[0.5, -2.0, 1.0], [0.0, 0.0, 0.0], [3e-3, 1e-3, -4e-3]], np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    np.testing.assert_allclose(scale, [2.0 / 448, 1.0, 4e-3 / 448], rtol=1e-6)
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=0)
    with pytest.raises(ValueError, match="2-D"):
        quantization.quantize_fp8_weight(weight[None])
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((2, 2), np.float32))


def test_scale_key_tells_checkpoints_apart():
    assert quantization.scale_key(OFFLINE_CONFIG, _weights()) != quantization.scale_key(
        OFFLINE_CONFIG, _weights(2.0)
    )


def test_fp8_needs_fp16_the_original_checkpoint_and_known_scales():
    weights = _weights()
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.fp8_projections(OFFLINE_CONFIG, weights, "nvfp4", "fp16")
    with pytest.raises(ValueError, match="precision fp16"):
        quantization.fp8_projections(OFFLINE_CONFIG, weights, "fp8", "fp32")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.fp8_projections(
            OFFLINE_CONFIG, {**weights, "x.input_scale": np.ones(1)}, "fp8", "fp16"
        )
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.fp8_projections(OFFLINE_CONFIG, weights, "fp8", "fp16")


def test_stored_scales_must_list_every_projection(monkeypatch):
    names = quantization.projection_names(OFFLINE_CONFIG)
    scales = {name: 0.01 for name in names}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    quant = quantization.fp8_projections(OFFLINE_CONFIG, _weights(), "fp8", "fp16")
    assert set(quant.input_scales) == set(names) and names[0] in quant
    del scales[names[-1]]
    with pytest.raises(ValueError, match="exactly the 24"):
        quantization.fp8_projections(OFFLINE_CONFIG, _weights(), "fp8", "fp16")
    scales[names[-1]] = 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.fp8_projections(OFFLINE_CONFIG, _weights(), "fp8", "fp16")


def test_calibration_mixtures_are_noisy_speech_at_the_model_rate():
    rng = np.random.default_rng(0)
    utterances = [rng.standard_normal(200_000).astype(np.float32) * 0.1 for _ in range(6)]
    first = calibrate_fp8_scales.mixtures(utterances, 2)
    second = calibrate_fp8_scales.mixtures(utterances, 2)
    assert len(first) == 2
    for a, b in zip(first, second):
        assert a.shape == (calibrate_fp8_scales.SAMPLES,) and a.dtype == np.float32
        np.testing.assert_array_equal(a, b)
        assert np.max(np.abs(a)) <= 1
    with pytest.raises(ValueError, match="utterances"):
        calibrate_fp8_scales.mixtures(utterances, 3)
    assert len(calibrate_fp8_scales.resample(np.zeros(16000), 16000)) == 48000
