# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from families.neucodec.config import fsq_codebook, istft_constants, parse_config


def test_fsq_all_ids_and_even_level_endpoints():
    table = fsq_codebook([4] * 8)
    assert table.shape == (65536, 8)
    np.testing.assert_array_equal(table[0], [-1] * 8)
    np.testing.assert_array_equal(table[-1], [0.5] * 8)
    digits = (table * 2 + 2).astype(np.int64)
    np.testing.assert_array_equal(digits @ (4 ** np.arange(8)), np.arange(65536))
    np.testing.assert_array_equal(fsq_codebook([3, 5])[[0, -1]], [[-1, -1], [1, 1]])


@pytest.mark.parametrize("frames", [1, 2, 7, 50])
def test_istft_matches_independent_torch_irfft_and_fold(frames):
    import torch
    import torch.nn.functional as functional

    config = parse_config({"model_type": "neucodec"})
    real, imag, window, envelope = istft_constants(frames, config)
    rng = np.random.default_rng(39)
    spectrum = (rng.normal(size=(frames, 961)) + 1j * rng.normal(size=(frames, 961))).astype(
        np.complex64
    )
    time = (spectrum.real @ real + spectrum.imag @ imag) * window
    actual = np.zeros((frames - 1) * 480 + 1920, dtype=np.float32)
    for frame in range(frames):
        actual[frame * 480 : frame * 480 + 1920] += time[frame]
    actual = actual[720:-720] / envelope
    torch_window = torch.hann_window(1920)
    inverse = torch.fft.irfft(torch.from_numpy(spectrum), n=1920) * torch_window
    expected = functional.fold(
        inverse.T[None], (1, (frames - 1) * 480 + 1920), (1, 1920), stride=(1, 480)
    ).flatten()[720:-720]
    squared = torch_window.square().expand(frames, -1)
    divisor = functional.fold(
        squared.T[None], (1, (frames - 1) * 480 + 1920), (1, 1920), stride=(1, 480)
    ).flatten()[720:-720]
    np.testing.assert_allclose(
        actual, (expected / divisor.clamp(min=1e-11)).numpy(), atol=1e-7, rtol=2e-5
    )
    assert actual.shape == (frames * 480,)


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "xcodec2"},
        {"hidden_size": 1000},
        {"num_attention_heads": True},
        {"head_dim": 63},
        {"num_key_value_heads": 8},
        {"attention_bias": True},
        {"hidden_act": "gelu"},
        {"quantization_levels": [True]},
        {"quantization_levels": [1]},
        {"quantization_levels": [4] * 9},
        {"quantization_dim": 1024},
        {"rms_norm_eps": float("nan")},
        {"rope_parameters": {"rope_type": "linear"}},
        {"rope_theta": 0},
        {"output_sampling_rate": 16000},
        {"downsampling_ratios": [2, 4]},
    ],
)
def test_unsupported_config_fails(change):
    with pytest.raises(ValueError):
        parse_config({"model_type": "neucodec", **change})
