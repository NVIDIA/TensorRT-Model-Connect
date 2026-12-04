# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Front-end DFT, Kaldi mel filterbank and RoPE table parity tests for LASR."""

from __future__ import annotations

import numpy as np
import pytest

from families.lasr.config import FrontEnd
from families.lasr.constants import dft_basis, mel_filterbank, rope_tables


def _medasr_front_end() -> FrontEnd:
    return FrontEnd(
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=128,
        padding_value=0.0,
    )


def test_dft_and_mel_filterbank_match_transformers_lasr_feature_extractor():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "LasrFeatureExtractor"):
        pytest.skip("installed transformers predates LasrFeatureExtractor")
    from transformers import LasrFeatureExtractor

    fe_cfg = _medasr_front_end()
    ref_fe = LasrFeatureExtractor(
        feature_size=fe_cfg.n_mels,
        sampling_rate=fe_cfg.sample_rate,
        hop_length=fe_cfg.hop_length,
        n_fft=fe_cfg.n_fft,
        win_length=fe_cfg.win_length,
    )
    fb = mel_filterbank(fe_cfg)
    assert fb.shape == (fe_cfg.bins, fe_cfg.n_mels)
    assert np.max(np.abs(fb - ref_fe.mel_filters.numpy().astype(np.float32))) == 0.0

    rng = np.random.default_rng(7)
    clip = rng.standard_normal(16000).astype(np.float32) * 0.25
    ref_feats = ref_fe._torch_extract_fbank_features(torch.from_numpy(clip).unsqueeze(0), "cpu").to(torch.float32)

    basis = dft_basis(fe_cfg)
    spec = torch.nn.functional.conv1d(
        torch.from_numpy(clip).view(1, 1, -1),
        torch.from_numpy(basis)[:, None, :],
        stride=fe_cfg.hop_length,
    )
    bins = fe_cfg.bins
    power = (spec[:, :bins, :] ** 2 + spec[:, bins:, :] ** 2).transpose(1, 2)
    ours = torch.log(torch.clamp(torch.matmul(power, torch.from_numpy(fb)), min=1e-5))
    assert ours.shape == ref_feats.shape
    max_diff = float((ours - ref_feats).abs().max().item())
    assert max_diff < 5e-4, f"FP32 front-end differs from FP64 reference by {max_diff}"


def test_rope_tables_match_reference_and_reject_invalid_shapes():
    import math

    cos, sin = rope_tables(128, 64, 10000.0)
    assert cos.shape == (128, 64) and sin.shape == (128, 64)
    assert np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))
    # Position 0 must be cos=1, sin=0.
    assert np.allclose(cos[0], 1.0, atol=1e-7)
    assert np.allclose(sin[0], 0.0, atol=1e-7)
    # Second half repeats first half frequencies.
    assert np.array_equal(cos[:, :32], cos[:, 32:])
    assert np.array_equal(sin[:, :32], sin[:, 32:])
    # Verify nonzero positions across multiple frequency columns against independent formula.
    for pos in (1, 7, 63, 127):
        for col in (0, 5, 16, 31):
            angle = pos / (10000.0 ** (2.0 * col / 64.0))
            assert abs(float(cos[pos, col]) - math.cos(angle)) < 1e-5
            assert abs(float(sin[pos, col]) - math.sin(angle)) < 1e-5
            assert abs(float(cos[pos, col + 32]) - math.cos(angle)) < 1e-5
            assert abs(float(sin[pos, col + 32]) - math.sin(angle)) < 1e-5
    # Ensure non-constant rotation (fails if tables are constant cos=1, sin=0).
    assert abs(float(cos[1, 0]) - 1.0) > 0.1
    assert abs(float(sin[1, 0])) > 0.5
    with pytest.raises(ValueError, match="even"):
        rope_tables(16, 63, 10000.0)
    with pytest.raises(ValueError, match="positive"):
        rope_tables(0, 64, 10000.0)
