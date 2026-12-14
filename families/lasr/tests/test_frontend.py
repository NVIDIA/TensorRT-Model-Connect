# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Front-end DFT, Kaldi mel filterbank and RoPE table parity tests for LASR."""

from __future__ import annotations

from pathlib import Path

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


def test_e2e_wav_reader_rejects_truncated_riff_and_missing_odd_chunk_pad(tmp_path: Path):
    import struct

    from families.lasr.tests.test_e2e import _read_wav, _write_wav

    valid = _write_wav(tmp_path / "ok.wav", np.zeros(32, dtype=np.float32))
    samples, rate = _read_wav(valid)
    assert rate == 16000 and samples.shape == (32, 1)

    # Declared RIFF extent larger than actual file length must be rejected.
    raw = bytearray(valid.read_bytes())
    declared = struct.unpack_from("<I", raw, 4)[0]
    struct.pack_into("<I", raw, 4, declared + 16)
    trunc_riff = tmp_path / "trunc_riff.wav"
    trunc_riff.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="truncated RIFF"):
        _read_wav(trunc_riff)

    # Odd-sized chunk whose physical pad byte lies outside the declared RIFF extent must be rejected.
    fmt_body = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    odd_chunk = b"JUNK" + struct.pack("<I", 3) + b"abc"
    data_chunk = b"data" + struct.pack("<I", 4) + b"\x00\x00\x00\x00"
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + data_chunk + odd_chunk
    odd_pad_outside = tmp_path / "odd_pad_outside_riff.wav"
    odd_pad_outside.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body + b"\x00")
    with pytest.raises(ValueError, match="truncated WAV chunk"):
        _read_wav(odd_pad_outside)

    # Trailing partial chunk header inside the declared RIFF extent must be rejected.
    body_partial = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + data_chunk + b"JUNK"
    trailing_partial = tmp_path / "trailing_partial.wav"
    trailing_partial.write_bytes(b"RIFF" + struct.pack("<I", len(body_partial)) + body_partial)
    with pytest.raises(ValueError, match="trailing partial WAV chunk header"):
        _read_wav(trailing_partial)

    # Ancillary chunk skipped via seek, and oversized data chunk rejected before allocation.
    from families.lasr.tests import test_e2e as e2e_mod

    oversized_body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + b"data" + struct.pack("<I", 64) + (b"\x00" * 64)
    oversized = tmp_path / "oversized.wav"
    oversized.write_bytes(b"RIFF" + struct.pack("<I", len(oversized_body)) + oversized_body)
    saved_limit = e2e_mod.MAX_WAV_DATA_BYTES
    e2e_mod.MAX_WAV_DATA_BYTES = 32
    try:
        with pytest.raises(ValueError, match="data chunk too large"):
            _read_wav(oversized)
    finally:
        e2e_mod.MAX_WAV_DATA_BYTES = saved_limit

    # Duplicate data chunks and oversized declared RIFF extent must be rejected.
    dup_body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + data_chunk + data_chunk
    dup_wav = tmp_path / "dup_data.wav"
    dup_wav.write_bytes(b"RIFF" + struct.pack("<I", len(dup_body)) + dup_body)
    with pytest.raises(ValueError, match="duplicate WAV data chunk"):
        _read_wav(dup_wav)

    saved_riff_limit = e2e_mod.MAX_WAV_RIFF_BYTES
    e2e_mod.MAX_WAV_RIFF_BYTES = 32
    try:
        with pytest.raises(ValueError, match="RIFF payload too large"):
            _read_wav(valid)
    finally:
        e2e_mod.MAX_WAV_RIFF_BYTES = saved_riff_limit


def test_e2e_selector_rejects_disjoint_model_and_testcase_filters():
    from families.lasr.tests.test_e2e import _selected_cases

    class _DummyConfig:
        def __init__(self, models, testcases):
            self._opts = {"--e2e-model": models, "--e2e-models-file": None, "--e2e-testcase": testcases}

        def getoption(self, name):
            return self._opts[name]

    selected, enabled = _selected_cases(_DummyConfig(["lasr"], ["medasr-fp32-medical"]))
    assert enabled and selected == ["medasr-fp32-medical"]
    with pytest.raises(pytest.UsageError, match="matches none of its cases"):
        _selected_cases(_DummyConfig(["lasr"], ["nonexistent-case"]))
