# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit coverage for the native waveform reader used by the Stable Audio E2E."""

import numpy as np
import pytest

from families.stable_audio.tests.test_e2e import read_float_wav, relative_l2


def _wav_fixture() -> tuple[bytes, np.ndarray]:
    frames = np.arange(12, dtype=np.float32).reshape(6, 2) / 7.0
    body = frames.tobytes()
    header = (b"RIFF" + (36 + len(body)).to_bytes(4, "little") + b"WAVEfmt "
              + (16).to_bytes(4, "little") + (3).to_bytes(2, "little") + (2).to_bytes(2, "little")
              + (44100).to_bytes(4, "little") + (44100 * 8).to_bytes(4, "little")
              + (8).to_bytes(2, "little") + (32).to_bytes(2, "little")
              + b"data" + len(body).to_bytes(4, "little"))
    return header + body, frames


def test_read_float_wav_round_trip(tmp_path) -> None:
    contents, frames = _wav_fixture()
    path = tmp_path / "x.wav"
    path.write_bytes(contents)
    audio, rate = read_float_wav(path)
    assert rate == 44100 and np.array_equal(audio, frames)
    assert relative_l2(audio, audio) == 0.0


def test_read_float_wav_rejects_truncated_data_chunk(tmp_path) -> None:
    contents, _ = _wav_fixture()
    path = tmp_path / "truncated.wav"
    path.write_bytes(contents[:-8])
    with pytest.raises(AssertionError, match="RIFF size"):
        read_float_wav(path)


def test_relative_l2_rejects_broadcastable_shapes() -> None:
    with pytest.raises(AssertionError, match="shape"):
        relative_l2(np.zeros((2, 1)), np.zeros((2, 2)))
