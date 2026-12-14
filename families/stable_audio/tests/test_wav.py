# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit coverage for the native waveform reader used by the Stable Audio E2E."""

import numpy as np

from families.stable_audio.tests.test_e2e import read_float_wav, relative_l2


def test_read_float_wav_round_trip(tmp_path) -> None:
    frames = np.arange(12, dtype=np.float32).reshape(6, 2) / 7.0
    body = frames.tobytes()
    header = (b"RIFF" + (36 + len(body)).to_bytes(4, "little") + b"WAVEfmt "
              + (16).to_bytes(4, "little") + (3).to_bytes(2, "little") + (2).to_bytes(2, "little")
              + (44100).to_bytes(4, "little") + (44100 * 8).to_bytes(4, "little")
              + (8).to_bytes(2, "little") + (32).to_bytes(2, "little")
              + b"data" + len(body).to_bytes(4, "little"))
    path = tmp_path / "x.wav"
    path.write_bytes(header + body)
    audio, rate = read_float_wav(path)
    assert rate == 44100 and np.array_equal(audio, frames)
    assert relative_l2(audio, audio) == 0.0
