# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np

from trtmc_aiperf_qual import absolute, suites
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({
        "repo": str(REPO),
        "serve_python": "python3",
        "hf_datasets_cache": str(tmp_path),
        "data_root": str(tmp_path),
    })


def test_head_truncated_prevents_character_tokenizer_decode_space_expansion(monkeypatch):
    class _SpaceExpandingProteinTokenizer:
        """Mimics ESMC's protein tokenizer: decode() joins amino acids with spaces, and spaces tokenize separately."""

        def __call__(self, text: str, *, add_special_tokens: bool = True):
            ids = [ord(ch) for ch in text]
            return {"input_ids": ([0, *ids, 2] if add_special_tokens else ids)}

        def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
            return " ".join(chr(token) for token in ids)

    monkeypatch.setattr(absolute, "_candidate_tokenizer", lambda model: _SpaceExpandingProteinTokenizer())
    model = {"candidate": {"max_sequence_length": 256}}
    protein = "MKTL" * 100  # 400 amino acids without spaces
    samples = [{"sample_id": "p0", "request": {"prompt": protein}, "request_sha": "old"}]

    out = absolute._head_truncated(model, samples, limit=254)
    truncated = out[0]["request"]["prompt"]
    assert " " not in truncated
    assert len(_SpaceExpandingProteinTokenizer()(truncated, add_special_tokens=True)["input_ids"]) <= 256


def test_wav_media_clips_before_optional_padding(monkeypatch):
    def _write_pcm16(buf: io.BytesIO, data: np.ndarray, sr: int, **_kwargs) -> None:
        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def _read_pcm16(buf: io.BytesIO, dtype: str = "float32"):
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype="<i2").astype(dtype) / 32767.0, sr

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=_read_pcm16, write=_write_pcm16))

    raw_buf = io.BytesIO()
    _write_pcm16(raw_buf, np.linspace(-0.5, 0.5, 24000, dtype=np.float32), 24000)
    clipped = suites._wav_media(raw_buf.getvalue(), sample_rate=24000, pad_samples=6400, clip_samples=6400)
    decoded, sr = _read_pcm16(io.BytesIO(base64.b64decode(clipped["$file"]["b64"])))
    assert sr == 24000
    assert len(decoded) == 6400

    short_buf = io.BytesIO()
    _write_pcm16(short_buf, np.ones(1000, dtype=np.float32) * 0.25, 24000)
    padded = suites._wav_media(short_buf.getvalue(), sample_rate=24000, pad_samples=6400, clip_samples=6400)
    decoded_short, _ = _read_pcm16(io.BytesIO(base64.b64decode(padded["$file"]["b64"])))
    assert len(decoded_short) == 6400


def test_json_manifest_ascii_field_filters_non_ascii_and_disallowed_punctuation(tmp_path):
    manifest = tmp_path / "seedtts.json"
    payload = {
        "requests": [
            {"id": "ok1", "reference": "Hello world, this is clean English."},
            {"id": "bad_unicode", "reference": "Café au lait"},
            {"id": "bad_nbsp", "reference": "Hello world"},
            {"id": "bad_ctrl", "reference": "Hello\x1cworld"},
            {"id": "bad_punct", "reference": "Item (one); two"},
            {"id": "ok2", "reference": "Second valid sentence!"},
        ]
    }
    raw = json.dumps(payload).encode("utf-8")
    manifest.write_bytes(raw)
    source = {
        "kind": "json_manifest",
        "path": "seedtts.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "records": "requests",
        "ascii_field": "reference",
        "exclude_chars": ";()[]{}*<>|\\",
    }
    records = suites._json_manifest_records(source, _env(tmp_path))
    assert [r["id"] for r in records] == ["ok1", "ok2"]


def test_etth1_window_records_omits_frequency_when_explicitly_null(tmp_path):
    csv_path = tmp_path / "etth1.csv"
    lines = ["date,OT"] + [f"2016-07-01 {i:05d},{(i % 10) + 1.0}" for i in range(12000)]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    csv_path.write_bytes(raw)
    base_source = {
        "kind": "etth1_windows",
        "path": "etth1.csv",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "gold": True,
    }
    with_freq = suites._etth1_window_records(
        {**base_source, "window": {"columns": ["OT"], "context_length": 61, "prediction_length": 24,
                                   "stride": 24, "test_target_start": 11520, "test_end": 11600, "frequency": 0}},
        _env(tmp_path),
    )
    assert with_freq[0]["request"]["frequency"] == 0

    without_freq = suites._etth1_window_records(
        {**base_source, "window": {"columns": ["OT"], "context_length": 61, "prediction_length": 24,
                                   "stride": 24, "test_target_start": 11520, "test_end": 11600, "frequency": None}},
        _env(tmp_path),
    )
    assert "frequency" not in without_freq[0]["request"]


def test_family_parity_configs_resolve_audio_geometry_forecast_and_tts_contracts(tmp_path):
    env = _env(tmp_path)

    dac = resolve_model("dac-44khz", env)["absolute"][0]["suite_definition"]["source"]
    assert dac["clip_audio_samples"] == 65536

    encodec_model = resolve_model("encodec-24khz", env)
    assert encodec_model["reference"]["options"]["bandwidth"] == 1.5
    encodec = encodec_model["absolute"][0]["suite_definition"]["source"]
    assert encodec["clip_audio_samples"] == 6400
    assert encodec["pad_audio_samples"] == 6400

    depth_pro = resolve_model("depth-pro-hf", env)["absolute"][0]["suite_definition"]["request"]
    assert "num_tokens" not in depth_pro

    autoformer = resolve_model("autoformer-tourism-monthly", env)["absolute"][0]
    assert autoformer["suite_definition"]["source"]["window"]["frequency"] is None

    phonon = resolve_model("phonon-31m-en-fp32", env)
    assert phonon["supplementary"][0]["suite"] == "seedtts-en-200-ascii"
    assert phonon["performance"]["suite"]["suite"] == "seedtts-en-200-ascii"
