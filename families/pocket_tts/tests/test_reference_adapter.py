# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Pocket TTS MLX Audio reference adapter."""

from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from families.pocket_tts.reference.adapter import SAMPLE_RATE, Adapter


class _FakeError(RuntimeError):
    pass


class _FakeHost:
    Error = _FakeError

    @staticmethod
    def required(request, key):
        if key not in request:
            raise _FakeError(f"missing {key}")
        return request[key]

    @staticmethod
    def timed(fn):
        return fn(), 50.0

    @staticmethod
    def tensor_observation(array, artifact_base):
        return {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "artifact": str(artifact_base),
        }

    @staticmethod
    def invocation(observation, model_ms, **extra):
        return {"observation": observation, "model_ms": model_ms, **extra}


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch, samples: np.ndarray) -> dict:
    calls: dict = {"init_state": 0, "prefill": 0, "slice": [], "prompts": [], "device": None}

    class _FakeModel:
        def __init__(self) -> None:
            self.temp = 0.7

        def init_state(self):
            calls["init_state"] += 1
            return {"id": calls["init_state"]}

        def _run_flow_lm_and_increment_step(self, *, model_state, audio_conditioning):
            calls["prefill"] += 1
            model_state["prefilled"] = audio_conditioning.shape

        def _slice_flow_cache(self, state, frames):
            calls["slice"].append((state["id"], frames))

        def generate_audio(self, state, text):
            assert state.get("prefilled") == (1, 125, 1024)
            calls["prompts"].append(text)
            return samples

    mlx_pkg = ModuleType("mlx")
    mlx_core = ModuleType("mlx.core")
    mlx_core.cpu = "cpu"
    mlx_core.set_default_device = lambda dev: calls.__setitem__("device", dev)
    mlx_core.load = lambda path: {"audio_prompt": np.zeros((1, 125, 1024), dtype=np.float32)}
    mlx_pkg.core = mlx_core

    mlx_audio = ModuleType("mlx_audio")
    mlx_audio_tts = ModuleType("mlx_audio.tts")
    mlx_audio_utils = ModuleType("mlx_audio.tts.utils")
    mlx_audio_utils.load = lambda root: _FakeModel()

    for name, mod in (
        ("mlx", mlx_pkg),
        ("mlx.core", mlx_core),
        ("mlx_audio", mlx_audio),
        ("mlx_audio.tts", mlx_audio_tts),
        ("mlx_audio.tts.utils", mlx_audio_utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_pocket_tts_adapter_resets_state_per_request_and_reports_audio_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waveform = np.linspace(-0.25, 0.25, SAMPLE_RATE // 2, dtype=np.float32)
    calls = _install_fake_mlx(monkeypatch, waveform)
    spec = SimpleNamespace(model=str(tmp_path), revision=None)

    adapter = Adapter(spec, _FakeHost())
    assert calls["device"] == "cpu"
    assert adapter.model.temp == 0.0

    first = adapter.invoke({"prompt": "Hello, world."}, tmp_path / "req1")
    second = adapter.invoke({"prompt": "The train arrives at seven."}, tmp_path / "req2")

    assert calls["init_state"] == 2
    assert calls["prefill"] == 2
    assert calls["slice"] == [(1, 125), (2, 125)]
    assert calls["prompts"] == ["Hello, world.", "The train arrives at seven."]
    assert first["observation"]["sample_rate"] == SAMPLE_RATE
    assert first["observation"]["audio_seconds"] == pytest.approx(0.5)
    assert second["realtime_factor"] == pytest.approx(10.0)


def test_pocket_tts_adapter_rejects_nonfinite_waveform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mlx(monkeypatch, np.array([0.0, np.nan], dtype=np.float32))
    adapter = Adapter(SimpleNamespace(model=str(tmp_path), revision=None), _FakeHost())
    with pytest.raises(_FakeError, match="invalid speech samples"):
        adapter.invoke({"prompt": "Hello."}, tmp_path / "req")
