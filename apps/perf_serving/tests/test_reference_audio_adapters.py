# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
import sys

import pytest
import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference import media
from trtmc_perf_serving.backends.reference.common import ReferenceSpec


def _spec(operation: str, task: str, *, options: dict | None = None) -> ReferenceSpec:
    return ReferenceSpec(
        model="fake/model",
        operation=operation,
        task=task,
        mode="eager",
        precision="fp32",
        device="cpu",
        options=options or {},
    )


def test_speech_recognition_uses_audio_kwarg_and_passes_input_values_for_waveform_asr_models(monkeypatch, tmp_path):
    captured_gen: list[tuple[tuple, dict]] = []
    captured_proc: list[dict] = []

    class _FakeGenCfg:
        pass

    class _FakeModel:
        generation_config = _FakeGenCfg()

        def generate(self, *args, **kwargs):
            captured_gen.append((args, dict(kwargs)))
            return torch.tensor([[1, 2, 3]])

    class _FakeKyutaiStyleProc:
        """Mimics Transformers 5.9 KyutaiSpeechToTextProcessor(images=None, audio=None, ...)."""

        def __call__(self, images=None, audio=None, sampling_rate=None, return_tensors=None):
            captured_proc.append({"images": images, "has_audio": audio is not None, "sr": sampling_rate})
            if audio is None:
                return {}
            return {
                "input_values": torch.zeros((1, 2400), dtype=torch.float32),
                "attention_mask": torch.ones((1, 2400), dtype=torch.long),
            }

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["kyutai transcript"]

    fake_transformers = SimpleNamespace(
        __version__="5.9.0",
        GenerationConfig=_FakeGenCfg,
        LogitsProcessorList=lambda items: items,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(media, "load_audio", lambda path, sr: [0.0] * 2400)
    monkeypatch.setattr(media, "timed", lambda fn: (fn(), 4.2))

    asr = object.__new__(media.SpeechRecognition)
    asr.spec = _spec("transcribe", "speech_transcription")
    asr.kind = "seq2seq"
    asr.processor = _FakeKyutaiStyleProc()
    asr.model = _FakeModel()
    asr.sample_rate = 24000

    res = asr.invoke({"audio_path": str(tmp_path / "a.wav"), "max_new_tokens": 384}, tmp_path)
    assert res.observation["text"] == "kyutai transcript"
    assert captured_proc == [{"images": None, "has_audio": True, "sr": 24000}]
    args, kwargs = captured_gen[0]
    assert args == ()
    assert "input_values" in kwargs and "attention_mask" in kwargs
    assert kwargs["max_new_tokens"] == 384


def test_speech_synthesis_supports_vits_models_with_nonnegative_seed_contract(monkeypatch, tmp_path):
    seeds_used: list[int] = []

    class _FakeVitsModel:
        config = SimpleNamespace(sampling_rate=16000)

        def eval(self):
            return self

        def __call__(self, **inputs):
            return SimpleNamespace(waveform=torch.zeros((1, 8000), dtype=torch.float32))

    class _FakeTokenizer:
        def __call__(self, prompt, return_tensors):
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    fake_transformers = SimpleNamespace(
        __version__="5.3.0",
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(model_type="vits")),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTokenizer()),
        VitsModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeVitsModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(media, "require_generic_support", lambda spec: None)
    monkeypatch.setattr(media, "maybe_compile", lambda model, spec: model)
    monkeypatch.setattr(media, "timed", lambda fn: (fn(), 3.5))
    monkeypatch.setattr(media, "tensor_observation", lambda tensor, base: {"shape": list(tensor.shape)})
    monkeypatch.setattr(media.torch, "manual_seed", lambda s: seeds_used.append(int(s)))

    tts = media.SpeechSynthesis(_spec("generate_audio", "text_to_speech"))
    assert tts.kind == "vits"
    inv = tts.invoke({"prompt": "Hello world."}, tmp_path)
    assert seeds_used == [0]
    assert inv.observation["sample_rate"] == 16000
    assert inv.observation["audio_seconds"] == 0.5

    with pytest.raises(BackendError, match="nonnegative"):
        tts.invoke({"prompt": "Hello world.", "seed": -1}, tmp_path)
