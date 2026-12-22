# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from trtmc_perf_serving.backends.reference import media, text
from trtmc_perf_serving.backends.reference.common import ReferenceSpec
from trtmc_perf_serving.profiles import resolve_profile

REPO = Path(__file__).resolve().parents[3]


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


def test_text_encoder_unwraps_encoder_decoder_and_dual_tower_and_sets_xmod_language(monkeypatch):
    class _FakeEncoder:
        def eval(self):
            return self

    class _FakeSeq2Seq:
        def __init__(self):
            self.enc = _FakeEncoder()

        def get_encoder(self):
            return self.enc

    class _FakeDualTower:
        def __init__(self):
            self.text_model = _FakeEncoder()

    class _FakeXmod:
        def __init__(self):
            self.lang = None

        def set_default_language(self, lang: str) -> None:
            self.lang = lang

        def eval(self):
            return self

    for cfg, raw_model, check in (
        (SimpleNamespace(model_type="blenderbot", is_encoder_decoder=True, architectures=[]),
         _FakeSeq2Seq(), lambda enc: isinstance(enc.model, _FakeEncoder)),
        (SimpleNamespace(model_type="groupvit", is_encoder_decoder=False, architectures=[]),
         _FakeDualTower(), lambda enc: isinstance(enc.model, _FakeEncoder)),
        (SimpleNamespace(model_type="xmod", is_encoder_decoder=False, languages=["de_DE", "en_XX"], architectures=[]),
         _FakeXmod(), lambda enc: enc.model.lang == "en_XX"),
    ):
        fake_transformers = SimpleNamespace(
            __version__="5.0.0",
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(model_max_length=512)),
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
            AutoModel=SimpleNamespace(from_pretrained=lambda *a, **k: raw_model),
        )
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setattr(text, "require_generic_support", lambda spec: None)
        monkeypatch.setattr(text, "maybe_compile", lambda model, spec: model)
        monkeypatch.setattr(text, "encoder_input_limit", lambda *a, **k: 512)
        monkeypatch.setattr(text, "_embedding_vocab_size", lambda *a, **k: 32000)

        enc = text.TextEncoder(_spec("encode", "text_to_token_features"))
        assert check(enc)


def test_text_generation_detects_non_vision_config_image_text_models_and_only_prepends_missing_image_token(
    monkeypatch, tmp_path
):
    class _FakeFuyuConfig:
        is_encoder_decoder = False
        vocab_size = 1000
        image_token_index = 999

    seen_texts: list[str] = []

    class _FakeProcessorNeedsToken:
        image_token = "<image>"
        chat_template = None
        tokenizer = SimpleNamespace(chat_template=None, model_max_length=512)

        def __call__(self, *, text, images, return_tensors):
            seen_texts.append(text)
            ids = [[999, 1, 2]] if "<image>" in text else [[1, 2]]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.ones((1, len(ids[0])), dtype=torch.long)}

    class _FakeProcessorAutoInserts:
        image_token = "<image>"
        chat_template = None
        tokenizer = SimpleNamespace(chat_template=None, model_max_length=512)

        def __call__(self, *, text, images, return_tensors):
            seen_texts.append(text)
            return {"input_ids": torch.tensor([[999, 1, 2]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)}

    class _FakeModel:
        def eval(self):
            return self

    for proc_cls, expected_calls in (
        (_FakeProcessorNeedsToken, ["Read the text.", "<image>\nRead the text."]),
        (_FakeProcessorAutoInserts, ["caption en"]),
    ):
        seen_texts.clear()
        proc = proc_cls()
        fake_transformers = SimpleNamespace(
            __version__="5.0.0",
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeFuyuConfig()),
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: proc),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: proc.tokenizer),
            AutoModelForImageTextToText=SimpleNamespace(
                _model_mapping={_FakeFuyuConfig: _FakeModel},
                from_pretrained=lambda *a, **k: _FakeModel(),
            ),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        )
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setattr(text, "require_generic_support", lambda spec: None)
        monkeypatch.setattr(text, "maybe_compile", lambda model, spec: model)
        monkeypatch.setattr(text, "encoder_input_limit", lambda *a, **k: 512)
        monkeypatch.setattr(text, "_embedding_vocab_size", lambda *a, **k: 1000)
        monkeypatch.setattr(text, "load_image", lambda path: "fake-pil-image")

        gen = text.TextGeneration(_spec("generate", "images_text_to_text"))
        assert gen.processor is not None
        prompt = "Read the text." if proc_cls is _FakeProcessorNeedsToken else "caption en"
        gen._inputs({"prompt": prompt, "image_path": str(tmp_path / "img.png")})
        assert seen_texts == expected_calls


def test_speech_recognition_omits_language_for_speech2text_and_keeps_it_for_whisper(monkeypatch, tmp_path):
    called_kwargs: list[dict] = []

    class _FakeGenCfg:
        def __init__(self, **attrs):
            for k, v in attrs.items():
                setattr(self, k, v)

    class _FakeModel:
        def __init__(self, gen_cfg):
            self.generation_config = gen_cfg

        def generate(self, features, **kwargs):
            called_kwargs.append(dict(kwargs))
            return torch.tensor([[1, 2, 3]])

    class _FakeProc:
        def __call__(self, audio, sampling_rate, return_tensors):
            return SimpleNamespace(input_features=torch.zeros((1, 80, 10)))

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["hello world"]

    fake_transformers = SimpleNamespace(
        __version__="5.0.0",
        GenerationConfig=_FakeGenCfg,
        LogitsProcessorList=lambda items: items,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(media, "load_audio", lambda path, sr: [0.0] * 16000)
    monkeypatch.setattr(media, "timed", lambda fn: (fn(), 5.0))

    for gen_cfg, expect_language in (
        (_FakeGenCfg(), False),  # Speech2Text-style GenerationConfig without lang_to_id
        (_FakeGenCfg(lang_to_id={"en": 50259}, task_to_id={"transcribe": 50359}), True),  # Whisper
        (None, True),  # lightweight mock without GenerationConfig
    ):
        called_kwargs.clear()
        transcriber = object.__new__(media.SpeechRecognition)
        transcriber.spec = _spec("transcribe", "speech_transcription", options={"language": "en", "task": "transcribe"})
        transcriber.kind = "seq2seq"
        transcriber.processor = _FakeProc()
        transcriber.model = _FakeModel(gen_cfg)
        transcriber.sample_rate = 16000
        transcriber.invoke({"audio_path": str(tmp_path / "a.wav")}, tmp_path)
        assert ("language" in called_kwargs[0]) is expect_language
        assert ("task" in called_kwargs[0]) is expect_language


def test_resolve_profile_request_optional_extracts_controls_for_image_edit_and_audio():
    joy = resolve_profile(
        "joyai-image-edit", manifest_root=REPO / "families", request_optional=True
    )
    assert joy.base_request["height"] == 1024
    assert joy.base_request["width"] == 1024
    assert joy.base_request["num_steps"] == 40
    assert joy.base_request["cfg_scale"] == 4.0
    assert joy.base_request["seed"] == 42

    ace = resolve_profile(
        "acestep-xl-turbo-bf16", manifest_root=REPO / "families", request_optional=True
    )
    assert ace.base_request["seed"] == 42

    # Strict mode (request_optional=False) continues to reject missing input media assets.
    with pytest.raises(Exception):
        resolve_profile("joyai-image-edit", manifest_root=REPO / "families", request_optional=False)
