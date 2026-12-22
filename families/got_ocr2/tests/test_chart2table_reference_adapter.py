# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the PP-Chart2Table GOT-OCR 2.0 reference adapter."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from families.got_ocr2.reference.chart2table_adapter import Adapter


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    @property
    def shape(self):
        return self._array.shape

    def to(self, device, *, dtype=None):
        return self

    def __getitem__(self, item):
        return _FakeTensor(self._array[item])

    def cpu(self):
        return self

    def tolist(self):
        return self._array.tolist()


class _FakeHost:
    Error = RuntimeError

    @staticmethod
    def required(request, key):
        return request[key]

    @staticmethod
    def load_image(path):
        return Image.new("RGB", (32, 32), color=(255, 255, 255))

    @staticmethod
    def timed(fn):
        return fn(), 18.0

    @staticmethod
    def invocation(observation, model_ms):
        return {"observation": observation, "model_ms": model_ms}


def test_chart2table_adapter_strips_model_type_and_decodes_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "pp_chart2table", "hidden_size": 1024}), encoding="utf-8"
    )
    (tmp_path / "chat_template.jinja").write_text("<image>\nExtract table.", encoding="utf-8")
    recorded: dict = {}

    class _FakeConfig:
        def __init__(self, **kwargs) -> None:
            recorded["config_kwargs"] = kwargs

    class _FakeTokenizer:
        @staticmethod
        def from_pretrained(root, **kwargs):
            return _FakeTokenizer()

        def apply_chat_template(self, messages, *, chat_template, add_generation_prompt, tokenize):
            recorded["chat_template"] = chat_template
            assert add_generation_prompt is True and tokenize is False
            return "rendered-prompt"

        def __call__(self, text, *, add_special_tokens, return_tensors):
            assert text == "rendered-prompt" and add_special_tokens is False
            return {
                "input_ids": _FakeTensor(np.array([[10, 11]])),
                "attention_mask": _FakeTensor(np.array([[1, 1]])),
            }

        def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
            assert skip_special_tokens is True and clean_up_tokenization_spaces is False
            return "Fruit | Sales\nApples | 10"

    class _FakeImageProcessor:
        @staticmethod
        def from_pretrained(root, **kwargs):
            return _FakeImageProcessor()

        def __call__(self, *, images, return_tensors):
            return SimpleNamespace(
                pixel_values=_FakeTensor(np.zeros((1, 3, 1024, 1024), dtype=np.float32))
            )

    class _FakeModel:
        @staticmethod
        def from_pretrained(root, **kwargs):
            recorded["from_pretrained_kwargs"] = kwargs
            return _FakeModel()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            recorded["generate_kwargs"] = kwargs
            return _FakeTensor(np.array([[10, 11, 20, 21, 22]]))

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    state = {"matmul": "high"}
    fake_torch = ModuleType("torch")
    fake_torch.get_float32_matmul_precision = lambda: state["matmul"]
    fake_torch.set_float32_matmul_precision = lambda v: state.__setitem__("matmul", v)
    fake_torch.backends = SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True))
    fake_torch.inference_mode = lambda: _NoopCtx()

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer
    fake_transformers.GotOcr2Config = _FakeConfig
    fake_transformers.GotOcr2ForConditionalGeneration = _FakeModel
    fake_transformers.GotOcr2ImageProcessor = _FakeImageProcessor

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    spec = SimpleNamespace(model=str(tmp_path), revision=None, device="cuda:0", dtype="float32")
    adapter = Adapter(spec, _FakeHost())
    assert "model_type" not in recorded["config_kwargs"]
    assert recorded["config_kwargs"]["hidden_size"] == 1024
    assert state["matmul"] == "high"
    assert fake_torch.backends.cudnn.allow_tf32 is True

    result = adapter.invoke(
        {"image_path": "/tmp/chart.png", "max_new_tokens": 64}, tmp_path / "out"
    )
    assert result["observation"]["text"] == "Fruit | Sales\nApples | 10"
    assert result["observation"]["token_ids"] == [20, 21, 22]
    assert recorded["generate_kwargs"]["max_new_tokens"] == 64
    assert state["matmul"] == "high"
