# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Qwen4-35B-A3B-FP8 Transformers reference adapter."""

from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from families.qwen4_moe_fp8.reference.adapter import Adapter


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    @property
    def shape(self):
        return self._array.shape

    def __getitem__(self, item):
        return _FakeTensor(self._array[item])

    def cpu(self):
        return self

    def tolist(self):
        return self._array.tolist()


class _FakeBatch(dict):
    def to(self, device):
        self.device = device
        return self


class _FakeHost:
    Error = RuntimeError

    @staticmethod
    def required(request, key):
        return request[key]

    @staticmethod
    def load_image(path):
        return f"loaded:{path}"

    @staticmethod
    def timed(fn):
        return fn(), 12.5

    @staticmethod
    def invocation(observation, model_ms):
        return {"observation": observation, "model_ms": model_ms}


def test_qwen4_moe_fp8_adapter_handles_multimodal_and_text_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict = {"messages": [], "generate_kwargs": []}

    class _FakeTokenizer:
        @staticmethod
        def decode(ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            return "Paris" if ids == [57590, 248046] else "TENSOR"

    class _FakeProcessor:
        tokenizer = _FakeTokenizer()

        @staticmethod
        def from_pretrained(root, *, trust_remote_code):
            assert trust_remote_code is True
            return _FakeProcessor()

        def apply_chat_template(self, messages, **kwargs):
            recorded["messages"].append((messages, kwargs))
            return _FakeBatch({"input_ids": _FakeTensor(np.array([[1, 2, 3]]))})

    class _FakeModel:
        @staticmethod
        def from_pretrained(root, **kwargs):
            recorded["model_kwargs"] = kwargs
            return _FakeModel()

        def eval(self):
            return self

        def generate(self, **kwargs):
            recorded["generate_kwargs"].append(kwargs)
            if len(recorded["generate_kwargs"]) == 1:
                return _FakeTensor(np.array([[1, 2, 3, 57590, 248046]]))
            return _FakeTensor(np.array([[1, 2, 3, 15167, 248046]]))

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = ModuleType("torch")
    fake_torch.backends = SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))
    )
    fake_torch.inference_mode = lambda: _NoopCtx()

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProcessor
    fake_transformers.AutoModelForImageTextToText = _FakeModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    spec = SimpleNamespace(model=str(tmp_path), revision=None, device="cuda:0", device_map="cuda:0")
    adapter = Adapter(spec, _FakeHost())
    assert recorded["model_kwargs"]["attn_implementation"] == "eager"
    assert "dtype" not in recorded["model_kwargs"]
    assert "torch_dtype" not in recorded["model_kwargs"]

    text_res = adapter.invoke({"prompt": "Capital of France?", "max_new_tokens": 8}, tmp_path / "t")
    assert text_res["observation"]["text"] == "Paris"
    assert text_res["observation"]["token_ids"] == [57590, 248046]
    assert recorded["messages"][0][1]["enable_thinking"] is False

    img_res = adapter.invoke(
        {"prompt": "Read word", "image_path": "/tmp/tensor.png", "max_new_tokens": 16},
        tmp_path / "i",
    )
    assert img_res["observation"]["text"] == "TENSOR"
    assert recorded["messages"][1][0][0]["content"][0] == {
        "type": "image",
        "image": "loaded:/tmp/tensor.png",
    }
