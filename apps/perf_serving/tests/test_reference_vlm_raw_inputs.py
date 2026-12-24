# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference import text


def test_text_generation_respects_explicit_use_chat_template_false_for_vlm_requests(monkeypatch, tmp_path):
    called: list[str] = []

    class _FakeProc:
        chat_template = "{{ messages }}"
        tokenizer = SimpleNamespace(chat_template="{{ messages }}")

        def apply_chat_template(self, *a, **k):
            called.append("chat")
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

        def __call__(self, *, text, images, return_tensors):
            called.append(f"raw:{text}")
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

    monkeypatch.setattr(text, "load_image", lambda path: "fake-img")
    gen = object.__new__(text.TextGeneration)
    gen.processor = _FakeProc()
    gen.tokenizer = gen.processor.tokenizer
    gen.encoder_decoder = False

    gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png"), "use_chat_template": False})
    gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png")})
    assert called == ["raw:Read it", "chat"]


def test_text_generation_retries_with_image_token_and_maps_processor_value_error_to_backend_error(
    monkeypatch, tmp_path
):
    seen: list[str] = []

    class _FakeIdefics2Proc:
        image_token = "<image>"
        chat_template = "{{ messages }}"
        tokenizer = SimpleNamespace(chat_template="{{ messages }}")

        def __call__(self, *, text, images, return_tensors):
            seen.append(text)
            if "<image>" not in text:
                raise ValueError("The number of images in the text [0] and images [1] should be the same.")
            return {"input_ids": torch.tensor([[1, 32001, 2]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    monkeypatch.setattr(text, "load_image", lambda path: "fake-img")
    gen = object.__new__(text.TextGeneration)
    gen.processor = _FakeIdefics2Proc()
    gen.tokenizer = gen.processor.tokenizer
    gen.config = SimpleNamespace(image_token_id=32001)
    gen.encoder_decoder = False

    out = gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png"), "use_chat_template": False})
    assert seen == ["Read it", "<image>Read it"]
    assert int(out["input_ids"][0, 1]) == 32001

    class _AlwaysFailingProc:
        image_token = "<image>"
        chat_template = None
        tokenizer = SimpleNamespace(chat_template=None)

        def __call__(self, *, text, images, return_tensors):
            raise ValueError("malformed image input")

    gen.processor = _AlwaysFailingProc()
    with pytest.raises(BackendError, match="malformed image input"):
        gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png"), "use_chat_template": False})
