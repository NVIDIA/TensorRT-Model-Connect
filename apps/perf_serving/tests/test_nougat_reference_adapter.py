# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference.common import ReferenceSpec

REPO = Path(__file__).resolve().parents[3]


def _load_adapter(rel_path: str):
    spec_obj = importlib.util.spec_from_file_location(rel_path.replace("/", "_"), REPO / rel_path)
    assert spec_obj and spec_obj.loader
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    return module.Adapter


def test_nougat_adapter_decodes_greedy_vision_encoder_decoder_and_rejects_nonempty_prompt(monkeypatch, tmp_path):
    captured: list[dict] = []

    class _FakeProc:
        def __call__(self, *, images, return_tensors):
            return SimpleNamespace(pixel_values=torch.zeros((1, 3, 896, 672), dtype=torch.float32))

    class _FakeTokenizer:
        unk_token_id = 3

        def decode(self, ids, skip_special_tokens=True):
            assert ids == [42, 43]
            return "E = mc^2"

    class _FakeModel:
        def eval(self):
            return self

        def generate(self, pixel_values, **kwargs):
            captured.append(dict(kwargs))
            return torch.tensor([[0, 42, 43]])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            NougatImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProc()),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTokenizer()),
            VisionEncoderDecoderModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        ),
    )

    host = SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: "fake-img",
        timed=lambda fn: (fn(), 12.0),
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    ref_spec = ReferenceSpec(
        model="fake/nougat",
        operation="generate",
        task="images_text_to_text",
        mode="eager",
        precision="fp32",
        device="cpu",
    )
    adapter = _load_adapter("families/nougat/reference/adapter.py")(ref_spec, host)
    out = adapter.invoke({"image_path": str(tmp_path / "page.png"), "prompt": "", "max_new_tokens": 32}, tmp_path)
    assert out.observation == {"text": "E = mc^2", "token_ids": [42, 43], "output_tokens": 2}
    assert captured[0]["decoder_start_token_id"] == 0
    assert captured[0]["bad_words_ids"] == [[3]]
    assert captured[0]["do_sample"] is False

    with pytest.raises(BackendError, match="empty text"):
        adapter.invoke({"image_path": str(tmp_path / "page.png"), "prompt": "Describe this"}, tmp_path)


def test_pplcnet_adapter_extracts_scores_from_last_hidden_state(monkeypatch, tmp_path):
    class _FakeProc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 224, 224), dtype=torch.float32)}

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, **inputs):
            # Transformers 5.20 PPLCNetForImageClassification exposes class logits via last_hidden_state.
            return SimpleNamespace(last_hidden_state=torch.tensor([[2.5, -1.0, 0.25, -0.5]], dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProc()),
            AutoModelForImageClassification=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        ),
    )
    host = SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: "fake-img",
        timed=lambda fn: (fn(), 1.5),
        tensor_observation=lambda tensor, base: {"shape": list(tensor.shape)},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    ref_spec = ReferenceSpec(
        model="fake/pplcnet",
        operation="classify",
        task="image_to_class_scores",
        mode="eager",
        precision="fp32",
        device="cpu",
    )
    adapter = _load_adapter("families/pp_lcnet/reference/adapter.py")(ref_spec, host)
    out = adapter.invoke({"image_path": str(tmp_path / "doc.png")}, tmp_path)
    assert out.observation["score_kind"] == "logit"
    assert out.observation["scores"] == [2.5, -1.0, 0.25, -0.5]
