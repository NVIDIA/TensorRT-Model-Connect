# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference.common import ReferenceSpec

REPO = Path(__file__).resolve().parents[3]


def _load_module(rel_path: str):
    spec_obj = importlib.util.spec_from_file_location(rel_path.replace("/", "_"), REPO / rel_path)
    assert spec_obj and spec_obj.loader
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    return module


def _host():
    return SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: "fake-img",
        timed=lambda fn: (fn(), 2.0),
        tensor_observation=lambda tensor, base: {"shape": list(tensor.shape)},
        deferred_values=lambda obs, vals: {**obs, **{k: v.tolist() for k, v in vals.items()}},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )


def _spec(operation: str, task: str) -> ReferenceSpec:
    return ReferenceSpec(
        model="fake/model",
        operation=operation,
        task=task,
        mode="eager",
        precision="fp32",
        device="cpu",
    )


def test_data2vec_vision_and_imagegpt_adapters_return_last_hidden_state(monkeypatch, tmp_path):
    class _FakeProc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 224, 224)), "input_ids": torch.zeros((1, 16), dtype=torch.long)}

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, 4, 8), dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProc()),
            Data2VecVisionModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            ImageGPTImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProc()),
            ImageGPTModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        ),
    )
    for rel in (
        "families/data2vec_vision/reference/adapter.py",
        "families/imagegpt/reference/adapter.py",
    ):
        adp = _load_module(rel).Adapter(_spec("extract_features", "image_to_token_features"), _host())
        out = adp.invoke({"image_path": str(tmp_path / "img.png")}, tmp_path)
        assert out.observation["last_hidden_state_shape"] == [1, 4, 8]
        assert out.observation["feature_elements"] == 32


def test_bamba_bertgen_and_t5gemma2_adapters_and_inputs(monkeypatch, tmp_path):
    bamba_recs = _load_module("families/bamba/reference/inputs.py").records(20)
    assert len(bamba_recs) == 20 and len(bamba_recs[-1]["request"]["token_ids"]) == 64

    bert_recs = _load_module("families/bert_generation/reference/inputs.py").records(20)
    assert len(bert_recs) == 20 and len(bert_recs[-1]["request"]["token_ids"]) == 64
    assert all(0 <= token < 1024 for r in bert_recs for token in r["request"]["token_ids"])

    class _FakeEncModel:
        def eval(self):
            return self

        def __call__(self, *, input_ids, attention_mask, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, input_ids.shape[1], 6), dtype=torch.float32))

    class _FakeT5Gemma:
        config = SimpleNamespace(decoder_start_token_id=2)

        def __init__(self):
            self.cast_float = False

        def eval(self):
            return self

        def float(self):
            self.cast_float = True
            return self

        def to(self, device):
            return self

        def generate(self, **kwargs):
            assert kwargs["use_cache"] is False
            assert kwargs["decoder_start_token_id"] == 2
            return torch.tensor([[2, 10, 11]])

    class _FakeTok:
        def __call__(self, prompt, return_tensors):
            return SimpleNamespace(to=lambda dev: {"input_ids": torch.tensor([[1, 2]])})

        def decode(self, ids, skip_special_tokens=True):
            assert ids == [10, 11]
            return "B"

    t5_inst = _FakeT5Gemma()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            BambaModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeEncModel()),
            BertGenerationEncoder=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeEncModel()),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTok()),
            T5Gemma2ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **k: t5_inst),
        ),
    )

    for rel in (
        "families/bamba/reference/adapter.py",
        "families/bert_generation/reference/adapter.py",
    ):
        adp = _load_module(rel).Adapter(_spec("encode", "text_to_token_features"), _host())
        out = adp.invoke({"token_ids": [1, 0, 5]}, tmp_path)
        assert out.observation["dim"] == 6 and len(out.observation["values"]) == 18

    t5 = _load_module("families/t5gemma2/reference/adapter.py").Adapter(_spec("generate", "text_continuation"), _host())
    assert t5_inst.cast_float is True
    res = t5.invoke({"prompt": "2+2=", "max_new_tokens": 8}, tmp_path)
    assert res.observation == {"text": "B", "token_ids": [10, 11], "output_tokens": 2}
