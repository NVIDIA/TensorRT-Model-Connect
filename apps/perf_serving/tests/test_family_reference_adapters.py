# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference.common import ReferenceSpec

REPO = Path(__file__).resolve().parents[3]


def _load_adapter(rel_path: str):
    spec = importlib.util.spec_from_file_location(rel_path.replace("/", "_"), REPO / rel_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adapter


def _fake_host():
    return SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: "fake-pil-image",
        timed=lambda fn: (fn(), 2.5),
        tensor_observation=lambda arr, base, inline=False: {"shape": list(arr.shape), "inline": inline},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )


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


def test_lxmert_adapter_runs_language_encoder_without_visual_feats(monkeypatch, tmp_path):
    class _Layer(torch.nn.Module):
        def forward(self, hidden, attention_mask=None):
            return (hidden + 1.0,)

    class _Embeddings(torch.nn.Module):
        def forward(self, ids, token_type_ids):
            assert torch.equal(token_type_ids, torch.zeros_like(ids))
            return torch.ones((1, ids.shape[1], 4), dtype=torch.float32)

    class _FakeLxmert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = _Embeddings()
            self.encoder = SimpleNamespace(layer=torch.nn.ModuleList([_Layer()]))

    compiled_targets: list[object] = []
    host = _fake_host()
    host.maybe_compile = lambda model, spec: (compiled_targets.append(model) or model)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: None),
            LxmertModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeLxmert()),
        ),
    )
    adapter = _load_adapter("families/lxmert/reference/adapter.py")(
        _spec("encode", "text_to_token_features"), host
    )
    assert len(compiled_targets) == 1 and isinstance(compiled_targets[0], torch.nn.Module)
    inv = adapter.invoke({"token_ids": [101, 200, 102]}, tmp_path)
    assert inv.observation["dim"] == 4
    assert len(inv.observation["values"]) == 12
    assert inv.observation["values"][0] == pytest.approx(2.0)


def test_funnel_adapter_pads_to_capacity_and_slices_real_tokens(monkeypatch, tmp_path):
    seen_shapes: list[tuple[int, int]] = []

    class _FakeFunnel:
        config = SimpleNamespace(pad_token_id=0)

        def eval(self):
            return self

        def __call__(self, *, input_ids, attention_mask):
            seen_shapes.append((int(input_ids.shape[1]), int(attention_mask.sum().item())))
            return SimpleNamespace(last_hidden_state=torch.ones((1, input_ids.shape[1], 8), dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: None),
            FunnelModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeFunnel()),
        ),
    )
    adapter = _load_adapter("families/funnel/reference/adapter.py")(
        _spec("encode", "text_to_token_features", options={"max_sequence_length": 64}), _fake_host()
    )
    inv = adapter.invoke({"token_ids": [101, 5, 6, 7, 102]}, tmp_path)
    assert seen_shapes == [(64, 5)]
    assert inv.observation["dim"] == 8
    assert len(inv.observation["values"]) == 5 * 8


def test_timesfm25_adapter_forwards_context_length_and_returns_horizon(monkeypatch, tmp_path):
    seen_cap: list[int] = []

    class _FakeTimesFm:
        config = SimpleNamespace(horizon_length=128)

        def eval(self):
            return self

        def __call__(self, *, past_values, forecast_context_len):
            seen_cap.append(int(forecast_context_len))
            return SimpleNamespace(mean_predictions=torch.zeros((1, 128), dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            TimesFm2_5ModelForPrediction=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTimesFm()),
        ),
    )
    adapter = _load_adapter("families/timesfm2_5/reference/adapter.py")(
        _spec("solve", "time_series_forecast", options={"max_sequence_length": 128}), _fake_host()
    )
    inv = adapter.invoke({"past_values": np.ones(128, dtype=np.float32).tolist()}, tmp_path)
    assert seen_cap == [128]
    assert inv.observation["shape"] == [128, 1]
    assert inv.observation["inline"] is True


def test_exaone45_and_pp_ocrv6_rec_adapters_match_family_contracts(monkeypatch, tmp_path):
    captured_template: list[dict] = []

    class _FakeExaoneProc:
        def apply_chat_template(self, messages, **kwargs):
            captured_template.append(kwargs)
            return {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.zeros((1, 3, 28, 28))}

        def decode(self, ids, skip_special_tokens=True):
            return "42"

    class _FakeExaoneModel:
        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 99]])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeExaoneProc()),
            Exaone4_5_ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeExaoneModel()),
        ),
    )
    ex = _load_adapter("families/exaone4_5/reference/adapter.py")(
        _spec("generate", "images_text_to_text", options={"shortest_edge": 3136, "longest_edge": 802816}),
        _fake_host(),
    )
    out = ex.invoke({"image_path": str(tmp_path / "a.png"), "prompt": "What number?", "max_new_tokens": 16}, tmp_path)
    assert out.observation["text"] == "42"
    assert captured_template[0]["enable_thinking"] is False
    assert captured_template[0]["images_kwargs"] == {"size": {"shortest_edge": 3136, "longest_edge": 802816}}

    class _FakeOcrProc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 48, 320))}

        def post_process_text_recognition(self, pred):
            return [{"text": "HELLO"}]

    class _FakeOcrModel:
        def eval(self):
            return self

        def __call__(self, **inputs):
            logits = torch.zeros((1, 4, 10))
            logits[0, 0, 0] = 5.0
            logits[0, 1, 3] = 5.0
            logits[0, 2, 3] = 5.0
            logits[0, 3, 7] = 5.0
            return SimpleNamespace(last_hidden_state=logits)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            PPOCRV6SmallRecImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeOcrProc()),
            PPOCRV6SmallRecForTextRecognition=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeOcrModel()),
            PPOCRV6TinyRecForTextRecognition=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeOcrModel()),
        ),
    )
    for rel in ("families/pp_ocrv6_rec/reference/adapter.py", "families/pp_ocrv6_tiny_rec/reference/adapter.py"):
        ocr = _load_adapter(rel)(_spec("generate", "images_text_to_text"), _fake_host())
        res = ocr.invoke({"image_path": str(tmp_path / "w.png"), "prompt": ""}, tmp_path)
        assert res.observation == {"text": "HELLO", "token_ids": [3, 7], "output_tokens": 2}
        with pytest.raises(BackendError):
            ocr.invoke({"image_path": str(tmp_path / "w.png"), "prompt": "non-empty"}, tmp_path)
