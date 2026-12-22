# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

from families.udop.reference.inputs import records as udop_records
from families.udop.reference.validation import check_udop_parity
from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference.common import ReferenceSpec

REPO = Path(__file__).resolve().parents[3]


def test_udop_inputs_adapter_and_validator(monkeypatch, tmp_path):
    recs = udop_records(8)
    assert len(recs) == 8
    first = recs[0]["request"]
    assert "$file" in first["image_path"]
    entries = json.loads(first["ocr_words_json"])
    assert len(entries) >= 1 and all(len(box) == 4 for _, box in entries)

    seen_calls: list[dict] = []

    class _FakeProc:
        def __call__(self, image, prompt, *, text_pair, boxes, return_tensors):
            seen_calls.append({"prompt": prompt, "words": text_pair, "boxes": boxes})
            return {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.zeros((1, 3, 224, 224))}

        def decode(self, ids, skip_special_tokens=True):
            assert ids == [11, 12]
            return "420 USD"

    class _FakeModel:
        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[0, 11, 12]])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProc()),
            UdopForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        ),
    )
    spec_obj = importlib.util.spec_from_file_location("udop_adapter", REPO / "families/udop/reference/adapter.py")
    assert spec_obj and spec_obj.loader
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)

    host = SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: "fake-img",
        timed=lambda fn: (fn(), 8.0),
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    ref_spec = ReferenceSpec(
        model="fake/udop",
        operation="generate",
        task="images_text_to_text",
        mode="eager",
        precision="fp32",
        device="cpu",
    )
    adp = module.Adapter(ref_spec, host)
    out = adp.invoke(
        {
            "image_path": str(tmp_path / "doc.png"),
            "prompt": first["prompt"],
            "ocr_words_json": first["ocr_words_json"],
            "max_new_tokens": 16,
        },
        tmp_path,
    )
    assert out.observation == {"text": "420 USD", "token_ids": [11, 12], "output_tokens": 2}
    assert seen_calls[0]["words"] == ["Invoice", "Total", "420", "USD"]

    assert check_udop_parity({"text": "420 USD", "token_ids": [11, 12]}, {"text": "420 USD", "token_ids": [11, 12]}, {})[0] is True
    assert check_udop_parity({"text": "420 USD", "token_ids": [11, 99]}, {"text": "420 USD", "token_ids": [11, 12]}, {})[0] is False
