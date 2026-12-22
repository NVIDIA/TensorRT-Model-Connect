# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from families.doge.reference.adapter import Adapter
from families.doge.reference.inputs import records


def test_doge_inputs_and_adapter(monkeypatch, tmp_path):
    recs = records(20)
    assert len(recs) == 20 and all(0 <= t < 32768 for r in recs for t in r["request"]["token_ids"])

    class _Backbone:
        def eval(self):
            return self

        def __call__(self, *, input_ids, attention_mask, use_cache):
            assert use_cache is False
            return SimpleNamespace(last_hidden_state=torch.ones((1, input_ids.shape[1], 8), dtype=torch.float32))

    class _LM:
        def __init__(self):
            self.model = _Backbone()

        def eval(self):
            return self

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="4.55.4",
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: _LM()),
        ),
    )
    host = SimpleNamespace(
        Error=ValueError,
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        timed=lambda fn: (fn(), 1.0),
        tensor_observation=lambda t, b: {"shape": list(t.shape)},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model="fake/doge", device="cpu", device_map=None, model_kwargs=lambda: {})
    out = Adapter(spec, host).invoke({"token_ids": [1, 2, 3]}, tmp_path)
    assert out.observation["dim"] == 8 and len(out.observation["values"]) == 24
