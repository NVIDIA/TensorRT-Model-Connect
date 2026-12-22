# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import torch

from families.kolors.reference.adapter import Adapter
from families.kolors.reference.inputs import records


def test_kolors_inputs_and_chatglm_seq_first_adapter(monkeypatch, tmp_path):
    recs = records(20)
    assert len(recs) == 20
    assert all(0 <= t < 65024 for r in recs for t in r["request"]["token_ids"])

    kol_dir = tmp_path / "kolors"
    (kol_dir / "text_encoder").mkdir(parents=True)
    (kol_dir / "text_encoder" / "model.safetensors.index.fp16.json").write_text(json.dumps({"weight_map": {}}))

    class _ChatGLM:
        def __init__(self, cfg, empty_init=True):
            pass

        def load_state_dict(self, state, strict=True):
            pass

        def to(self, **kwargs):
            return self

        def eval(self):
            return self

        def __call__(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=torch.ones((input_ids.shape[1], 1, 16), dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "diffusers.pipelines.kolors.text_encoder",
        SimpleNamespace(ChatGLMConfig=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace()), ChatGLMModel=_ChatGLM),
    )
    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=None))
    host = SimpleNamespace(
        Error=ValueError,
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        timed=lambda fn: (fn(), 1.0),
        tensor_observation=lambda t, b: {"shape": list(t.shape)},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model=str(kol_dir), device="cpu", dtype=torch.float32, pretrained_kwargs=lambda: {})
    out = Adapter(spec, host).invoke({"token_ids": [1, 0, 9]}, tmp_path)
    assert out.observation["dim"] == 16 and len(out.observation["values"]) == 48
