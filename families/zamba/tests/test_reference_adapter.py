# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from families.zamba.reference.adapter import Adapter


def test_zamba_adapter_disables_mamba_kernels(monkeypatch, tmp_path):
    cfg = SimpleNamespace(use_mamba_kernels=True, eos_token_id=2, pad_token_id=0)

    class _Model:
        config = cfg

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 10, 11]])

    class _Tok:
        def __call__(self, prompt, return_tensors):
            return SimpleNamespace(to=lambda dev: {"input_ids": torch.tensor([[1, 2]])})

        def decode(self, ids, **kwargs):
            return "ok"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _Tok()),
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
            ZambaForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: _Model()),
        ),
    )
    host = SimpleNamespace(
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        timed=lambda fn: (fn(), 2.0),
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model="fake/zamba", device="cpu", device_map=None, pretrained_kwargs=lambda: {}, model_kwargs=lambda: {})
    adp = Adapter(spec, host)
    assert cfg.use_mamba_kernels is False
    out = adp.invoke({"prompt": "hi", "max_new_tokens": 4}, tmp_path)
    assert out.observation == {"text": "ok", "token_ids": [10, 11], "output_tokens": 2}
