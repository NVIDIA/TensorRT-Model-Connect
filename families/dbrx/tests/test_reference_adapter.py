# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from families.dbrx.reference.adapter import Adapter


def test_dbrx_adapter_syncs_ffn_hidden_size_and_patches_expert_transpose(monkeypatch, tmp_path):
    cfg = SimpleNamespace(
        d_model=64,
        ffn_config=SimpleNamespace(hidden_size=16),
        attn_config=SimpleNamespace(rope_theta=500000),
    )
    mlp = SimpleNamespace(activation_fn=torch.nn.functional.silu, forward=None)

    class _Model:
        transformer = SimpleNamespace(blocks=[SimpleNamespace(ffn=SimpleNamespace(experts=SimpleNamespace(mlp=mlp)))])

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 7]])

    class _Tok:
        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(to=lambda dev: {"input_ids": torch.tensor([[1, 2]])})

        def decode(self, ids, **kwargs):
            return "A"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
            PreTrainedTokenizerFast=SimpleNamespace(from_pretrained=lambda *a, **k: _Tok()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: _Model()),
        ),
    )
    host = SimpleNamespace(
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        timed=lambda fn: (fn(), 2.0),
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model="fake/dbrx", device="cpu", device_map=None, pretrained_kwargs=lambda: {}, model_kwargs=lambda: {})
    adp = Adapter(spec, host)
    assert cfg.ffn_config.hidden_size == 64
    assert cfg.rope_parameters["rope_theta"] == 500000.0
    assert callable(mlp.forward)
    out = adp.invoke({"prompt": "hi", "max_new_tokens": 4}, tmp_path)
    assert out.observation == {"text": "A", "token_ids": [7], "output_tokens": 1}
