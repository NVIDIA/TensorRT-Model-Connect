# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from families.xlstm.reference.adapter import Adapter


def test_xlstm_adapter_overrides_kernel_fields_and_runs_greedy_loop(monkeypatch, tmp_path):
    seen_cfg_kwargs: list[dict] = []

    def fake_cfg(*a, **k):
        seen_cfg_kwargs.append(dict(k))
        return SimpleNamespace()

    class _Model:
        def eval(self):
            return self

        def __call__(self, *, input_ids, cache_params, use_cache):
            logits = torch.zeros((1, input_ids.shape[1], 10))
            logits[0, -1, 5] = 10.0
            return SimpleNamespace(logits=logits, cache_params="c")

    class _Tok:
        eos_token_id = 5

        def __call__(self, prompt, return_tensors):
            return SimpleNamespace(to=lambda dev: {"input_ids": torch.tensor([[1, 2]])})

        def decode(self, ids, **kwargs):
            return "done"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoConfig=SimpleNamespace(from_pretrained=fake_cfg),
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
    spec = SimpleNamespace(model="fake/xlstm", device="cpu", device_map=None, pretrained_kwargs=lambda: {}, model_kwargs=lambda: {})
    adp = Adapter(spec, host)
    assert seen_cfg_kwargs[0]["chunkwise_kernel"] == "chunkwise--native_autograd"
    assert seen_cfg_kwargs[0]["step_kernel"] == "native"
    out = adp.invoke({"prompt": "hi", "max_new_tokens": 4}, tmp_path)
    assert out.observation == {"text": "done", "token_ids": [5], "output_tokens": 1}
