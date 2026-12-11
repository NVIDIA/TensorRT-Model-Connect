# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from . import reference


@pytest.mark.parametrize("last_code", [8193, 7])
def test_stop_decision_at_acoustic_limit(monkeypatch, last_code):
    torch = pytest.importorskip("torch")
    seen = []

    def sample(_logits, history, _uniform):
        seen.append(len(history))
        return last_code if len(history) == 257 else 7

    def decoder(**_):
        return SimpleNamespace(logits=torch.zeros(1, 1, 1), past_key_values=None)

    monkeypatch.setattr(reference, "_sample", sample)
    monkeypatch.setattr(reference, "_decoder_input", lambda *_: (None, None))
    model = SimpleNamespace(speech_decoder_model=decoder)
    generated = reference._generate(model, torch.zeros(1, 1), None, iter([0.0] * 257))
    assert seen == list(range(1, 258))
    assert len(generated) == (256 if last_code == 8193 else 0)
