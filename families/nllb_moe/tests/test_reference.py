# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.nllb_moe.tests.reference import dispatch_experts


def test_reference_dispatch_uses_both_experts_above_one():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.nllb_moe.configuration_nllb_moe import NllbMoeConfig
    from transformers.models.nllb_moe.modeling_nllb_moe import NllbMoeExperts

    cfg = NllbMoeConfig(d_model=4, num_experts=4, moe_token_dropout=0)
    experts = NllbMoeExperts(cfg, 4).eval()
    hidden = torch.zeros(2, 4)
    top_one = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0]])
    weights = torch.tensor([[0.0, 0.0, 0.75, 0.25], [0.0, 0.0, 0.0, 0.0]])
    with torch.no_grad():
        for i in range(4):
            expert = experts[f"expert_{i}"]
            expert.fc1.weight.zero_()
            expert.fc1.bias.zero_()
            expert.fc2.weight.zero_()
            expert.fc2.bias.fill_(i + 1)
        actual = dispatch_experts(experts, hidden, top_one, weights)
    torch.testing.assert_close(actual, torch.tensor([[3.25] * 4, [0.0] * 4]))


def test_reference_restores_torch_thread_count_on_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from families.nllb_moe.tests import reference

    def fail(_checkpoint):
        raise RuntimeError("reference load failed")

    monkeypatch.setattr(reference, "load_reference", fail)
    previous = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="reference load failed"):
        reference.reference_states(None, {})
    assert torch.get_num_threads() == previous
