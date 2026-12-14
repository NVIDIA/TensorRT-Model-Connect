# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.recurrent_gemma.tests.test_e2e import _matches_expected_answer


@pytest.mark.parametrize(
    ("text", "tokens", "expected"),
    [
        (" Paris. ", [7, 1], True),
        ("Paris", [7, 1], True),
        ("Paris. Lyon", [7, 8, 1], False),
        ("Paris", [7], False),
    ],
)
def test_chat_answer_checks_all_text_before_eos(text, tokens, expected):
    case = {"expected_answer": "Paris", "eos_token_id": 1}
    assert _matches_expected_answer(case, {"text": text, "token_ids": tokens}) is expected


def test_reference_loader_reinitializes_nonpersistent_rope_buffers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import RecurrentGemmaConfig, RecurrentGemmaForCausalLM

    from families.recurrent_gemma.tests.test_e2e import _restore_reference_rope

    config = RecurrentGemmaConfig(
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=48,
        vocab_size=32,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    )
    model = RecurrentGemmaForCausalLM(config).eval()
    rope = model.model.layers[2].temporal_block.rotary_emb
    expected = rope.inv_freq.clone()
    with torch.no_grad():
        rope.inv_freq.fill_(float("nan"))
        rope.original_inv_freq.zero_()
    _restore_reference_rope(model)
    assert torch.equal(rope.inv_freq, expected)
    assert torch.equal(rope.original_inv_freq, expected)
