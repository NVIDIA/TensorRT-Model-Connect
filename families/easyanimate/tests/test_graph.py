# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify padded penultimate features against the upstream language model."""


def test_penultimate_features_keep_padding_positions_and_values():
    import torch
    from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLTextConfig
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLTextModel
    from families.easyanimate.graph import TextGraph

    torch.manual_seed(86)
    config = Qwen2VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
    )
    config._attn_implementation = "eager"
    model = Qwen2VLTextModel(config).eval()
    ids = torch.randint(3, 40, (1, 256), dtype=torch.int32)
    mask = torch.ones_like(ids)
    ids[:, 19:] = 0
    mask[:, 19:] = 0
    with torch.inference_mode():
        expected = model(
            input_ids=ids.long(),
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-2]
        actual = TextGraph(model)(ids, mask)
    assert actual[:, 19:].abs().max() > 0
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_bf16_norms_use_fp32_statistics_and_keep_the_input_type():
    import torch
    from families.easyanimate.graph import GroupNorm, RootMeanSquareNorm

    torch.manual_seed(5)
    hidden = (torch.randn(1, 8, 3, 4, 4) * 30 + 7).to(torch.bfloat16)
    original = torch.nn.GroupNorm(4, 8, eps=1e-6)
    torch.nn.init.normal_(original.weight)
    torch.nn.init.normal_(original.bias)
    actual = GroupNorm(original.to(torch.bfloat16))(hidden)
    expected = torch.nn.functional.group_norm(
        hidden.float(), 4, original.weight.float(), original.bias.float(), 1e-6
    )
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, atol=0.05, rtol=0.02)

    rows = (torch.randn(2, 5, 64) * 50).to(torch.bfloat16)
    norm = torch.nn.RMSNorm(64, eps=1e-6).to(torch.bfloat16)
    actual = RootMeanSquareNorm(norm)(rows)
    expected = rows.float() * torch.rsqrt(rows.float().square().mean(-1, keepdim=True) + 1e-6)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)
