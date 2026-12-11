# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def test_affine_words_preserve_nibble_order_and_group_boundaries():
    import torch
    from families.pixtral_mlx.graph import dequantize

    words = torch.tensor([[0x76543210, 0xFEDCBA98] * 8], dtype=torch.uint32)
    scale = torch.tensor([[0.125, 0.25]], dtype=torch.float16)
    bias = torch.tensor([[-0.5, 1.0]], dtype=torch.float16)
    expected = torch.tensor(
        [[v * 0.125 - 0.5 for v in range(16)] * 4 + [v * 0.25 + 1 for v in range(16)] * 4],
        dtype=torch.float16,
    )
    assert torch.equal(dequantize(words, scale, bias), expected)
    with pytest.raises(ValueError):
        dequantize(words.to(torch.int32), scale, bias)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_attention_matches_the_upstream_primitive(device):
    import torch
    from families.pixtral_mlx.graph import attend

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA tracing requires a GPU")
    torch.manual_seed(41)
    query = torch.randn(1, 32, 17, 128, device=device).half()
    key = torch.randn(1, 8, 17, 128, device=device).half()
    value = torch.randn_like(key)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(),
        key.repeat_interleave(4, 1).float(),
        value.repeat_interleave(4, 1).float(),
        is_causal=True,
    ).half()
    torch.testing.assert_close(
        attend(query, key, value, causal=True), expected, atol=0.001, rtol=0.001
    )
    traced = torch.jit.trace(lambda q, k, v: attend(q, k, v, causal=True), (query, key, value))
    torch.testing.assert_close(traced(query, key, value), expected, atol=0.001, rtol=0.001)
