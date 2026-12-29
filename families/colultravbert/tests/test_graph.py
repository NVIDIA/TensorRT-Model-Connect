# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the export wrapper with the upstream mixed-attention implementation."""

from importlib.util import find_spec

import pytest


@pytest.mark.parametrize("with_images", [False, True])
def test_mixed_attention_and_image_positions_match_upstream(with_images):
    if find_spec("transformers.models.ultrabert") is None:
        pytest.skip("requires the UltraBERT API from families/colultravbert/requirements.txt")

    import torch
    from transformers import UltrabertConfig, UltrabertModel
    from families.colultravbert.graph import EmbeddingGraph

    torch.manual_seed(72)
    config = UltrabertConfig(
        vocab_size=49200,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=128,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    language = UltrabertModel(config).eval()
    head = torch.nn.Linear(32, 16).eval()
    ids = torch.randint(1, 30, (1, 260), dtype=torch.int32)
    ids[0, 0] = 0  # BOS equals PAD in this checkpoint but remains attended.
    images = torch.randn(1, 3, 32)
    if with_images:
        ids[0, 20:23] = 49191
    with torch.inference_mode():
        hidden = language.embed_tokens(ids.long())
        if with_images:
            hidden[:, 20:23] = images
        expected = language(
            inputs_embeds=hidden, attention_mask=torch.ones_like(ids)
        ).last_hidden_state
        expected = torch.nn.functional.normalize(head(expected), dim=-1)
        actual = EmbeddingGraph(language, head)(ids, images)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_fp16_wrapper_keeps_float32_io_and_tracks_fp32():
    if find_spec("transformers.models.ultrabert") is None:
        pytest.skip("requires the UltraBERT API from families/colultravbert/requirements.txt")

    import copy

    import torch
    from transformers import UltrabertConfig, UltrabertModel
    from families.colultravbert.graph import EmbeddingGraph

    torch.manual_seed(73)
    config = UltrabertConfig(
        vocab_size=49200,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=128,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    language = UltrabertModel(config).eval()
    head = torch.nn.Linear(32, 16).eval()
    ids = torch.randint(1, 30, (1, 260), dtype=torch.int32)
    ids[0, 20:23] = 49191
    images = torch.randn(1, 3, 32)
    with torch.inference_mode():
        expected = EmbeddingGraph(language, head)(ids, images)
        half = EmbeddingGraph(copy.deepcopy(language).half(), copy.deepcopy(head).half())
        actual = half(ids, images)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=0)
