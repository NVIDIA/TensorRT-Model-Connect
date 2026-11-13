# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def test_nibble_order_group_affine_and_low_rank_residual():
    import torch
    from families.chrono_sdnq.weights import reconstruct

    packed = torch.tensor([0x10, 0x32, 0x54, 0x76], dtype=torch.uint8)
    scale = torch.tensor([[[0.5], [1.0]], [[2.0], [0.25]]])
    zero = torch.tensor([[[1.0], [-2.0]], [[0.5], [-0.5]]])
    up = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    down = torch.tensor([[0.25, 0.0, 0.0, 0.5], [0.0, 0.25, 0.5, 0.0]])
    expected = torch.tensor([[1.25, 2.0, 1.0, 1.5], [9.25, 11.5, 3.0, 2.75]])
    torch.testing.assert_close(
        reconstruct(packed, scale, zero, up, down, (2, 4)), expected, rtol=0, atol=0
    )
    with pytest.raises(ValueError):
        reconstruct(packed[:-1], scale, zero, up, down, (2, 4))


def test_shared_encoder_embedding_uses_the_published_table(tmp_path):
    import torch
    from safetensors.torch import save_file
    from families.chrono_sdnq.weights import WeightReader

    table = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    save_file({"shared.weight": table}, tmp_path / "weights.safetensors")
    with torch.device("meta"):
        model = torch.nn.Module()
        model.shared = torch.nn.Embedding(4, 3)
        model.encoder = torch.nn.Module()
        model.encoder.embed_tokens = torch.nn.Embedding(4, 3)
    reader = WeightReader(tmp_path)
    try:
        reader.load(model, shared_embedding=True)
    finally:
        reader.close()
    torch.testing.assert_close(model.encoder.embed_tokens.weight, table)
    assert model.encoder.embed_tokens.weight.data_ptr() == model.shared.weight.data_ptr()


def test_unknown_checkpoint_parameters_are_rejected(tmp_path):
    import torch
    from safetensors.torch import save_file
    from families.chrono_sdnq.weights import WeightReader

    save_file(
        {"weight": torch.zeros(2, 3), "bias": torch.zeros(2), "unexpected": torch.ones(1)},
        tmp_path / "weights.safetensors",
    )
    reader = WeightReader(tmp_path)
    try:
        with pytest.raises(ValueError, match="unused checkpoint"):
            reader.load(torch.nn.Linear(3, 2))
    finally:
        reader.close()
