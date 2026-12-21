# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


def test_rotary_tables_ignore_default_device_and_dtype():
    import numpy as np
    import torch
    from transformers import MellumConfig
    from families.mellum.model import _rope_tables

    cfg = MellumConfig(
        hidden_size=8,
        num_attention_heads=2,
        head_dim=4,
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
    ).to_dict()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            tables = _rope_tables(cfg, 4, 8)
        assert all(
            x.dtype == np.float32 and np.isfinite(x).all() for pair in tables.values() for x in pair
        )
    finally:
        torch.set_default_dtype(previous)
