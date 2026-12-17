# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from diffusers.models.transformers.transformer_ltx2 import LTX2AdaLayerNormSingle

from families.ltx2.export import FixedTimestepEmbedding


def test_fixed_timestep_embedding_preserves_bf16_conditioning():
    torch.manual_seed(42)
    original = LTX2AdaLayerNormSingle(16, num_mod_params=4).to(torch.bfloat16).eval()
    timesteps = torch.linspace(1000, 25, 40)
    fixed = FixedTimestepEmbedding(original, timesteps, batch_size=2)

    with torch.inference_mode():
        for timestep in timesteps:
            batch = timestep.repeat(2)
            expected = original(batch, batch_size=2, hidden_dtype=torch.bfloat16)
            actual = fixed(batch, batch_size=2, hidden_dtype=torch.bfloat16)
            for observed, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(observed, reference, rtol=0, atol=0)
