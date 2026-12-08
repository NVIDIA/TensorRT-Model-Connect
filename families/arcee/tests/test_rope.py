# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.arcee.config import read_config
from families.arcee.rope import rope_tables
from families.arcee.tests.test_config import raw_config


def test_yarn_scales_both_tables_and_interpolates_only_low_frequencies():
    cfg = read_config(raw_config(), 65536)
    cos, sin = rope_tables(cfg)
    gain = np.float32(1 + 0.1 * np.log(20))
    assert cos[0] == pytest.approx(np.full(64, gain))
    assert not sin[0].any()
    assert sin[1, 0] == pytest.approx(np.sin(1.0) * gain)
    expected_frequency = 10000 ** (-126 / 128) / 20
    theta = 65535 * expected_frequency
    assert cos[-1, -1] == pytest.approx(np.cos(theta) * gain, abs=2e-6)
    assert sin[-1, -1] == pytest.approx(np.sin(theta) * gain, abs=2e-6)


def test_yarn_matches_pinned_transformers_reference():
    import torch
    from transformers import ArceeConfig
    from transformers.models.arcee.modeling_arcee import ArceeRotaryEmbedding

    raw = raw_config()
    cfg = read_config(raw, 65536)
    hf = ArceeRotaryEmbedding(ArceeConfig.from_dict(raw))
    positions = torch.tensor([[0, 1, 2048, 4095, 4096, 65535]])
    reference = hf(torch.zeros(1, dtype=torch.float32), positions)
    for actual, expected in zip(rope_tables(cfg), reference, strict=True):
        np.testing.assert_allclose(actual[positions[0]], expected[0, :, :64], rtol=0, atol=4e-6)
