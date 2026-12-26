# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.t5gemma2.model import Graph


@pytest.mark.parametrize("window,length", [(512, 258), (3, 8), (4, 8)])
@pytest.mark.parametrize("causal", [False, True])
def test_local_mask_matches_transformers_at_both_edges(window, length, causal):
    from transformers.models.t5gemma2.modeling_t5gemma2 import sliding_window_mask_function

    graph = object.__new__(Graph)
    graph.length = length
    graph.cfg = {"sliding_window": window}
    graph.net = SimpleNamespace(
        add_cast=lambda value, _: SimpleNamespace(get_output=lambda _: value)
    )
    graph.constant = lambda value, dtype=np.float32: np.asarray(value, dtype=np.float32)
    graph.reshape = np.reshape
    graph.scale = lambda value, factor: value * factor
    graph.binary = lambda first, second: first + second
    actual = graph.mask(np.ones(length, dtype=np.float32), causal=causal, sliding=True)[0, 0] == 0
    query, key = np.arange(length)[:, None], np.arange(length)[None, :]
    reference = sliding_window_mask_function(window, is_causal=causal)
    np.testing.assert_array_equal(actual, reference(0, 0, query, key))


def test_rotary_scaling_admission_and_default_semantics():
    from families.t5gemma2.model import _rope_factor

    assert _rope_factor(dict(rope_type="default", rope_theta=10000, factor=8)) == 1
    assert _rope_factor(dict(rope_type="linear", rope_theta=10000, factor=8)) == 8
    for mode in ["llama3", "yarn", "dynamic"]:
        with pytest.raises(NotImplementedError, match="rotary scaling"):
            _rope_factor(dict(rope_type=mode, rope_theta=10000, factor=8))
