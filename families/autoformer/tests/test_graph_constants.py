# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.autoformer.graph_constants import correlation_indices, moving_average_weights


@pytest.mark.parametrize(
    "length,query_length,key_length", [(24, 24, 24), (34, 34, 34), (34, 10, 24)]
)
def test_correlation_matches_reference_fft(length, query_length, key_length):
    rng = np.random.default_rng(1)
    query = rng.normal(size=(query_length, 64)).astype(np.float32)
    key = rng.normal(size=(key_length, 64)).astype(np.float32)
    corr = np.fft.irfft(
        np.fft.rfft(query, n=length, axis=0) * np.fft.rfft(key, n=length, axis=0).conj(),
        n=length,
        axis=0,
    ).sum(axis=1)
    padded_query = np.pad(query, ((0, length - query_length), (0, 0)))
    padded_key = np.pad(key, ((0, length - key_length), (0, 0)))
    pairs = padded_query @ padded_key.T
    actual = pairs.reshape(-1)[correlation_indices(length)].sum(axis=1)
    np.testing.assert_allclose(actual, corr, rtol=1e-5, atol=2e-5)


def test_moving_average_replicates_edges():
    x = np.array([2, 7, 11, 13], dtype=np.float32)
    result = moving_average_weights(4, 5) @ x
    np.testing.assert_allclose(result, [4.8, 7, 9.2, 11.4])
