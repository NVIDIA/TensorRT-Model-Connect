# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np

from families.internlm.parallel import ParallelConfig, shard_standard_decoder_weights


def test_four_swiglu_shards_reproduce_full_projection():
    hidden, intermediate = 8, 16
    config = SimpleNamespace(num_attention_heads=8, num_key_value_heads=4, intermediate_size=intermediate)
    rng = np.random.default_rng(7)
    weights = {
        "layer.w_gate": rng.normal(0.0, 0.2, (hidden, intermediate)).astype(np.float32),
        "layer.w_up": rng.normal(0.0, 0.2, (hidden, intermediate)).astype(np.float32),
        "layer.w_down": rng.normal(0.0, 0.2, (intermediate, hidden)).astype(np.float32),
        "_mlp_size": intermediate,
        "_attention_size": hidden,
        "_kv_attention_size": 4,
    }
    inputs = rng.normal(size=(3, hidden)).astype(np.float32)

    def projection(shard):
        gate = inputs @ shard["layer.w_gate"]
        up = inputs @ shard["layer.w_up"]
        return (gate / (1 + np.exp(-gate)) * up) @ shard["layer.w_down"]

    partials = []
    for rank in range(4):
        shard = shard_standard_decoder_weights(config, weights, ParallelConfig(4, rank))
        start = rank * (intermediate // 4)
        stop = start + intermediate // 4
        assert shard["_mlp_size"] == stop - start
        for name in ("layer.w_gate", "layer.w_up"):
            np.testing.assert_array_equal(shard[name], weights[name][:, start:stop])
        np.testing.assert_array_equal(shard["layer.w_down"], weights["layer.w_down"][start:stop])
        partials.append(projection(shard))
    np.testing.assert_allclose(np.sum(partials, axis=0), projection(weights), atol=1e-6, rtol=1e-6)
