# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.cosmos2_5.guard_encoder import guard_shapes


def test_guard_is_the_published_qwen3_classifier_geometry():
    shapes = guard_shapes()
    assert len(shapes) == 311
    assert shapes["model.embed_tokens.weight"] == (151936, 1024)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (2048, 1024)
    assert shapes["model.layers.27.self_attn.k_norm.weight"] == (128,)
    assert shapes["model.layers.27.self_attn.o_proj.weight"] == (1024, 2048)
    assert shapes["lm_head.weight"] == (151936, 1024)
