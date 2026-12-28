# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for fixed-decode Granite decoder graph precision boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from .. import default_decoder, graph_ops
from ..config import ModelConfig


def test_fixed_decode_rmsnorm_eps_constant_stays_fp32_in_fp16_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trt = pytest.importorskip("tensorrt")
    config = ModelConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=16,
        rms_norm_eps=1e-5,
        raw={"_decoder_engine_role": "fixed_decode"},
    )
    rng = np.random.default_rng(0)
    weights = {
        "embedding": rng.normal(scale=0.02, size=(16, 8)).astype(np.float16),
        "final_norm": np.ones(8, dtype=np.float16),
        "w_out": rng.normal(scale=0.02, size=(8, 16)).astype(np.float16),
        "layer.0.input_norm": np.ones(8, dtype=np.float16),
        "layer.0.w_q": rng.normal(scale=0.02, size=(8, 8)).astype(np.float16),
        "layer.0.w_k": rng.normal(scale=0.02, size=(8, 8)).astype(np.float16),
        "layer.0.w_v": rng.normal(scale=0.02, size=(8, 8)).astype(np.float16),
        "layer.0.w_o": rng.normal(scale=0.02, size=(8, 8)).astype(np.float16),
        "layer.0.post_attn_norm": np.ones(8, dtype=np.float16),
        "layer.0.w_gate": rng.normal(scale=0.02, size=(8, 16)).astype(np.float16),
        "layer.0.w_up": rng.normal(scale=0.02, size=(8, 16)).astype(np.float16),
        "layer.0.w_down": rng.normal(scale=0.02, size=(16, 8)).astype(np.float16),
    }

    eps_calls: list[tuple[np.dtype, float, trt.DataType]] = []
    orig_add_constant = graph_ops.add_constant

    def record_add_constant(network, shape, values, dtype=np.float32):
        tensor = orig_add_constant(network, shape, values, dtype=dtype)
        arr = np.asarray(values)
        if (
            shape == (1, 1)
            and arr.size == 1
            and abs(float(arr.flat[0]) - config.rms_norm_eps) < 1e-6
        ):
            eps_calls.append((np.dtype(dtype), float(arr.flat[0]), tensor.dtype))
        return tensor

    monkeypatch.setattr(graph_ops, "add_constant", record_add_constant)
    monkeypatch.setattr(
        trt.Builder,
        "build_serialized_network",
        lambda self, network, build_config: b"fake-plan",
    )

    plan = default_decoder.build_standard_decoder_engine(
        config,
        weights,
        max_cache_length=16,
        precision="fp16",
        norm_type="rmsnorm",
        mlp_type="swiglu",
        position_type="rope",
    )
    assert plan == b"fake-plan"
    assert len(eps_calls) == 1
    dtype, value, trt_dtype = eps_calls[0]
    assert dtype == np.float32
    assert trt_dtype == trt.float32
    assert value == pytest.approx(1e-5, rel=0.0, abs=1e-12)
