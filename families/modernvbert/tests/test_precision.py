# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the production graph's small-value pooling and BF16 dot product."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def graph_module(monkeypatch):
    trt = SimpleNamespace(
        float32=np.float32,
        bfloat16="bf16",
        ElementWiseOperation=SimpleNamespace(
            MAX=np.maximum, LESS=np.less, GREATER=np.greater, SUB=np.subtract
        ),
        ReduceOperation=SimpleNamespace(MAX=np.max),
        UnaryOperation=SimpleNamespace(LOG=np.log, ABS=np.abs),
        MatrixOperation=SimpleNamespace(NONE=False, TRANSPOSE=True),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    path = Path(__file__).resolve().parents[1] / "graph.py"
    spec = importlib.util.spec_from_file_location("families.modernvbert.precision_test_graph", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Layer:
    def __init__(self, value):
        self.value = value

    def get_output(self, index):
        assert index == 0
        return self.value


def test_positive_terms_survive_log1p_at_float32_rounding_boundary(graph_module):
    class NumpyGraph:
        network = SimpleNamespace(add_select=lambda mask, yes, no: _Layer(np.where(mask, yes, no)))
        ew = staticmethod(lambda a, b, op: op(a, b))
        scalar = staticmethod(
            lambda value, rank, dtype=np.float32: np.full((1,) * rank, value, dtype)
        )
        reduce = staticmethod(lambda value, op, axis, keep: op(value, axis=axis, keepdims=keep))
        unary = staticmethod(lambda value, op: op(value))
        add = staticmethod(np.add)
        mul = staticmethod(np.multiply)
        constant = staticmethod(np.asarray)

    logits = np.zeros((2, 50368), np.float32)
    logits[:, 17] = [-1, 1e-9]
    logits[:, 23] = [1e-4, 1e-5]
    logits[:, list(graph_module.SPECIAL_TERMS)] = 10
    weights = graph_module._splade_pool(NumpyGraph(), logits, 16, logits.shape[1])
    assert np.log(np.float32(1) + np.float32(5e-10)) == 0  # The direct log(1 + x) loses this term.
    np.testing.assert_allclose(weights[[17, 23]], np.log1p([5e-10, 5e-5]), rtol=1e-6)
    assert np.count_nonzero(weights) == 2


def test_dot_product_runs_bf16_inputs_and_returns_float32(graph_module):
    import torch

    casts = []

    class Network:
        @staticmethod
        def add_cast(value, dtype):
            casts.append(dtype)
            return _Layer(value.to(torch.bfloat16) if dtype == "bf16" else value.float())

        @staticmethod
        def add_matrix_multiply(left, left_transpose, right, right_transpose):
            assert not left_transpose
            assert left.dtype == right.dtype == torch.bfloat16
            return _Layer(left @ (right.T if right_transpose else right))

    lhs = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    rhs = torch.tensor([[1.0, 1 / 512]], dtype=torch.float32)
    # Bypass TensorRT itself but execute the production cast/transpose/multiply sequence.
    graph = graph_module.Graph(Network(), {})
    result = graph.matmul(lhs, rhs, transpose=True)
    assert casts[-1] == np.float32
    assert result.dtype == torch.float32
    # The product is rounded once to BF16 before the FP32 promotion.
    assert result.item() == 1.0


def test_sliding_attention_includes_both_boundary_tokens(graph_module):
    graph = SimpleNamespace(
        reshape=np.reshape,
        unary=lambda value, op: op(value),
        ew=lambda left, right, op: op(left, right),
        scalar=lambda value, rank, dtype=np.float32: np.full((1,) * rank, value, dtype),
        network=SimpleNamespace(add_select=lambda mask, yes, no: _Layer(np.where(mask, yes, no))),
    )
    positions = np.arange(131, dtype=np.int32)
    mask = graph_module._local_mask(graph, positions, 64)[0]
    np.testing.assert_array_equal(mask[65, [0, 1, 65, 129, 130]], [-np.inf, 0, 0, 0, -np.inf])
