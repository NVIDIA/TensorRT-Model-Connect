# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precision regression tests for OmDet-Turbo numerical boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from families.omdet_turbo.graph import (
    COSINE_NORM_EPS,
    Graph,
    INVALID_ANCHOR_SENTINEL,
    build_anchors,
    fold_batch_norm,
)


class _ArrayNetwork:
    """Host evaluator for Graph elementwise/unary/reduce operations without TensorRT."""

    @staticmethod
    def _layer(value: np.ndarray):
        return SimpleNamespace(get_output=lambda _idx: np.asarray(value, dtype=np.float32))

    def add_constant(self, shape, arr):
        return self._layer(np.asarray(arr, dtype=np.float32).reshape(shape))

    def add_unary(self, value, op):
        fn = {"ABS": np.abs, "SQRT": np.sqrt, "LOG": np.log}[op.name]
        return self._layer(fn(value))

    def add_reduce(self, value, op, axes, keep_dims):
        fn = {"MAX": np.max, "SUM": np.sum}[op.name]
        return self._layer(fn(value, axis=axes.bit_length() - 1, keepdims=keep_dims))

    def add_elementwise(self, left, right, op):
        fn = {
            "SUM": np.add,
            "SUB": np.subtract,
            "PROD": np.multiply,
            "DIV": np.divide,
            "MAX": np.maximum,
            "MIN": np.minimum,
        }[op.name]
        return self._layer(fn(left, right))


@pytest.mark.parametrize("scale", [1e20, 1e30, 1e-10])
def test_safe_unit_vector_avoids_squaring_overflow(scale: float) -> None:
    """Naive x / max(sqrt(sum(x^2)), 1e-12) overflows to inf/0 at 1e20; scaled norm stays exact."""
    vec = np.array([[[3.0, -4.0, 0.0]]], dtype=np.float32) * np.float32(scale)
    if scale >= 1e20:
        with np.errstate(over="ignore", invalid="ignore"):
            naive_sq = np.sum(vec * vec, axis=2, keepdims=True)
        assert np.isinf(naive_sq).all()

    g = Graph(_ArrayNetwork())
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        out = g.safe_unit_vector(vec, axis=2)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[[0.6, -0.8, 0.0]]], rtol=0.0, atol=1e-6)


def test_safe_unit_vector_matches_eps_clamp_below_threshold() -> None:
    """For ||x|| < 1e-12 (including zero), safe_unit_vector matches x / max(||x||, 1e-12)."""
    vec = np.array([[[3e-13, -4e-13], [0.0, 0.0], [5e-13, 1.2e-12]]], dtype=np.float32)
    g = Graph(_ArrayNetwork())
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        out = g.safe_unit_vector(vec, axis=2)

    ref_norm = np.maximum(np.linalg.norm(vec.astype(np.float64), axis=2, keepdims=True), COSINE_NORM_EPS)
    expected = (vec.astype(np.float64) / ref_norm).astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_inverse_sigmoid_clamps_boundary_values_without_nan_or_inf() -> None:
    """Unclamped log(x / (1 - x)) traps at 0 and 1; clamped inverse_sigmoid stays finite."""
    pts = np.array([[[-0.5, 0.0, 0.5, 1.0, 1.5]]], dtype=np.float32)
    g = Graph(_ArrayNetwork())
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        out = g.inverse_sigmoid(pts, eps=1e-5)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[0, 0, 2], 0.0, atol=1e-7)
    np.testing.assert_allclose(out[0, 0, 0], out[0, 0, 1], atol=1e-7)
    np.testing.assert_allclose(out[0, 0, 3], out[0, 0, 4], atol=1e-7)
    assert out[0, 0, 1] < -11.0 and out[0, 0, 3] > 11.0


def test_build_anchors_uses_finite_sentinel_that_saturates_sigmoid() -> None:
    """Border anchors on 80x80 are invalid; sentinel must be finite yet sigmoid to exactly 1.0."""
    anchors, valid_mask = build_anchors([(80, 80), (40, 40), (20, 20)])
    assert anchors.shape == (1, 8400, 4)
    assert valid_mask.shape == (1, 8400, 1)
    assert not valid_mask.all()
    assert np.isfinite(anchors).all()
    invalid_vals = anchors[~valid_mask[:, :, 0]]
    assert np.all(invalid_vals == np.float32(INVALID_ANCHOR_SENTINEL))
    # Even after adding a large negative bbox delta, sigmoid still saturates to 1.0 in FP32.
    shifted = invalid_vals + np.float32(-100.0)
    sig = 1.0 / (1.0 + np.exp(-shifted.astype(np.float64)))
    assert np.all(sig.astype(np.float32) == np.float32(1.0))


def test_fold_batch_norm_uses_fp64_and_rejects_negative_variance() -> None:
    """FP64 BN folding avoids catastrophic cancellation that breaks naive FP32 folding."""
    w = np.ones((2, 2, 1, 1), dtype=np.float32)
    gamma = np.array([1.7320508, 2.0], dtype=np.float32)
    beta = np.array([1.0e7, -0.5], dtype=np.float32)
    mean = np.array([1.0e7, 0.0], dtype=np.float32)
    var = np.array([3.0, 4.0], dtype=np.float32)
    eps = 1.0e-5

    # Naive FP32 folding suffers large cancellation error in beta - mean * scale.
    naive_scale = gamma / np.sqrt(var + np.float32(eps))
    naive_bias = beta - mean * naive_scale
    ref_scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
    ref_weight = (w.astype(np.float64) * ref_scale.reshape(-1, 1, 1, 1)).astype(np.float32)
    ref_bias = (beta.astype(np.float64) - mean.astype(np.float64) * ref_scale).astype(np.float32)
    assert abs(float(naive_bias[0]) - float(ref_bias[0])) > 1.0e-1

    fw, fb = fold_batch_norm(w, gamma, beta, mean, var, eps=eps)
    np.testing.assert_allclose(fw, ref_weight, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(fb, ref_bias, rtol=0.0, atol=1e-6)

    with pytest.raises(ValueError, match="Negative BatchNorm"):
        fold_batch_norm(w, gamma, beta, mean, np.array([-1e-6, 1.0], dtype=np.float32), eps=eps)
