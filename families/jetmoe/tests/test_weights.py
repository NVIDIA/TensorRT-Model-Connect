# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from families.jetmoe.weights import validate_shard


class _Slice:
    def __init__(self, dtype, shape):
        self.dtype = dtype
        self.shape = shape

    def get_dtype(self):
        return self.dtype

    def get_shape(self):
        return list(self.shape)


class _Reader(dict):
    def get_slice(self, name):
        return self[name]


class JetMoeWeightsTest(unittest.TestCase):
    def test_validation_checks_inventory_dtype_and_shape(self):
        shapes = {"w1": (384, 24), "norm": (24,)}
        valid_bf16 = _Reader(w1=_Slice("BF16", (384, 24)), norm=_Slice("BF16", (24,)))
        valid_f32 = _Reader(w1=_Slice("F32", (384, 24)), norm=_Slice("F32", (24,)))
        validate_shard(valid_bf16, shapes)
        validate_shard(valid_f32, shapes)
        for bad in (
            _Reader(w1=_Slice("F16", (384, 24)), norm=valid_bf16["norm"]),
            _Reader(w1=_Slice("BF16", (24, 384)), norm=valid_bf16["norm"]),
            _Reader(w1=valid_bf16["w1"]),
            _Reader(valid_bf16, extra=_Slice("BF16", (24,))),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_shard(bad, shapes)
