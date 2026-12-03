# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from families.seed_oss.weights import validate_shard


class Slice:
    def __init__(self, dtype, shape):
        self.dtype, self.shape = dtype, shape

    def get_dtype(self):
        return self.dtype

    def get_shape(self):
        return list(self.shape)


class Reader(dict):
    def get_slice(self, name):
        return self[name]


class SeedOssWeightsTest(unittest.TestCase):
    def test_validation_precedes_reading_weight_payload(self):
        shapes = {"q": (8, 4), "bias": (8,)}
        reader = Reader(q=Slice("BF16", (8, 4)), bias=Slice("BF16", (8,)))
        validate_shard(reader, shapes)
        for bad in (
            Reader(q=Slice("F16", (8, 4)), bias=reader["bias"]),
            Reader(q=Slice("BF16", (4, 8)), bias=reader["bias"]),
            Reader(q=reader["q"]),
            Reader(reader, extra=Slice("BF16", (8,))),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_shard(bad, shapes)
