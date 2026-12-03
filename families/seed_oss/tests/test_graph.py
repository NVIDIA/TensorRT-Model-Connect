# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
import unittest


class SeedOssGraphTest(unittest.TestCase):
    def test_precision_boundaries(self):
        source = Path(__file__).parents[1] / "graph.py"
        methods = {
            node.name: ast.unparse(node)
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("trt.float32", methods["rms_norm"])
        self.assertIn("trt.float32", methods["swiglu"])
        attention = methods["_attention"]
        self.assertGreaterEqual(attention.count("trt.float32"), 3)
        self.assertLess(
            attention.index("math.sqrt(head_dim)"), attention.index("add_matrix_multiply")
        )
        self.assertGreaterEqual(methods["linear"].count("trt.float32"), 2)
