# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
import unittest


class DbrxGraphTest(unittest.TestCase):
    def test_precision_boundaries_and_scaled_attention(self):
        source = Path(__file__).parents[1] / "graph.py"
        methods = {
            node.name: node
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("trt.float32", ast.unparse(methods["layer_norm"]))
        self.assertIn("trt.float32", ast.unparse(methods["swiglu"]))
        self.assertIn("trt.float32", ast.unparse(methods["linear"]))
        self.assertIn("trt.float32", ast.unparse(methods["_moe_ffn"]))
        self.assertIn("add_gather", ast.unparse(methods["_moe_ffn"]))

        assignments = {}
        for statement in methods["_attention"].body:
            if not isinstance(statement, ast.Assign) or not isinstance(
                statement.targets[0], ast.Name
            ):
                continue
            value = statement.value
            target = statement.targets[0].id
            expression = ast.unparse(value)
            if expression.startswith("net.network.add_matrix_multiply("):
                assert isinstance(value, ast.Call)
                assert isinstance(value.func, ast.Attribute)
                gemm = value.func.value
                assert isinstance(gemm, ast.Call)
                argument = gemm.args[0]
                self.assertIsInstance(argument, ast.Name)
                self.assertTrue(
                    assignments.get(argument.id), "Score GEMM must consume the scaled query"
                )
                break
            if isinstance(value, ast.Call) and ast.unparse(value.func) == "net.mul":
                assignments[target] = len(value.args) == 2 and ast.unparse(value.args[1]) == "scale"
            elif (
                isinstance(value, ast.Call)
                and ast.unparse(value.func) == "net.binary"
                and isinstance(value.args[0], ast.Name)
            ):
                assignments[target] = assignments.get(value.args[0].id, False)
            else:
                assignments[target] = False
        else:
            self.fail("Attention graph has no score GEMM")
