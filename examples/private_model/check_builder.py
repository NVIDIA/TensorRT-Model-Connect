# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the ResNet-18 tutorial's graph construction without importing agent code."""

import ast
from pathlib import Path
import sys


def check_builder(family: Path) -> None:
    calls = set()
    for path in sorted(family.rglob("*.py")):
        if "tests" in path.relative_to(family).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            # Check imports as well as attribute access so aliases do not hide a parser.
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Name)):
                if "onnx" in ast.unparse(node).lower():
                    raise SystemExit(
                        f"{path}:{node.lineno}: remove the ONNX dependency and construct "
                        "the layers directly with the TensorRT network API"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)

    required = {
        "create_network",
        "add_input",
        "add_convolution_nd",
        "add_elementwise",
        "mark_output",
        "build_serialized_network",
    }
    missing = sorted(required - calls)
    if missing:
        raise SystemExit(f"Missing direct TensorRT calls for ResNet-18: {', '.join(missing)}")


if __name__ == "__main__":
    check_builder(Path(sys.argv[1]))
