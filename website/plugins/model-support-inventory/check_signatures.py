# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Type-check the recipe reference with a C++20 compiler, without loading a model."""

import json
import os
import re
import subprocess

from contracts import ROOT, sdk_types


def main():
    signatures = ROOT / "website/data/task-signatures.json"
    methods = json.loads(signatures.read_text(encoding="utf-8"))
    sdk = sdk_types()
    checks = [
        "#include <trtmc/trtmc.hpp>",
        "#include <type_traits>",
        "using namespace trtmc;",
    ]
    for task, signature in methods.items():
        entry = sdk[task]
        name = entry["name"]
        method = re.fullmatch(r"(.+) (\w+)(\(.*\) const)", signature)
        if not method:
            raise ValueError(f"Invalid signature for {task}: {signature}")
        result, operation, arguments = method.groups()
        checks.extend(
            [
                f'static_assert({name}::kTask == "{task}");',
                f"static_assert(sizeof({entry['table']}) > 0);",
                f"static_assert(std::is_same_v<decltype(&{name}::{operation}), "
                f'{result} ({name}::*){arguments}>, "{task}");',
                f"static_assert(requires(Model& m) {{ m.supports<{name}>(); "
                f"m.task<{name}>().config_fields(); }});",
            ]
        )
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-fsyntax-only",
            "-Icore/api/include",
            "-Icore/runtime/include",
            "-x",
            "c++",
            "-",
        ],
        input="\n".join(checks),
        text=True,
        cwd=ROOT,
        check=True,
    )
    print(f"Verified {len(methods)} Task SDK signatures and C API tables.")


if __name__ == "__main__":
    main()
