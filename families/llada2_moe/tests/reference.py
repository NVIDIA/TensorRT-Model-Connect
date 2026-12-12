# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the reviewed upstream modules from the pinned checkpoint snapshot."""

import importlib
import os
from pathlib import Path
import sys
import types


def upstream(root=None):
    path = Path(os.environ.get("TRTMC_LLADA2_REFERENCE_DIR", root or ""))
    for name in ("configuration_llada2_moe.py", "modeling_llada2_moe.py"):
        if not (path / name).is_file():
            raise FileNotFoundError("LLaDA2 tests require the pinned upstream reference source")
    package = types.ModuleType("_trtmc_llada2_reference")
    package.__path__ = [str(path)]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + ".modeling_llada2_moe")
