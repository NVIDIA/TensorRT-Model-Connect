# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the family's probes in CI's configured native build tree."""

import os
from pathlib import Path
import subprocess

import pytest


def _build_probe(target):
    root = Path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR", os.environ.get("TRTMC_RUNTIME_ROOT", "build"))
    ).resolve()
    assert (root / "CMakeCache.txt").is_file(), (
        "configure TRTMC_NATIVE_BUILD_DIR with TRTMC_BUILD_TESTS=ON before running d1 tests"
    )
    subprocess.run(["cmake", "--build", str(root), "--parallel", "8", "--target", target], check=True)
    probe = root / target
    assert probe.is_file(), f"native build did not produce {target}"
    return probe


@pytest.fixture(scope="session")
def d1_record_probe():
    return _build_probe("d1_record_probe")


@pytest.fixture(scope="session")
def d1_task_probe():
    return _build_probe("d1_task_probe")


@pytest.fixture(scope="session")
def d1_plugin_test():
    return _build_probe("d1_plugin_test")
