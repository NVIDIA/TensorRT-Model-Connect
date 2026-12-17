# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expose the CI native build through the standard CMake prefix."""

import os

import pytest


@pytest.fixture(scope="module", autouse=True)
def native_build_prefix():
    roots = [
        value
        for key in ("TRTMC_RUNTIME_ROOT", "TRTMC_NATIVE_BUILD_DIR")
        if (value := os.environ.get(key))
    ]
    with pytest.MonkeyPatch.context() as env:
        for root in reversed(roots):
            env.setenv("CMAKE_PREFIX_PATH", root, prepend=os.pathsep)
        yield
