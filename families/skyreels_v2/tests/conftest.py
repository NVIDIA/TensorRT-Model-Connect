# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expose the CI native build through the standard CMake prefix."""

import os

import pytest


@pytest.fixture(scope="module", autouse=True)
def native_build_prefix():
    build = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    with pytest.MonkeyPatch.context() as env:
        if build:
            env.setenv("CMAKE_PREFIX_PATH", build, prepend=os.pathsep)
        yield
