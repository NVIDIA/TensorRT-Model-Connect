# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register the native Joy Echo kernels before ONNX import."""

import ctypes
from functools import cache
from importlib import metadata
from pathlib import Path

from tensorrt_model_connect.build import cmake_prefixes


@cache
def _register(symbol):
    roots = list(cmake_prefixes())
    try:
        distribution = metadata.distribution("tensorrt-model-connect")
        roots.append(Path(distribution.locate_file("tensorrt_model_connect/bin")))
    except metadata.PackageNotFoundError:
        pass
    for root in roots:
        library = root / "libtrtmc_model_joy_echo.so"
        if library.is_file():
            native = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_GLOBAL)
            try:
                register = getattr(native, symbol)
            except AttributeError as error:
                raise RuntimeError("joy_echo requires its matching native model library") from error
            register.argtypes = []
            register.restype = ctypes.c_char_p
            error = register()
            if error:
                raise RuntimeError(error.decode("utf-8", errors="replace"))
            return native
    raise FileNotFoundError("joy_echo requires its matching native model library")


def register_rms_norm():
    return _register("trtmc_joy_echo_register_rms_norm")


def register_precision():
    return _register("trtmc_joy_echo_register_precision")
