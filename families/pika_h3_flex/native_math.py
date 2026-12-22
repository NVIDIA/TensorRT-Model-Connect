# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pika's native mathematical bindings through the public TVM-FFI interface."""

import ctypes
from importlib import metadata
from pathlib import Path

from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel

_LIBRARIES: dict[Path, ctypes.CDLL] = {}
_LIB_NAME = "libtrtmc_model_pika_h3_flex.so"
_BYOK_NAME = "libtrtmc_byok_tvm_ffi.so"


def _locate_libraries() -> tuple[Path, Path]:
    for prefix in cmake_prefixes():
        root = Path(prefix)
        for rel in (_LIB_NAME, f"models/{_LIB_NAME}", f"bin/{_LIB_NAME}", f"lib/{_LIB_NAME}"):
            lib = root / rel
            if lib.is_file():
                for byok_rel in (_BYOK_NAME, f"bin/{_BYOK_NAME}", f"lib/{_BYOK_NAME}"):
                    byok_lib = root / byok_rel
                    if byok_lib.is_file():
                        return lib.resolve(), byok_lib.resolve()
                return lib.resolve(), lib.resolve().parent / _BYOK_NAME
    package = metadata.distribution("tensorrt-model-connect")
    directory = Path(package.locate_file("tensorrt_model_connect/bin"))
    lib_path = (directory / _LIB_NAME).resolve()
    return lib_path, lib_path.parent / _BYOK_NAME


def _bridge():
    library_path, byok_path = _locate_libraries()
    if library_path not in _LIBRARIES:
        library = ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)
        initialize = library.trtmc_pika_h3_flex_initialize_math
        initialize.argtypes = []
        initialize.restype = ctypes.c_char_p
        error = initialize()
        if error:
            raise RuntimeError(error.decode("utf-8", errors="replace"))
        _LIBRARIES[library_path] = library
    return byok_path


def add_math(network, name, inputs, *, shape=None, extra_args=None):
    import tensorrt as trt

    types = {trt.float32: "float32", trt.bfloat16: "bfloat16"}
    if inputs[0].dtype not in types:
        raise ValueError("Pika transformer math supports FP32 and BF16")
    return add_kernel(
        network,
        plugin_library=_bridge(),
        kernel_name=f"pika_h3_flex.{name}_v1",
        inputs=inputs,
        output_specs=[
            {
                "dims": "same_as_input_0" if shape is None else shape,
                "dtype": types[inputs[0].dtype],
            }
        ],
        extra_args=extra_args,
    )[0]
