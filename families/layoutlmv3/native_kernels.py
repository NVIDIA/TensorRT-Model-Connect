# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load LayoutLMv3's native FP32 primitives through the public TVM-FFI bridge."""

import ctypes
from importlib import metadata
from pathlib import Path

from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel


_LIBRARIES: dict[Path, ctypes.CDLL] = {}
_LIB_NAME = "libtrtmc_model_layoutlmv3.so"
_BYOK_NAME = "libtrtmc_byok_tvm_ffi.so"


def _locate_libraries() -> tuple[Path, Path]:
    for prefix in cmake_prefixes():
        root = Path(prefix)
        for rel in (_LIB_NAME, f"models/{_LIB_NAME}", f"bin/{_LIB_NAME}", f"lib/{_LIB_NAME}"):
            candidate = root / rel
            if candidate.is_file():
                for byok_rel in (_BYOK_NAME, f"bin/{_BYOK_NAME}", f"lib/{_BYOK_NAME}"):
                    byok_lib = root / byok_rel
                    if byok_lib.is_file():
                        return candidate.resolve(), byok_lib.resolve()
                return candidate.resolve(), candidate.resolve().parent / _BYOK_NAME
    try:
        distribution = metadata.distribution("tensorrt-model-connect")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Install LayoutLMv3's matching native package before building bundles"
        ) from error
    path = Path(distribution.locate_file(f"tensorrt_model_connect/bin/{_LIB_NAME}"))
    if not path.is_file():
        raise FileNotFoundError(f"LayoutLMv3 native model library was not built: {path}")
    return path.resolve(), path.resolve().parent / _BYOK_NAME


def load_native_kernels():
    path, byok_path = _locate_libraries()
    if path not in _LIBRARIES:
        library = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        try:
            initialize = library.trtmc_layoutlmv3_initialize_fp32_kernels
        except AttributeError as error:
            raise RuntimeError("LayoutLMv3 requires a matching native model library") from error
        initialize.argtypes = []
        initialize.restype = ctypes.c_char_p
        error = initialize()
        if error:
            raise RuntimeError(error.decode("utf-8", errors="replace"))
        _LIBRARIES[path] = library
    return byok_path


def add_fp32_kernel(network, name, inputs, shape, extra_args=None):
    bridge = load_native_kernels()
    return add_kernel(
        network,
        plugin_library=bridge,
        kernel_name=f"layoutlmv3.{name}_cuda_fp32_v1",
        inputs=inputs,
        output_specs=[{"dims": list(shape), "dtype": "float32"}],
        extra_args=extra_args,
        workspace_bytes=32 * 1024 * 1024 if name == "linear" else 0,
    )[0]


def add_norm(network, source, scale, bias, epsilon):
    return add_fp32_kernel(
        network,
        "norm",
        [source, scale, bias],
        source.shape,
        [{"type": "float", "value": float(epsilon)}],
    )
