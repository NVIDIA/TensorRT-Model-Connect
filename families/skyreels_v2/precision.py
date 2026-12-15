# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind SkyReels V2's precision operations through the public TVM-FFI API."""

import ctypes
from functools import cache
from importlib import metadata
from pathlib import Path

from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel


def _library_path(name):
    roots = list(cmake_prefixes())
    try:
        package = metadata.distribution("tensorrt-model-connect")
        roots.append(Path(package.locate_file("tensorrt_model_connect/bin")))
    except metadata.PackageNotFoundError:
        pass
    for root in roots:
        for directory in (root, root / "lib", root / "lib64"):
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"SkyReels V2 requires the native library {name}")


@cache
def _native_library():
    path = _library_path("libtrtmc_model_skyreels_v2.so")
    library = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    initialize = library.trtmc_skyreels_register_precision_kernels
    initialize.argtypes = []
    initialize.restype = ctypes.c_char_p
    error = initialize()
    if error:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    return library


@cache
def _attention_workspace(queries, keys):
    workspace = _native_library().trtmc_skyreels_attention_workspace
    workspace.argtypes = [ctypes.c_int64, ctypes.c_int64]
    workspace.restype = ctypes.c_int64
    size = workspace(queries, keys)
    if size < 0:
        raise RuntimeError(f"Could not plan SkyReels V2 attention for {queries} × {keys} tokens")
    # A nonempty workspace is passed as a tensor by the BYOK bridge.
    return max(1, size)


@cache
def _bridge():
    return _library_path("libtrtmc_byok_tvm_ffi.so")


def add_precision_layer(graph, kind, inputs, name):
    _native_library()
    bytes_needed = (
        _attention_workspace(inputs[0].shape[2], inputs[1].shape[2]) if kind == "attention" else 0
    )
    (result,) = add_kernel(
        graph.net,
        plugin_library=_bridge(),
        kernel_name=f"skyreels_v2.{kind}",
        inputs=inputs,
        output_specs=[{"dims": "same_as_input_0", "dtype": "bfloat16"}],
        workspace_bytes=bytes_needed,
    )
    result.name = name
    return result
