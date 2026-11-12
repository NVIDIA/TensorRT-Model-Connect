# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind the family's reduction precision islands through the public BYOK API."""

import ctypes
from functools import lru_cache
from pathlib import Path

from tensorrt_model_connect.byok import add_kernel


@lru_cache(maxsize=None)
def _load(root=None):
    if root is None:
        # Resolve through the standard native loader, exactly as other native
        # dependencies. Model policy does not read environment/profile switches.
        library = ctypes.CDLL("libtrtmc_byok_tvm_ffi.so", mode=ctypes.RTLD_GLOBAL)

        class Location(ctypes.Structure):
            _fields_ = [
                ("filename", ctypes.c_char_p),
                ("base", ctypes.c_void_p),
                ("symbol", ctypes.c_char_p),
                ("address", ctypes.c_void_p),
            ]

        location = Location()
        dladdr = ctypes.CDLL(None).dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(Location)]
        dladdr.restype = ctypes.c_int
        if not dladdr(
            ctypes.cast(library.trtmc_load_byok_kernel, ctypes.c_void_p), ctypes.byref(location)
        ):
            raise RuntimeError("Cannot locate the MiniMax native BYOK bridge")
        root = Path(location.filename.decode()).resolve().parent
    bridge = root / "libtrtmc_byok_tvm_ffi.so"
    kernel = root / "libtrtmc_minimax_m3_precision.so"
    for path in (bridge, kernel):
        if not path.is_file():
            raise FileNotFoundError(f"minimax_m3 native BYOK dependency is missing: {path}")
    library = ctypes.CDLL(str(bridge), mode=ctypes.RTLD_GLOBAL)
    library.trtmc_load_byok_kernel.argtypes = [ctypes.c_char_p] * 3
    library.trtmc_load_byok_kernel.restype = ctypes.c_char_p
    for exported, name in (
        ("run", "gemma_norm"),
        ("merge", "moe_merge"),
        ("scores", "router_scores"),
        ("attention", "causal_attention"),
        ("nv_input", "nv_input"),
        ("rope", "rope"),
        ("routing_weights", "router_weights"),
    ):
        error = library.trtmc_load_byok_kernel(
            str(kernel).encode(), exported.encode(), ("minimax_m3." + name).encode()
        )
        if error:
            raise RuntimeError(error.decode())
    return bridge, library


def add_precision_kernel(network, name, inputs):
    bridge, _owner = _load()
    (result,) = add_kernel(
        network,
        plugin_library=bridge,
        kernel_name="minimax_m3." + name,
        inputs=inputs,
        output_specs=[{"dims": "same_as_input_0", "dtype": "float32"}],
    )
    return result


def add_normalization(network, hidden, weight):
    return add_precision_kernel(network, "gemma_norm", [hidden, weight])


def add_merge(network, residual, shared, values, weights):
    return add_precision_kernel(network, "moe_merge", [residual, shared, values, weights])


def add_nv_input(network, hidden):
    bridge, _owner = _load()
    return add_kernel(
        network,
        plugin_library=bridge,
        kernel_name="minimax_m3.nv_input",
        inputs=[hidden],
        output_specs=[{"dims": "same_as_input_0", "dtype": "float32"}] * 2,
    )
