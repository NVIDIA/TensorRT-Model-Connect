# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add the family CUDA precision kernels as native TensorRT layers."""

import ctypes
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np
import tensorrt as trt
from tensorrt_model_connect.build import cmake_prefixes

_LIBRARY = "libtrtmc_model_minimax_m3.so"
# Serialized operation IDs defined in runtime/precision.cu.
_OPERATIONS = {
    "gemma_norm": 0,
    "moe_merge": 1,
    "router_scores": 2,
    "causal_attention": 3,
    "nv_input": 4,
    "rope": 5,
    "router_weights": 6,
}


def _model_library():
    roots = cmake_prefixes()
    try:
        installed = metadata.distribution("tensorrt-model-connect")
    except metadata.PackageNotFoundError:
        pass
    else:
        roots.append(Path(installed.locate_file("tensorrt_model_connect/bin")))
    for root in roots:
        library = root / _LIBRARY
        if library.is_file():
            return library.resolve()
    raise FileNotFoundError(
        f"MiniMax M3 requires {_LIBRARY}. Install the native wheel or include "
        "the native build directory in CMAKE_PREFIX_PATH."
    )


@lru_cache(maxsize=None)
def _load(path):
    library = ctypes.CDLL(str(path))
    try:
        initialize = library.trtmc_minimax_m3_initialize_precision
    except AttributeError as error:
        raise RuntimeError("MiniMax M3 requires a matching native model library") from error
    initialize.argtypes = []
    initialize.restype = ctypes.c_char_p
    if error := initialize():
        raise RuntimeError(error.decode())
    return library


def _add_precision_layer(network, name, inputs):
    _load(_model_library())
    creator = trt.get_plugin_registry().get_creator("MiniMaxM3Precision", "1", "")
    if creator is None:
        raise RuntimeError("MiniMax M3 TensorRT precision plugin is not registered")
    operation = np.array([_OPERATIONS[name]], dtype=np.int32)
    fields = trt.PluginFieldCollection(
        [trt.PluginField("operation", operation, trt.PluginFieldType.INT32)]
    )
    plugin = creator.create_plugin("minimax_m3_" + name, fields, trt.TensorRTPhase.BUILD)
    if plugin is None:
        raise RuntimeError(f"MiniMax M3 could not create its {name} CUDA plugin")
    layer = network.add_plugin_v3(inputs, [], plugin)
    if layer is None:
        raise RuntimeError(f"MiniMax M3 could not add its {name} CUDA plugin")
    return layer


def add_precision_kernel(network, name, inputs):
    return _add_precision_layer(network, name, inputs).get_output(0)


def add_normalization(network, hidden, weight):
    return add_precision_kernel(network, "gemma_norm", [hidden, weight])


def add_merge(network, residual, shared, values, weights):
    return add_precision_kernel(network, "moe_merge", [residual, shared, values, weights])


def add_nv_input(network, hidden):
    layer = _add_precision_layer(network, "nv_input", [hidden])
    return layer.get_output(0), layer.get_output(1)
