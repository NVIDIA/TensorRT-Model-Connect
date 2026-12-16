# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cuda


def checked(result):
    assert result[0] == cuda.cudaError_t.cudaSuccess, result[0]
    return result[1:]


def execute(plan, spectrum):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    output = np.empty(tuple(engine.get_tensor_shape("raw")), dtype=np.float32)
    spectrum = np.ascontiguousarray(spectrum, dtype=np.float32)
    pointers = []
    try:
        for array, name in [(spectrum, "spectrum"), (output, "raw")]:
            (pointer,) = checked(cuda.cudaMalloc(array.nbytes))
            pointers.append(pointer)
            assert context.set_tensor_address(name, pointer)
        checked(
            cuda.cudaMemcpy(
                pointers[0],
                spectrum.ctypes.data,
                spectrum.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
            )
        )
        assert context.execute_async_v3(0)
        checked(cuda.cudaDeviceSynchronize())
        checked(
            cuda.cudaMemcpy(
                output.ctypes.data,
                pointers[1],
                output.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            )
        )
    finally:
        for pointer in pointers:
            checked(cuda.cudaFree(pointer))
    return output
