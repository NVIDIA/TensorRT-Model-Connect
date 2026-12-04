# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small family-local TensorRT executor for precision regression tests."""

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cuda
from families.minimax_m3.graph import Graph


class Runner:
    def __init__(self, definition):
        self.logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        settings = builder.create_builder_config()
        settings.clear_flag(trt.BuilderFlag.TF32)
        settings.builder_optimization_level = 1
        settings.max_aux_streams = 0
        settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        profile = builder.create_optimization_profile()
        graph = Graph(network, profile, 128)
        for name, value in definition(graph).items():
            value.name = name
            network.mark_output(value)
        settings.add_optimization_profile(profile)
        self.plan = builder.build_serialized_network(network, settings)
        assert self.plan is not None
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.plan)
        self.context = self.engine.create_execution_context()

    def __call__(self, **inputs):
        arrays = {k: np.ascontiguousarray(v) for k, v in inputs.items()}
        for name, value in arrays.items():
            assert self.context.set_input_shape(name, value.shape)
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if name not in arrays:
                arrays[name] = np.empty(
                    self.context.get_tensor_shape(name),
                    dtype=trt.nptype(self.engine.get_tensor_dtype(name)),
                )
        pointers = {}
        try:
            for name, value in arrays.items():
                status, pointer = cuda.cudaMalloc(value.nbytes)
                assert int(status) == 0
                pointers[name] = pointer
                assert self.context.set_tensor_address(name, pointer)
                if name in inputs:
                    assert (
                        int(
                            cuda.cudaMemcpy(
                                pointer,
                                value.ctypes.data,
                                value.nbytes,
                                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                            )[0]
                        )
                        == 0
                    )
            assert self.context.execute_async_v3(0)
            for name, value in arrays.items():
                if name not in inputs:
                    assert (
                        int(
                            cuda.cudaMemcpy(
                                value.ctypes.data,
                                pointers[name],
                                value.nbytes,
                                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                            )[0]
                        )
                        == 0
                    )
            return {k: v for k, v in arrays.items() if k not in inputs}
        finally:
            free_statuses = [int(cuda.cudaFree(pointer)[0]) for pointer in pointers.values()]
            assert all(status == 0 for status in free_statuses), free_statuses
