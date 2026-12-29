# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family test execution of the exact TensorRT engine bytes."""


class Plan:
    """One deserialized engine, executed many times."""

    def __init__(self, plan):
        import tensorrt as trt

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def __call__(self, inputs):
        import torch
        import tensorrt as trt

        types = {trt.float32: torch.float32, trt.int32: torch.int32}
        tensors = {name: value.contiguous().cuda() for name, value in inputs.items()}
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = types[self.engine.get_tensor_dtype(name)]
                outputs[name] = torch.empty(shape, dtype=dtype, device="cuda")
        tensors.update(outputs)
        for name, value in tensors.items():
            assert self.context.set_tensor_address(name, value.data_ptr())
        assert self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: value.cpu() for name, value in outputs.items()}


def bundle_plan(path, name="text.plan"):
    import json
    import struct

    with path.open("rb") as file:
        assert file.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", file.read(8))[0]
        assert 0 < size <= 100 * 1024 * 1024
        header = json.loads(file.read(size))
        section = header["sections"][name]
        file.seek(16 + size + section["offset"])
        plan = file.read(section["length"])
        assert len(plan) == section["length"]
        return plan
