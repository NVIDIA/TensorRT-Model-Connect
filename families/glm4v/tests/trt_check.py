# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family test execution of the exact TensorRT engine bytes."""


def execute(plan, inputs):
    import torch
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    tensors = {name: value.contiguous().cuda() for name, value in inputs.items()}
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
    tensors.update(outputs)
    for name, value in tensors.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu() for name, value in outputs.items()}


def bundle_plan(path):
    import json
    import struct

    with path.open("rb") as file:
        assert file.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", file.read(8))[0]
        assert 0 < size <= 100 * 1024 * 1024
        header = json.loads(file.read(size))
        section = header["sections"]["vision.plan"]
        file.seek(16 + size + section["offset"])
        plan = file.read(section["length"])
        assert len(plan) == section["length"]
        return plan
