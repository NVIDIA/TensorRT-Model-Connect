# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution of an MPT TensorRT plan for direct logits comparison."""


def engine_logits(plan, prompt_ids):
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    prefix = torch.tensor(prompt_ids, dtype=torch.int32, device="cuda")
    assert context.set_input_shape("token_ids", tuple(prefix.shape))
    assert context.set_tensor_address("token_ids", prefix.data_ptr())
    logits = torch.empty(
        tuple(context.get_tensor_shape("logits")), dtype=torch.float32, device="cuda"
    )
    assert context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits.cpu()
