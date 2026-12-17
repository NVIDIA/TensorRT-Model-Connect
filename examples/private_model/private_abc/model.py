# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Build the Linear(3, 2) projection from tiny.py."""
    if request.family != "private_abc" or request.task != "embedding":
        raise ValueError("private_abc supports only embedding")
    if request.precision != "fp32" or request.backend != "trt" or request.max_batch_size != 1:
        raise ValueError("private_abc requires FP32, backend trt and batch size 1")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("private_abc requires a single device")
    if (
        request.quantization
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.max_sequence_length
        or request.image_height
        or request.image_width
        or request.video_num_frames
        or request.mtp_seq_len
        or request.graph_transform is not None
    ):
        raise ValueError("private_abc does not support additional model options")

    import numpy as np
    from safetensors.numpy import load_file

    state = load_file(str(request.model_dir / "model.safetensors"))
    weight, bias = state["weight"], state["bias"]
    if (
        weight.shape != (2, 3)
        or bias.shape != (2,)
        or weight.dtype != np.float32
        or bias.dtype != np.float32
    ):
        raise ValueError("private_abc expects FP32 weight[2,3] and bias[2]")

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)

    counts = network.add_input("counts", trt.float32, (1, 3))
    w = network.add_constant(weight.shape, trt.Weights(weight)).get_output(0)
    b = network.add_constant((1, 2), trt.Weights(bias)).get_output(0)
    product = network.add_matrix_multiply(
        counts, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    values = network.add_elementwise(product, b, trt.ElementWiseOperation.SUM).get_output(0)
    values.name = "values"
    network.mark_output(values)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build projection.plan")
    writer.set_header(family=request.family, task=request.task, backend=request.backend)
    writer.add_bytes("projection.plan", bytes(plan))
