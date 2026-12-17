# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the fixed-shape ResNet-18 classifier with the TensorRT network API."""

import json

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter


def _validate(request: BuildRequest) -> None:
    if (request.family, request.task, request.backend, request.precision) != (
        "private_resnet18",
        "classification",
        "trt",
        "fp32",
    ):
        raise ValueError("private_resnet18 requires FP32 classification on the trt backend")
    if (
        request.max_batch_size != 1
        or request.image_height not in (None, 224)
        or request.image_width not in (None, 224)
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization is not None
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.dynamic_kv_cache
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("private_resnet18 supports one 224x224 image on a single device")

    config = json.loads((request.model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = config.get("pretrained_cfg")
    if (
        config.get("model_type") != request.family
        or config.get("architecture") != "resnet18"
        or config.get("num_classes") != 1000
        or not isinstance(cfg, dict)
        or cfg.get("input_size") != [3, 224, 224]
        or cfg.get("tag") != "a1_in1k"
        or cfg.get("mean") != [0.485, 0.456, 0.406]
        or cfg.get("std") != [0.229, 0.224, 0.225]
    ):
        raise ValueError("Expected ResNet-18 with 1000 classes and ImageNet RGB normalization")


def build(request: BuildRequest, writer: BundleWriter) -> None:
    _validate(request)

    import tensorrt as trt
    import torch
    from safetensors.torch import load_file
    from torchvision.models import resnet18

    state = load_file(request.model_dir / "model.safetensors", device="cpu")
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in state.values()):
        raise ValueError("Expected FP32 checkpoint weights")
    model = resnet18(weights=None).cpu().float().eval()
    model.load_state_dict(state, strict=True)
    del state

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)

    # TensorRT borrows the buffers, including the folded parameters, until serialization.
    buffers = []

    def weights(tensor):
        array = tensor.detach().contiguous().numpy()
        buffers.append(array)
        return trt.Weights(array)

    def conv_bn(x, conv, bn):
        # All convolutions in torchvision ResNet-18 are bias-free and followed by BN.
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        kernel = conv.weight * scale[:, None, None, None]
        bias = bn.bias - bn.running_mean * scale
        layer = network.add_convolution_nd(
            x, conv.out_channels, conv.kernel_size, weights(kernel), weights(bias)
        )
        layer.stride_nd = conv.stride
        layer.padding_nd = conv.padding
        return layer.get_output(0)

    def relu(x):
        return network.add_activation(x, trt.ActivationType.RELU).get_output(0)

    def add(x, y):
        return network.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    with torch.no_grad():
        pixels = network.add_input("pixels", trt.float32, (1, 3, 224, 224))
        x = relu(conv_bn(pixels, model.conv1, model.bn1))
        pool = network.add_pooling_nd(x, trt.PoolingType.MAX, (3, 3))
        pool.stride_nd = (2, 2)
        pool.padding_nd = (1, 1)
        x = pool.get_output(0)

        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                skip = x
                if block.downsample is not None:
                    skip = conv_bn(x, block.downsample[0], block.downsample[1])
                x = relu(conv_bn(x, block.conv1, block.bn1))
                x = conv_bn(x, block.conv2, block.bn2)
                x = relu(add(x, skip))

        # Reduce H and W, leaving [batch, channels] for the linear classifier.
        features = network.add_reduce(x, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), False)
        fc = model.fc
        matrix = network.add_constant((fc.out_features, fc.in_features), weights(fc.weight))
        bias = network.add_constant((1, fc.out_features), weights(fc.bias))
        scores = network.add_matrix_multiply(
            features.get_output(0),
            trt.MatrixOperation.NONE,
            matrix.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        )
        logits = add(scores.get_output(0), bias.get_output(0))
        logits.name = "logits"
        network.mark_output(logits)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize resnet18.plan")
    writer.set_header(family=request.family, task=request.task, backend=request.backend)
    writer.add_bytes("resnet18.plan", bytes(plan))
