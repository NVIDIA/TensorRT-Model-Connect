# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a fixed-shape 1x3x224x224 timm/resnet18.a1_in1k TensorRT FP32 classifier."""

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.family != "private_resnet18" or request.task != "classification":
        raise ValueError("private_resnet18 supports classification only")
    if request.precision != "fp32" or request.backend != "trt" or request.max_batch_size != 1:
        raise ValueError("private_resnet18 requires FP32, backend trt and batch size 1")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("private_resnet18 requires a single device")
    if (
        request.quantization
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.max_sequence_length
        or (request.image_height and request.image_height != 224)
        or (request.image_width and request.image_width != 224)
        or request.video_num_frames
        or request.mtp_seq_len
        or request.graph_transform is not None
    ):
        raise ValueError("private_resnet18 supports only 224x224 without additional model options")

    import io
    import json
    import torch
    from torchvision import models
    from safetensors.torch import load_file
    import tensorrt as trt

    config = json.loads((request.model_dir / "config.json").read_text())
    cfg = config["pretrained_cfg"]
    if not (
        config.get("model_type") == request.family
        and config["architecture"] == "resnet18"
        and config["num_classes"] == 1000
        and cfg["input_size"] == [3, 224, 224]
        and cfg.get("tag") == "a1_in1k"
        and cfg["mean"] == [0.485, 0.456, 0.406]
        and cfg["std"] == [0.229, 0.224, 0.225]
    ):
        raise ValueError("expected timm/resnet18.a1_in1k with ImageNet RGB normalization")

    model = models.resnet18(weights=None)
    state = load_file(request.model_dir / "model.safetensors")
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in state.values()):
        raise ValueError("FP32 required for all floating-point parameters")
    model.load_state_dict(state, strict=True)
    model.eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 224, 224),
        buffer,
        opset_version=17,
        dynamo=False,
        input_names=["pixels"],
        output_names=["logits"],
    )
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(buffer.getvalue()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    build_config = builder.create_builder_config()
    build_config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build resnet18.plan")
    writer.set_header(family=request.family, task=request.task, backend=request.backend)
    writer.add_bytes("resnet18.plan", bytes(plan))
