# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert the published RetinaFace checker to a fixed-frame TensorRT plan."""

from pathlib import Path
from tempfile import TemporaryDirectory


def build_face_detector(weights_path: Path, height: int, width: int, *, verbose: bool) -> bytes:
    import tensorrt as trt
    import torch
    from retinaface.data import cfg_re50
    from retinaface.models.retinaface import RetinaFace

    model = RetinaFace(cfg={**cfg_re50, "pretrain": False}, phase="test")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    stripped = {key.removeprefix("module."): value for key, value in state.items()}
    if len(state) != len(stripped):
        raise ValueError("Duplicate RetinaFace checkpoint key after prefix removal")
    model.load_state_dict(stripped, strict=True)
    model.eval()

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    with TemporaryDirectory(prefix="cosmos-face-") as temp:
        path = Path(temp) / "face.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (torch.zeros(1, 3, height, width, dtype=torch.float32),),
                path,
                input_names=["image"],
                output_names=["locations", "confidence", "landmarks"],
                opset_version=17,
                dynamo=False,
            )
        if not parser.parse_from_file(str(path)):
            details = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT could not parse the RetinaFace checker: {details}")
        for index in range(network.num_outputs):
            tensor = network.get_output(index)
            if tensor.name == "landmarks":
                network.unmark_output(tensor)
                break
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT failed to build the RetinaFace checker")
        return bytes(plan)
