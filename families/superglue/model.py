# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build SuperGlue's dense detector and masked matching networks."""

import io
import json
from pathlib import Path

from .support import TASK

HEIGHT, WIDTH, MAX_POINTS = 480, 640, 2048


def _load(root):
    from transformers import SuperGlueForKeypointMatching

    model, info = SuperGlueForKeypointMatching.from_pretrained(
        root,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if any(info[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys")):
        raise ValueError(f"SuperGlue checkpoint does not match the graph: {info}")
    detector = model.keypoint_detector.config
    if (
        detector.model_type,
        detector.keypoint_threshold,
        detector.max_keypoints,
        detector.border_removal_distance,
        detector.descriptor_decoder_dim,
    ) != ("superpoint", 0.005, -1, 4, 256):
        raise ValueError("Unsupported SuperGlue SuperPoint detector profile")
    return model.eval()


def _networks(model):
    import torch

    class Detector(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, images):
            features = self.detector.encoder(images)[0]
            heatmap = self.detector.keypoint_decoder._get_pixel_scores(features)
            decoder = self.detector.descriptor_decoder
            dense = decoder.conv_descriptor_b(
                torch.nn.functional.relu(decoder.conv_descriptor_a(features))
            )
            return heatmap, torch.nn.functional.normalize(dense, p=2, dim=1)

    class Matcher(torch.nn.Module):
        def __init__(self, matching_model):
            super().__init__()
            self.model = matching_model

        def forward(self, points, descriptors, scores, mask):
            matches, confidence, _, _ = self.model._match_image_pair(
                points,
                descriptors,
                scores,
                HEIGHT,
                WIDTH,
                mask=mask.to(torch.bool),
            )
            return matches.to(torch.int32), confidence

    def export(module, inputs, names, outputs, shapes=None):
        graph = io.BytesIO()
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                inputs,
                graph,
                input_names=names,
                output_names=outputs,
                opset_version=18,
                dynamo=True,
                external_data=False,
                dynamic_shapes=shapes,
            )
        return graph.getvalue()

    names = ["points", "descriptors", "scores", "mask"]
    count = torch.export.Dim("points", min=1, max=MAX_POINTS)
    sizes = (1, 2, 40)
    return (
        export(
            Detector(model.keypoint_detector),
            (torch.zeros((2, 1, HEIGHT, WIDTH)),),
            ["images"],
            ["heatmap", "grid"],
        ),
        export(
            Matcher(model),
            (
                torch.zeros((*sizes, 2)),
                torch.zeros((*sizes, 256)),
                torch.zeros(sizes),
                torch.ones(sizes, dtype=torch.int32),
            ),
            names,
            ["matches", "confidence"],
            tuple({2: count} for _ in names),
        ),
    )


def _plan(builder, logger, graph, dynamic):
    import tensorrt as trt

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"SuperGlue ONNX import failed: {errors}")
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 << 30)
    if dynamic:
        profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            shapes = [(1, 2, n, *tuple(tensor.shape[3:])) for n in (1, 384, MAX_POINTS)]
            profile.set_shape(tensor.name, *shapes)
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not add SuperGlue optimization profile")
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("SuperGlue TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != TASK or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("SuperGlue requires FP32 TensorRT keypoint matching")
    if request.dynamic_kv_cache:
        raise NotImplementedError("superglue does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.image_height not in (None, HEIGHT)
        or request.image_width not in (None, WIDTH)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("SuperGlue requires one image pair at 480 by 640")
    root = Path(request.model_dir)
    processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    if processor.get("size") != {"height": HEIGHT, "width": WIDTH} or not processor.get(
        "do_grayscale"
    ):
        raise ValueError("SuperGlue requires the checkpoint's grayscale processor profile")

    import tensorrt as trt

    detector, matcher = _networks(_load(root))
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    writer.set_header(family="superglue", task=request.task, backend=request.backend)
    writer.add_bytes("detector.plan", _plan(builder, logger, detector, dynamic=False))
    writer.add_bytes("matcher.plan", _plan(builder, logger, matcher, dynamic=True))
