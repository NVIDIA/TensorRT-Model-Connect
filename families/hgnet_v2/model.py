# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the HGNet-V2 B4 feature pyramid from an FP32 checkpoint."""

import json
from pathlib import Path

TASK = "image_to_spatial_features"
IMAGE_SIZE = 640
STAGES = (
    # Input, middle and output channels, block count, kernel, depthwise blocks.
    (64, 64, 128, 1, 3, False),
    (128, 128, 512, 2, 3, False),
    (512, 256, 1024, 5, 5, True),
    (1024, 512, 2048, 2, 5, True),
)
LAYERS_PER_BLOCK = 6


def _read_object(path):
    def unique_keys(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError(f"{path.name} contains duplicate key {name!r}")
            result[name] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _same_json_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_json_value(item, value) for item, value in zip(actual, expected, strict=True)
        )
    return actual == expected


def _validate_fields(config, expected):
    for name, value in expected.items():
        if not _same_json_value(config.get(name), value):
            raise ValueError(f"HGNetV2 checkpoint has unsupported {name}")


def _validate_config(root):
    model = _read_object(root / "config.json")
    _validate_fields(
        model,
        {
            "model_type": "hgnet_v2",
            "architectures": ["HGNetV2Backbone"],
            "num_channels": 3,
            "stem_channels": [3, 32, 64],
            "hidden_act": "relu",
            "use_learnable_affine_block": False,
            "out_features": ["stage2", "stage3", "stage4"],
            "out_indices": [2, 3, 4],
            "stage_numb_of_layers": [LAYERS_PER_BLOCK] * len(STAGES),
            "stage_downsample": [False, True, True, True],
            **{
                name: list(values)
                for name, values in zip(
                    (
                        "stage_in_channels",
                        "stage_mid_channels",
                        "stage_out_channels",
                        "stage_num_blocks",
                        "stage_kernel_size",
                        "stage_light_block",
                    ),
                    zip(*STAGES, strict=True),
                    strict=True,
                )
            },
        },
    )
    processor = _read_object(root / "preprocessor_config.json")
    _validate_fields(
        processor,
        {
            "image_processor_type": "RTDetrImageProcessor",
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "do_pad": False,
            "resample": 2,
            "rescale_factor": 1 / 255,
            "size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        },
    )


def build(request, writer):
    if (request.task, request.backend, request.precision) != (TASK, "trt", "fp32"):
        raise ValueError("HGNetV2 requires the FP32 TensorRT spatial-feature task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("hgnet_v2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("hgnet_v2 does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError(
            "HGNetV2 expects one image on one GPU without language or quantization options"
        )
    if request.image_height not in (None, IMAGE_SIZE) or request.image_width not in (
        None,
        IMAGE_SIZE,
    ):
        raise ValueError("HGNetV2 requires the checkpoint's 640x640 processor size")

    root = Path(request.model_dir)
    _validate_config(root)

    from .network import build_plan

    plan = build_plan(root / "model.safetensors", verbose=request.verbose)
    writer.set_header(family="hgnet_v2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
