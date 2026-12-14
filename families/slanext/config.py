# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

IMAGE_SIZE = 512
VISION_TOWER = "backbone.vision_tower."
ATTENTION_CELL = "head.structure_attention_cell"
GENERATOR = "head.structure_generator"
FEATURE_COUNT = 256
HIDDEN_SIZE = 512
VOCAB_SIZE = 50
MAX_STEPS = 501
VISION = {
    "image_size": IMAGE_SIZE,
    "output_channels": 256,
    "num_channels": 3,
    "patch_size": 16,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-6,
    "attention_dropout": 0.0,
    "qkv_bias": True,
    "use_abs_pos": True,
    "use_rel_pos": True,
    "window_size": 14,
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "global_attn_indexes": [2, 5, 8, 11],
    "mlp_dim": 3072,
}
PROCESSOR = {
    "do_resize": True,
    "size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    "do_normalize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "do_pad": True,
}


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"SLANeXt configuration has a duplicate key: {key}")
        result[key] = value
    return result


def _read_object(path):
    result = json.loads(path.read_text(), object_pairs_hook=_json_object)
    if not isinstance(result, dict):
        raise ValueError(f"SLANeXt configuration must be a JSON object: {path.name}")
    return result


def _same_value(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same_value(item, target) for item, target in zip(value, expected)
        )
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same_value(value[key], target) for key, target in expected.items()
        )
    return value == expected


def check_config(directory):
    model = _read_object(directory / "config.json")
    expected = {
        "model_type": "slanext",
        "post_conv_in_channels": VISION["output_channels"],
        "post_conv_out_channels": HIDDEN_SIZE,
        "out_channels": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "max_text_length": MAX_STEPS - 1,
        "loc_reg_num": 8,
    }
    vision = model.get("vision_config", {})
    if (
        any(not _same_value(model.get(key), value) for key, value in expected.items())
        or model.get("architectures", ["SLANeXtForTableRecognition"])
        != ["SLANeXtForTableRecognition"]
        or not isinstance(vision, dict)
        or any(not _same_value(vision.get(key), value) for key, value in VISION.items())
    ):
        raise ValueError("SLANeXt checkpoint configuration has an unsupported topology")
    processor = _read_object(directory / "preprocessor_config.json")
    optional = {
        "image_processor_type": "SLANeXtImageProcessor",
        "do_convert_rgb": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "resample": 2,
        "pad_size": PROCESSOR["size"],
        "do_center_crop": False,
    }
    if any(not _same_value(processor.get(key), value) for key, value in PROCESSOR.items()) or any(
        not _same_value(processor.get(key, value), value) for key, value in optional.items()
    ):
        raise ValueError("SLANeXt requires the checkpoint's 512-pixel RGB image processor")
