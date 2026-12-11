# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the PP-DocLayoutV2-L inference topology before using checkpoint tensors."""

import json
import math

INPUT_SIZE = 800
QUERIES = 300
CLASSES = 25
ORDER_CLASSES = 20


def _equal(expected, actual):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _equal(left, right) for left, right in zip(expected, actual, strict=True)
        )
    return actual == expected


def _check_fields(config, expected, source):
    if not isinstance(config, dict):
        raise ValueError(f"{source} must be an object")
    for name, value in expected.items():
        if name not in config or not _equal(value, config[name]):
            raise ValueError(f"{source}.{name} must equal {value!r}")


def validate_config(config, processor):
    _check_fields(
        config,
        {
            "model_type": "pp_doclayout_v2",
            "architectures": ["PPDocLayoutV2ForObjectDetection"],
            "d_model": 256,
            "decoder_layers": 6,
            "decoder_attention_heads": 8,
            "decoder_n_points": 4,
            "decoder_ffn_dim": 1024,
            "decoder_activation_function": "relu",
            "decoder_in_channels": [256, 256, 256],
            "num_feature_levels": 3,
            "feat_strides": [8, 16, 32],
            "num_queries": QUERIES,
            "encoder_layers": 1,
            "encoder_hidden_dim": 256,
            "encoder_attention_heads": 8,
            "encoder_ffn_dim": 1024,
            "encoder_in_channels": [512, 1024, 2048],
            "encoder_activation_function": "gelu",
            "activation_function": "silu",
            "encode_proj_layers": [2],
            "positional_encoding_temperature": 10000,
            "hidden_expansion": 1.0,
            "batch_norm_eps": 1e-5,
            "layer_norm_eps": 1e-5,
            "normalize_before": False,
            "anchor_image_size": None,
            "eval_size": None,
            "learn_initial_query": False,
        },
        "config",
    )
    backbone_source = {
        "use_timm_backbone": False,
        "use_pretrained_backbone": False,
        "backbone": None,
        "backbone_kwargs": None,
    }
    _check_fields(backbone_source | config, backbone_source, "config")
    backbone = config.get("backbone_config")
    _check_fields(
        backbone,
        {
            "model_type": "hgnet_v2",
            "arch": "L",
            "return_idx": [1, 2, 3],
            "out_features": ["stage2", "stage3", "stage4"],
        },
        "backbone_config",
    )
    # The pinned Transformers HGNetV2 config supplies these defaults when absent.
    graph_defaults = {
        "hidden_act": "relu",
        "out_indices": [2, 3, 4],
        "depths": [3, 4, 6, 3],
        "hidden_sizes": [256, 512, 1024, 2048],
        "num_channels": 3,
        "stem_channels": [3, 32, 48],
        "stem_strides": [2, 1, 1, 2, 1],
        "stage_in_channels": [48, 128, 512, 1024],
        "stage_mid_channels": [48, 96, 192, 384],
        "stage_out_channels": [128, 512, 1024, 2048],
        "stage_num_blocks": [1, 1, 3, 1],
        "stage_downsample": [False, True, True, True],
        "stage_downsample_strides": [2, 2, 2, 2],
        "stage_light_block": [False, False, True, True],
        "stage_kernel_size": [3, 3, 5, 5],
        "stage_numb_of_layers": [6, 6, 6, 6],
        "use_learnable_affine_block": False,
    }
    _check_fields(graph_defaults | backbone, graph_defaults, "backbone_config")
    _check_fields(
        config.get("reading_order_config"),
        {
            "hidden_size": 512,
            "num_attention_heads": 8,
            "intermediate_size": 2048,
            "num_hidden_layers": 6,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 514,
            "max_2d_position_embeddings": 1024,
            "type_vocab_size": 1,
            "vocab_size": 4,
            "start_token_id": 0,
            "pad_token_id": 1,
            "end_token_id": 2,
            "pred_token_id": 3,
            "coordinate_size": 171,
            "shape_size": 170,
            "num_classes": ORDER_CLASSES,
            "relation_bias_embed_dim": 16,
            "relation_bias_theta": 10000,
            "relation_bias_scale": 100,
            "global_pointer_head_size": 64,
            "has_relative_attention_bias": False,
            "has_spatial_attention_bias": True,
            "tril_mask": True,
        },
        "reading_order_config",
    )
    _check_fields(
        processor,
        {
            "image_processor_type": "PPDocLayoutV2ImageProcessor",
            "do_resize": True,
            "resample": 3,
            "do_rescale": True,
            "rescale_factor": 1 / 255,
            "do_normalize": True,
            "image_mean": [0, 0, 0],
            "image_std": [1, 1, 1],
        },
        "preprocessor_config",
    )
    _check_fields(processor.get("size"), {"height": INPUT_SIZE, "width": INPUT_SIZE}, "size")

    labels = config.get("id2label")
    label_keys = [str(index) for index in range(CLASSES)]
    if (
        not isinstance(labels, dict)
        or set(labels) != set(label_keys)
        or any(
            not isinstance(label, str) or not label or "\0" in label for label in labels.values()
        )
    ):
        raise ValueError("id2label must map all 25 class IDs to nonempty labels")
    class_order = config.get("class_order")
    if (
        not isinstance(class_order, list)
        or len(class_order) != CLASSES
        or any(type(label) is not int or not 0 <= label < ORDER_CLASSES for label in class_order)
    ):
        raise ValueError("class_order must map every detector class to a reading-order class")
    thresholds = config.get("class_thresholds")
    if (
        not isinstance(thresholds, list)
        or len(thresholds) != CLASSES
        or any(
            type(score) not in (int, float) or not 0 <= score <= 1 or not math.isfinite(score)
            for score in thresholds
        )
    ):
        raise ValueError("class_thresholds must contain a probability for each detector class")
    return {
        "labels": [labels[key] for key in label_keys],
        "class_order": class_order,
        "class_thresholds": thresholds,
    }


def load_config(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key in {path.name}: {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def relation_frequencies():
    """Fixed inverse frequencies for the reading-order geometry embedding."""
    return tuple(10000.0 ** (-index / 4) for index in range(8))
