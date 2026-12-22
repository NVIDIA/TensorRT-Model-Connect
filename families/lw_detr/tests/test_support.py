# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for LW-DETR family support resolution."""

from types import SimpleNamespace

from families.lw_detr.support import describe, supports_config


def _valid_config():
    return {
        "model_type": "lw_detr",
        "architectures": ["LwDetrForObjectDetection"],
        "use_timm_backbone": False,
        "use_pretrained_backbone": False,
        "backbone": None,
        "backbone_kwargs": None,
        "projector_scale_factors": [1.0],
        "activation_function": "silu",
        "decoder_activation_function": "relu",
        "attention_bias": True,
        "backbone_config": {
            "model_type": "lw_detr_vit",
            "num_channels": 3,
            "hidden_act": "gelu",
            "qkv_bias": True,
            "use_absolute_position_embeddings": True,
            "num_windows": 16,
        },
    }


def test_describes_lw_detr_image_to_boxes_fp16_default():
    support = describe(SimpleNamespace(config=_valid_config()))
    assert support is not None
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"
    assert support.default_precision == "fp16"
    assert [variant.precision for variant in support.variants] == ["fp16", "fp32"]


def test_omitted_optional_fields_follow_defaults_and_require_scale_factors():
    minimal = {
        "model_type": "lw_detr",
        "architectures": ["LwDetrForObjectDetection"],
        "projector_scale_factors": [1.0],
    }
    assert supports_config(minimal) is True
    # HF default projector_scale_factors is empty [], which has 0 feature levels and must fail
    minimal.pop("projector_scale_factors")
    assert supports_config(minimal) is False


def test_rejects_wrong_architecture_or_unsupported_options():
    for mutator in (
        lambda c: c.__setitem__("model_type", "rf_detr"),
        lambda c: c.__setitem__("architectures", ["LwDetrModel"]),
        lambda c: c.__setitem__("use_timm_backbone", True),
        lambda c: c.__setitem__("backbone", "resnet50"),
        lambda c: c.__setitem__("projector_scale_factors", [0.25]),
        lambda c: c.__setitem__("projector_scale_factors", [10**400]),
        lambda c: c.__setitem__("projector_scale_factors", [True]),
        lambda c: c.__setitem__("activation_function", "mish"),
        lambda c: c.__setitem__("activation_function", ["silu"]),
        lambda c: c.__setitem__("decoder_activation_function", "tanh"),
        lambda c: c.__setitem__("decoder_activation_function", {"name": "relu"}),
        lambda c: c.__setitem__("attention_bias", 1),
        lambda c: c["backbone_config"].__setitem__("model_type", "vit"),
        lambda c: c["backbone_config"].__setitem__("hidden_act", ["gelu"]),
        lambda c: c["backbone_config"].__setitem__("num_channels", 4),
        lambda c: c["backbone_config"].__setitem__("num_windows", 12),
        lambda c: c["backbone_config"].__setitem__("qkv_bias", 1),
    ):
        cfg = _valid_config()
        mutator(cfg)
        assert supports_config(cfg) is False
        assert describe(SimpleNamespace(config=cfg)) is None
