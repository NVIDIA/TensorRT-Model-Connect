# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and variant-declaration tests for MGP-STR."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, resolve_family

from families.mgp_str.support import describe


def test_support_claims_mgp_str_model_types_and_architectures() -> None:
    for cfg in (
        {"model_type": "mgp-str", "architectures": ["MGPSTRModel"]},
        {"model_type": "mgp-str", "architectures": ["MgpstrForSceneTextRecognition"]},
        {"model_type": "mgp_str"},
        {"architectures": ["MgpstrForSceneTextRecognition"]},
        {"architectures": ["MGPSTRModel"]},
    ):
        meta = ModelMetadata(config=cfg, model_index={}, files=("config.json",))
        support = describe(meta)
        assert support is not None
        assert support.tasks == ("images_text_to_text",)
        assert support.default_task == "images_text_to_text"
        assert support.default_precision == "fp32"
        assert support.variants == (
            Variant(precision="fp32"),
            Variant(precision="fp16"),
            Variant(precision="bf16"),
        )
        owner, resolved = resolve_family(meta, requested_family="mgp_str")
        assert owner == "mgp_str"
        assert resolved == support


def test_support_auto_discovery_selects_mgp_str_without_requested_family() -> None:
    for cfg in (
        {"model_type": "mgp-str", "architectures": ["MGPSTRModel"]},
        {"architectures": ["MgpstrForSceneTextRecognition"]},
        {"architectures": ["MGPSTRModel"]},
    ):
        meta = ModelMetadata(config=cfg, model_index={}, files=("config.json",))
        owner, _ = resolve_family(meta)
        assert owner == "mgp_str"


def test_support_ignores_unrelated_models() -> None:
    for cfg in (
        {"model_type": "vit", "architectures": ["ViTForImageClassification"]},
        {"model_type": "vision-encoder-decoder", "architectures": ["VisionEncoderDecoderModel"]},
        {},
    ):
        meta = ModelMetadata(config=cfg, model_index={}, files=("config.json",))
        assert describe(meta) is None
