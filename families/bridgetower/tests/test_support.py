# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity and Task ownership tests for BridgeTower."""

from __future__ import annotations

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

EXPECTED_TASKS = (
    "image_text_to_embedding",
    "image_to_embedding",
    "text_to_embedding",
    "text_image_to_relevance",
)


def test_resolves_by_model_type() -> None:
    family, support = resolve_family(ModelMetadata(config={"model_type": "bridgetower"}, model_index={}))
    assert family == "bridgetower"
    assert support.tasks == EXPECTED_TASKS
    assert support.default_task == "text_image_to_relevance"
    assert support.default_precision == "fp16"
    assert [(v.precision, v.quantization) for v in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_resolves_by_architecture() -> None:
    for arch in (
        "BridgeTowerModel",
        "BridgeTowerForContrastiveLearning",
        "BridgeTowerForImageAndTextRetrieval",
        "BridgeTowerForMaskedLM",
    ):
        family, support = resolve_family(
            ModelMetadata(config={"architectures": [arch]}, model_index={})
        )
        assert family == "bridgetower"
        assert support.default_task == "text_image_to_relevance"


def test_resolves_official_checkpoint_without_top_level_model_type() -> None:
    metadata = ModelMetadata(
        config={
            "hidden_size": 1024,
            "num_hidden_layers": 6,
            "text_config": {"architectures": ["BridgeTowerTextModel"], "hidden_size": 1024},
            "vision_config": {"architectures": ["BridgeTowerVisionModel"], "hidden_size": 1024},
        },
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "bridgetower"
    assert support.tasks == EXPECTED_TASKS


def test_does_not_claim_partial_or_unrelated_metadata() -> None:
    from families.bridgetower.support import describe

    assert describe(ModelMetadata(config={"model_type": "roberta"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "vilt"}, model_index={})) is None
    assert (
        describe(
            ModelMetadata(
                config={
                    "text_config": {"architectures": ["BridgeTowerTextModel"]},
                    "vision_config": {"architectures": ["CLIPVisionModel"]},
                },
                model_index={},
            )
        )
        is None
    )
    assert (
        describe(
            ModelMetadata(
                config={
                    "model_type": "other",
                    "text_config": {"architectures": ["BridgeTowerTextModel"]},
                    "vision_config": {"architectures": ["BridgeTowerVisionModel"]},
                },
                model_index={},
            )
        )
        is None
    )
