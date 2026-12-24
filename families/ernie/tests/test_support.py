# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support resolution tests for the ERNIE family."""

from families.ernie.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_ernie_model_resolves_to_single_owner():
    metadata = ModelMetadata({"model_type": "ernie", "architectures": ["ErnieModel"]}, {})
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_to_embedding"
    assert support.tasks == (
        "text_to_embedding",
        "text_to_pooled_features",
        "text_to_token_features",
    )
    assert support.default_precision == "fp16"
    variants = {(variant.precision, variant.quantization or "none") for variant in support.variants}
    assert variants == {("fp16", "none"), ("fp32", "none"), ("fp16", "fp8")}
    family, resolved = resolve_family(metadata)
    assert family == "ernie"
    assert resolved == support


def test_ernie_rejects_other_heads_and_model_types():
    for config in (
        {"model_type": "ernie", "architectures": ["ErnieForSequenceClassification"]},
        {"model_type": "ernie", "architectures": ["ErnieForMaskedLM"]},
        {"model_type": "ernie", "architectures": []},
        {"model_type": "ernie", "architectures": "ErnieModel"},
        {"model_type": "ernie", "architecture": "ErnieModel"},
        {"model_type": "bert", "architectures": ["ErnieModel"]},
        {"model_type": "ernie4_5_moe", "architectures": ["Ernie4_5_MoeForCausalLM"]},
    ):
        assert describe(ModelMetadata(config, {})) is None
