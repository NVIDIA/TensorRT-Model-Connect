# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership of Mirage checkpoints."""

from families.mirage.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_mirage_model_type_and_archive_are_claimed() -> None:
    support = describe(
        ModelMetadata(config={"model_type": "mirage"}, model_index={}, files=("mirage.cact",))
    )
    assert support is not None
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp32"


def test_mirage_archive_alone_is_claimed() -> None:
    support = describe(ModelMetadata(config={}, model_index={}, files=("mirage.cact",)))
    assert support is not None
    assert support.default_task == "images_text_to_text"


def test_unrelated_checkpoints_are_not_claimed() -> None:
    for model_type in ("vit", "qwen2_vl", "trocr", "clip"):
        assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
        assert (
            describe(
                ModelMetadata(
                    config={"model_type": model_type}, model_index={}, files=("mirage.cact",)
                )
            )
            is None
        )
    assert describe(ModelMetadata(config={}, model_index={}, files=("model.safetensors",))) is None
