# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and variant tests for families/neomme/support.py."""

from __future__ import annotations

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.neomme.support import describe


def test_neomme_model_support() -> None:
    meta = ModelMetadata(
        config={"model_type": "neomme", "architectures": ["NeoMMEModel"], "tie_word_embeddings": True},
        model_index={},
    )
    family, support = resolve_family(meta)
    assert family == "neomme"
    assert support.default_task == "image_to_token_features"
    assert support.default_precision == "bf16"
    assert support.tasks == (
        "image_to_token_features",
        "text_to_token_features",
        "masked_text_to_token_scores",
    )
    assert tuple((v.precision, v.quantization) for v in support.variants) == (
        ("bf16", None),
        ("fp16", None),
        ("fp32", None),
    )


def test_neomme_untied_encoder_omits_mlm_task() -> None:
    meta = ModelMetadata(
        config={"model_type": "neomme", "architectures": ["NeoMMEModel"], "tie_word_embeddings": False},
        model_index={},
    )
    support = describe(meta)
    assert support is not None
    assert support.default_task == "image_to_token_features"
    assert support.tasks == ("image_to_token_features", "text_to_token_features")


def test_neomme_for_masked_lm_defaults_to_mlm() -> None:
    meta = ModelMetadata(
        config={"model_type": "neomme", "architectures": ["NeoMMEForMaskedLM"]},
        model_index={},
    )
    support = describe(meta)
    assert support is not None
    assert support.default_task == "masked_text_to_token_scores"
    assert "image_to_token_features" in support.tasks
    assert "text_to_token_features" in support.tasks


def test_neomme_rejects_retrieval_and_other_models() -> None:
    retrieval = ModelMetadata(
        config={"model_type": "neomme", "architectures": ["NeoMMEForRetrieval"]},
        model_index={},
    )
    assert describe(retrieval) is None

    diffusers_pipe = ModelMetadata(
        config={"model_type": "neomme"},
        model_index={"_class_name": "SomePipeline"},
    )
    assert describe(diffusers_pipe) is None

    mismatch = ModelMetadata(
        config={"model_type": "bert", "architectures": ["NeoMMEModel"]},
        model_index={},
    )
    assert describe(mismatch) is None

    empty = ModelMetadata(config={}, model_index={})
    assert describe(empty) is None
