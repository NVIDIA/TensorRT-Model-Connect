# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.evolla.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_protein_generation_has_an_explicit_task():
    support = describe(ModelMetadata(config={"model_type": "EvollaModel"}, model_index={}))
    assert (
        support.tasks == ("protein_text_to_text",)
        and support.default_task == "protein_text_to_text"
        and support.default_precision == "fp16"
    )


def test_generic_language_models_are_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "llama"}, model_index={})) is None
