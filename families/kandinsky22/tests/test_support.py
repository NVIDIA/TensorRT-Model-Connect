# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.kandinsky22.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_exact_decoder_metadata_selects_its_embedding_task():
    support = describe(
        ModelMetadata(config={}, model_index={"_class_name": "KandinskyV22Pipeline"})
    )
    assert support.tasks == ("embedding_to_image",) and support.default_task == "embedding_to_image"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_other_pipeline_is_not_recognized():
    assert (
        describe(ModelMetadata(config={}, model_index={"_class_name": "KandinskyV22PriorPipeline"}))
        is None
    )
