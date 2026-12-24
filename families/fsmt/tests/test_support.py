# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.fsmt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_only_en_de_conditional_checkpoint_resolves():
    metadata = {
        "model_type": "fsmt",
        "architectures": ["FSMTForConditionalGeneration"],
        "langs": ["en", "de"],
    }
    support = describe(ModelMetadata(metadata, {}))
    assert support.default_task == "conditional_text_generation"
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]
    assert describe(ModelMetadata({**metadata, "architectures": ["FSMTModel"]}, {})) is None
    assert describe(ModelMetadata({**metadata, "langs": ["de", "en"]}, {})) is None
