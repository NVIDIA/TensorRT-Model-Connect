# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family resolution and Task ownership without builder or runtime dependencies."""

from families.gpt_bigcode.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_gpt_bigcode_resolves_one_text_continuation_owner():
    metadata = ModelMetadata(
        config={"model_type": "gpt_bigcode", "architectures": ["GPTBigCodeForCausalLM"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "gpt_bigcode"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"


def test_other_architectures_are_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "starcoder2", "architectures": ["Starcoder2ForCausalLM"]},
        model_index={},
    )
    assert describe(metadata) is None
