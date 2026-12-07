# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.big_bird.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize(
    ("model_type", "architecture", "supported"),
    [
        ("big_bird", "BigBirdForPreTraining", True),
        ("big_bird", "BigBirdForMaskedLM", False),
        ("bigbird_pegasus", "BigBirdForPreTraining", False),
    ],
)
def test_checkpoint_identity(model_type, architecture, supported):
    result = describe(
        ModelMetadata({"model_type": model_type, "architectures": [architecture]}, {})
    )
    assert (result is not None) is supported
    if result is not None:
        assert result.tasks == ("text_prediction_positions_to_token_scores",)
        assert result.default_task == result.tasks[0]
        assert result.default_precision == "fp16"
        assert {(v.precision, v.quantization) for v in result.variants} == {
            ("fp16", None),
            ("fp32", None),
            ("fp16", "fp8"),
        }


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_build_refuses_other_precisions(precision):
    from types import SimpleNamespace

    from families.big_bird.model import build

    request = SimpleNamespace(
        task="text_prediction_positions_to_token_scores", backend="trt", precision=precision
    )
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, None)
