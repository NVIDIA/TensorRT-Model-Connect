# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_layoutlmv2_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "layoutlmv2"}, {}))
    assert family == "layoutlmv2"
    assert support.tasks == ("document_words_to_token_features",)
    assert support.default_task == "document_words_to_token_features"
    assert support.default_precision == "fp16"


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_builder_rejects_other_precisions(tmp_path, precision):
    from tensorrt_model_connect import BuildRequest

    from families.layoutlmv2.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "layoutlmv2.bundle",
        family="layoutlmv2",
        precision=precision,
        task="document_words_to_token_features",
    )
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build(request, None)
