# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.zoedepth.model import build, Graph
from tools.variant_coverage import covers_variant


def test_rejects_unsupported_precision_and_image_profile(tmp_path):
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "model.bundle", "zoedepth", "monocular_depth", "bf16"
            ),
            None,
        )
    with pytest.raises(ValueError, match="384x512"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "model.bundle",
                "zoedepth",
                "monocular_depth",
                "fp32",
                image_height=512,
            ),
            None,
        )


def test_missing_checkpoint_weights_cannot_be_initialized():
    with pytest.raises(ValueError, match="missing backbone"):
        Graph(None, {}).weight("backbone.embeddings.cls_token")


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_tiny_model_matches_upstream(tmp_path, precision):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from families.zoedepth.tests.math_check import check_stages

    check_stages(tmp_path, precision)
