# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.sam3_lite_text.model import build
from families.sam3_lite_text.text_graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "bf16"}, "FP16 or FP32"),
        ({"image_width": 224}, "1008x1008"),
        ({"max_sequence_length": 64}, "32-token"),
    ):
        args = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="sam3_lite_text",
            task="text_prompted_segmentation",
            precision="fp32",
        )
        args.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**args), None)


def test_unsupported_quantization(tmp_path):
    args = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="sam3_lite_text",
        task="text_prompted_segmentation",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="fp8"):
        build(BuildRequest(**args), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing text_encoder"):
        Graph(None, {}).weight("text_encoder.embeddings.token_embedding.weight")
