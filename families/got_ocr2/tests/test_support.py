# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.got_ocr2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize("identity", [
    {"model_type": "got_ocr2"},
    {"architectures": ["GotOcr2ForConditionalGeneration"]},
])
def test_resolve_got_ocr2(identity):
    family, support = resolve_family(ModelMetadata(config=identity, model_index={}))
    assert family == "got_ocr2"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp32"


def test_qwen2_is_not_got_ocr2():
    metadata = ModelMetadata(config={"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}, model_index={})
    assert describe(metadata) is None
