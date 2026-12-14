# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.inkling.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_pinned_checkpoint_exposes_owned_task():
    metadata = ModelMetadata({"model_type": "inkling_mm_model", "architectures": ["InklingForConditionalGeneration"]}, {})
    family, support = resolve_family(metadata)
    assert family == "inkling"
    assert support.default_task == "image_audio_text_to_text"
    assert support.default_precision == "bf16"
    other = ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})
    assert describe(other) is None
