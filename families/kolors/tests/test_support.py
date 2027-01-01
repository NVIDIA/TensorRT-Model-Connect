# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.kolors.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_exact_pipeline_resolves_to_chatglm_token_features():
    metadata = ModelMetadata({}, {"_class_name": "KolorsPipeline"})
    family, support = resolve_family(metadata)
    assert family == "kolors" and support.default_task == "text_to_token_features"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata({}, {"_class_name": "OtherPipeline"})) is None
