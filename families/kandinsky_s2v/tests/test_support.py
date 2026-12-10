# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.kandinsky_s2v.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_exact_modular_pipeline_resolves_to_complete_clip_token_features():
    metadata = ModelMetadata({}, {"_class_name": "KandinskyS2VDistilledModularPipeline"})
    family, support = resolve_family(metadata)
    assert family == "kandinsky_s2v" and support.default_task == "text_to_token_features"
    assert describe(ModelMetadata({}, {"_class_name": "OtherPipeline"})) is None
