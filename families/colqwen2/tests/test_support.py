# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.colqwen2.support import describe


def test_exact_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "colqwen2"}, model_index={})
    )
    assert family == "colqwen2" and support.default_task == "image_to_retrieval_vectors"
    assert support.tasks == ("image_to_retrieval_vectors", "text_to_token_features", "multi_vector_retrieval")
    assert describe(ModelMetadata(config={"model_type": "qwen2_vl"}, model_index={})) is None
