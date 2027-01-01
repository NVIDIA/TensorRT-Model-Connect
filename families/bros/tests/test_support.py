# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.bros.support import describe


def test_document_owner():
    family, support = resolve_family(ModelMetadata(config={"model_type": "bros"}, model_index={}))
    assert family == "bros" and support.default_task == "document_tokens_to_token_and_pooled_features"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "bert"}, model_index={})) is None
