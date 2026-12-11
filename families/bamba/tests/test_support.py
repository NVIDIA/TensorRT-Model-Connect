# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.bamba.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_causal_checkpoint_has_one_token_feature_owner():
    metadata = ModelMetadata(dict(model_type="bamba", architectures=["BambaForCausalLM"]), {})
    family, support = resolve_family(metadata)
    assert family == "bamba"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(model_type="bert", architectures=["BertModel"]), {})) is None
    assert describe(ModelMetadata(dict(model_type="bamba", architectures=["MambaForCausalLM"]), {})) is None
