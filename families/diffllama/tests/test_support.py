# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.diffllama.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_diffllama_resolves_without_claiming_cached_generation():
    metadata = ModelMetadata(
        {"model_type": "diffllama", "architectures": ["DiffLlamaForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "diffllama"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="llama"), {})) is None
