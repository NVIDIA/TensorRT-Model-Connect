# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.modernbert_decoder.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_ettin_decoder_resolves_without_claiming_generation():
    metadata = ModelMetadata(
        {"model_type": "modernbert-decoder", "architectures": ["ModernBertDecoderForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "modernbert_decoder"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }
    assert describe(ModelMetadata(dict(metadata.config, model_type="modernbert"), {})) is None
