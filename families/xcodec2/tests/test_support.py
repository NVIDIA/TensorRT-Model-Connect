# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.xcodec2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant, resolve_family


def test_original_xcodec2_checkpoint_resolves_to_the_decode_task():
    metadata = ModelMetadata({"model_type": "xcodec2", "architectures": ["XCodec2Model"]}, {})
    family, support = resolve_family(metadata)
    assert family == "xcodec2"
    assert support.tasks == ("audio_codebook_tokens_to_audio",)
    assert support.default_task == "audio_codebook_tokens_to_audio"
    assert support.default_precision == "fp16"
    assert support.variants == (Variant(precision="fp16"), Variant(precision="fp32"))


def test_transformers_conversion_and_original_xcodec_are_distinct():
    for model_type, architecture in (("xcodec2", "Xcodec2Model"), ("xcodec", "XcodecModel")):
        assert (
            describe(ModelMetadata({"model_type": model_type, "architectures": [architecture]}, {}))
            is None
        )
