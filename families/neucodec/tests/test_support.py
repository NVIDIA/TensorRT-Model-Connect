# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.neucodec.support import describe


def test_neucodec_has_one_owner_and_a_decode_task():
    family, support = resolve_family(ModelMetadata({"model_type": "neucodec"}, {}))
    assert family == "neucodec"
    assert support.tasks == ("audio_codebook_tokens_to_audio",)
    assert support.default_task == "audio_codebook_tokens_to_audio"
    assert support.default_precision == "fp32"


def test_other_codecs_are_not_claimed():
    for name in ("xcodec2", "xcodec", "higgs_audio_v2_tokenizer", "dac", "encodec"):
        assert describe(ModelMetadata({"model_type": name}, {})) is None
