# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.fun_asr_nano.support import describe


def test_transcription_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "fun_asr_nano"}, model_index={})
    )
    assert family == "fun_asr_nano" and support.default_task == "transcription"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "qwen3"}, model_index={})) is None
