# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.clvp.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_clvp_declares_text_to_speech():
    metadata = ModelMetadata(
        config={"model_type": "clvp", "architectures": ["ClvpModelForConditionalGeneration"]},
        model_index={},
        files=("config.json", "pytorch_model.bin"),
    )
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_to_speech"
    assert support.tasks == ("text_to_speech",)
    assert support.default_precision == "fp32"


def test_clvp_does_not_claim_a_standalone_speech_decoder():
    metadata = ModelMetadata(
        config={"model_type": "clvp_decoder", "architectures": ["ClvpForCausalLM"]},
        model_index={},
        files=("config.json", "pytorch_model.bin"),
    )
    assert describe(metadata) is None
