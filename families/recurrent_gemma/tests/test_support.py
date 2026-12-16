# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_resolves_checkpoint_to_bf16_text_continuation():
    metadata = ModelMetadata(
        config={
            "model_type": "recurrent_gemma",
            "architectures": ["RecurrentGemmaForCausalLM"],
        },
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "recurrent_gemma"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
