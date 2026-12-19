# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_vaultgemma_resolves_to_its_own_text_continuation_family():
    metadata = ModelMetadata(
        {"model_type": "vaultgemma", "architectures": ["VaultGemmaForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "vaultgemma"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
