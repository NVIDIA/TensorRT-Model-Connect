# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the Transformers reference with the checkpoint's parameter precisions."""

from unittest.mock import patch


def load_reference_checkpoint(root, **placement):
    import torch
    from transformers import AutoConfig, FineGrainedFP8Config, MiMoV2FlashForCausalLM

    config = AutoConfig.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    quantization = FineGrainedFP8Config.from_dict(config.quantization_config)
    # The published BF16 head has no FP8 scale.
    quantization.modules_to_not_convert = list(quantization.modules_to_not_convert) + ["lm_head"]
    # Transformers casts ordinary parameters to BF16 when loading. Retain the
    # published FP32 router weights before the router's FP32 matmul.
    preserve_fp32 = [*MiMoV2FlashForCausalLM._keep_in_fp32_modules_strict, "gate.weight"]
    with patch.object(MiMoV2FlashForCausalLM, "_keep_in_fp32_modules_strict", preserve_fp32):
        return MiMoV2FlashForCausalLM.from_pretrained(
            root,
            dtype=torch.bfloat16,
            local_files_only=True,
            output_loading_info=True,
            attn_implementation="eager",
            quantization_config=quantization,
            **placement,
        )
