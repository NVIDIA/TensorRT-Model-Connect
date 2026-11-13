# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the checkpoint's revision-pinned published Python reference."""


def reference_config(model_dir):
    import transformers
    from transformers import AutoConfig

    if transformers.__version__ != "4.41.2":
        raise RuntimeError("MiniCPM3 reference requires tests/requirements.txt in an isolated environment")
    return AutoConfig.from_pretrained(model_dir, trust_remote_code=True)


def reference_model(model_dir):
    import torch
    from transformers import AutoModelForCausalLM

    reference_config(model_dir)
    return AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32,
        trust_remote_code=True, attn_implementation="eager").cuda().eval()
