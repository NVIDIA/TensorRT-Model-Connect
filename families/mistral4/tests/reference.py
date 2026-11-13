# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmodified complete source model, lossless BF16 storage and FP32 arithmetic."""

import argparse
import json
from pathlib import Path
import torch


def enable_fp32_offload(model):
    from accelerate import cpu_offload
    from diffusers.hooks.layerwise_casting import apply_layerwise_casting_hook

    cpu_offload(model, execution_device=torch.device("cuda:0"), offload_buffers=False)
    for module in model.modules():
        if list(module.parameters(recurse=False)):
            if any(list(child.parameters()) for child in module.children()):
                raise RuntimeError("mistral4 reference casting boundary has parameterized children")
            apply_layerwise_casting_hook(module, torch.bfloat16, torch.float32, False)


def main():
    from transformers import AutoTokenizer
    from transformers.models.mistral4.modeling_mistral4 import Mistral4ForCausalLM
    from transformers.utils import logging

    logging.set_verbosity_error()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, info = Mistral4ForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="eager",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError("mistral4 source model failed to load all language weights")
    model.eval()
    enable_fp32_offload(model)
    observed = []

    def check_dtype(module, inputs, output):
        if output.logits.dtype != torch.float32:
            raise RuntimeError("mistral4 reference logits are not FP32")
        observed.append(True)

    model.register_forward_hook(check_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, fix_mistral_regex=True
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": data["prompt"]}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        complete = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=data["max_new_tokens"],
            do_sample=False,
            num_beams=1,
            use_cache=False,
            logits_to_keep=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    tokens = complete[0, len(ids) :].tolist()
    if not observed:
        raise RuntimeError("mistral4 original reference did not execute")
    args.output.write_text(
        json.dumps(
            {
                "token_ids": tokens,
                "text": tokenizer.decode(
                    tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
