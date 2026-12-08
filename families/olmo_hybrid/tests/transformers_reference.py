# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Transformers reference, launched in a separate interpreter by the E2E test."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, OlmoHybridForCausalLM, __version__


def run(model_dir: Path, prompt: str, max_new: int, device: str) -> dict:
    if __version__ != "5.8.1":
        raise RuntimeError(f"Expected Transformers 5.8.1, got {__version__}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = OlmoHybridForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().to(device)
    if model.model.rotary_emb is not None:
        raise RuntimeError("Expected the NoPE reference checkpoint")
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False)
    input_ids = inputs.input_ids.to(device)
    tokens = []
    cache = None
    with torch.inference_mode():
        for _ in range(max_new):
            output = model(input_ids=input_ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
            cache = output.past_key_values
            input_ids = output.logits.argmax(dim=-1)
            token = input_ids.item()
            tokens.append(token)
            if token == tokenizer.eos_token_id:
                break
    return {"text": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "token_ids": tokens}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("max_new_tokens", type=int)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir, args.prompt_file.read_bytes().decode("utf-8"),
                         args.max_new_tokens, args.device)))
