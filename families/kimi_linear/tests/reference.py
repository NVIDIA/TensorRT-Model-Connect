# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned official oracle in a process with a bounded CUDA lifetime."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    directory, case_path, output_path = map(Path, sys.argv[1:])
    case = json.loads(case_path.read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True)

    def documentation(obj=None, **kwargs):
        return obj if obj is not None else lambda value: value

    # Transformers 4.57.1's documentation generator cannot format the pinned
    # PEP 604 annotations. Every model computation and generation method is kept.
    with patch("transformers.utils.auto_docstring", documentation):
        reference = AutoModelForCausalLM.from_pretrained(
            directory,
            dtype=torch.float16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
            attn_implementation="eager",
        ).eval()
    reference.set_attn_implementation("eager")
    assert reference.config._attn_implementation == "eager"
    expected = []
    for prompt in case["prompts"]:
        inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to("cuda")
        with torch.no_grad():
            generated = reference.generate(
                **inputs, do_sample=False, use_cache=False, max_new_tokens=case["max_new_tokens"]
            )
        ids = generated[0, inputs["input_ids"].shape[1] :].tolist()
        expected.append(dict(token_ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True)))
        print(f"Official KimiLinear: {expected[-1]!r}", flush=True)
    output_path.write_text(json.dumps(expected))


if __name__ == "__main__":
    main()
