# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the official Transformers model in the isolated E2E environment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Exaone4_5_ForConditionalGeneration


def _model(checkpoint):
    return Exaone4_5_ForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda"},
    ).eval()


def teacher_forced():
    """Greedy BF16 continuations of text prompts and the logits that chose each token."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["teacher-forced"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("max_new_tokens", type=int)
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = _model(args.checkpoint)
    arrays = {}
    with torch.inference_mode():
        for index, prompt in enumerate(args.prompts):
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to("cuda")
            prompt_ids = inputs["input_ids"][0].tolist()
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True
            )
            tokens = generated[0, len(prompt_ids) :].tolist()
            ids = torch.tensor([prompt_ids + tokens[:-1]], device="cuda")
            logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1 :].float().cpu()
            arrays[f"prompt_{index}"] = np.asarray(prompt_ids, dtype=np.int64)
            arrays[f"tokens_{index}"] = np.asarray(tokens, dtype=np.int64)
            arrays[f"logits_{index}"] = logits.numpy()
    np.savez(args.output, **arrays)
    print(json.dumps({"prompts": len(args.prompts), "output": str(args.output)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("max_new_tokens", type=int)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
        images_kwargs={"size": {"shortest_edge": 3136, "longest_edge": 802816}},
    )
    model = _model(args.checkpoint)
    with torch.inference_mode():
        result = model.generate(
            **inputs.to("cuda"), max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True
        )
    ids = result[0, inputs["input_ids"].shape[1] :].tolist()
    print(json.dumps({"token_ids": ids, "text": processor.decode(ids, skip_special_tokens=True)}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["teacher-forced"]:
        teacher_forced()
    else:
        main()
