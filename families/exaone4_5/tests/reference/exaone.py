# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the official Transformers model in the isolated E2E environment."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Exaone4_5_ForConditionalGeneration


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
    model = Exaone4_5_ForConditionalGeneration.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda"},
    ).eval()
    with torch.inference_mode():
        result = model.generate(
            **inputs.to("cuda"), max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True
        )
    ids = result[0, inputs["input_ids"].shape[1] :].tolist()
    print(json.dumps({"token_ids": ids, "text": processor.decode(ids, skip_special_tokens=True)}))


if __name__ == "__main__":
    main()
