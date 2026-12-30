# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the two checked-in references with Transformers 5.16.0 and PyTorch."""

import argparse
import zlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


REVISION = "fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40"
CASES = (
    ("blue-moon.png", "Read the words in this image. Output only the words.", 12),
    ("red-circle.png", "What color is the circle? Answer in one word.", 8),
    # The first 16 tokens of a long answer, for the FP8 cases.
    ("blue-moon.png", "Describe this image in detail.", 16),
    ("red-circle.png", "Describe this image in detail.", 16),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if transformers.__version__ != "5.16.0" or args.snapshot.name != REVISION:
        raise SystemExit(f"Requires Transformers 5.16.0 and snapshot {REVISION}")

    data = Path(__file__).parent / "data"
    processor = AutoProcessor.from_pretrained(args.snapshot, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            args.snapshot, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .to(args.device)
    )
    records = []
    for name, prompt, max_new_tokens in CASES:
        path = data / name
        image = Image.open(path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(args.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated_ids = generated[0, inputs.input_ids.shape[1] :].tolist()
        records.append(
            {
                "image": name,
                "image_crc32": zlib.crc32(path.read_bytes()),
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "prompt_token_ids": inputs.input_ids[0].tolist(),
                "ids": generated_ids,
                "text": processor.decode(generated_ids, skip_special_tokens=True),
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "revision": REVISION,
                "transformers": transformers.__version__,
                "torch": str(torch.__version__),
                "device": args.device,
                "precision": "bf16",
                "cases": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
