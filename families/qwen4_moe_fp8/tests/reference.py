# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the frozen reference with the pinned official Transformers release."""

import argparse
import json
from pathlib import Path

from .inputs import make_image, pixel_digest


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.26.0" or args.snapshot.name != manifest["hf_revision"]:
        raise ValueError("Use Transformers 5.26.0 and the manifest's immutable HF snapshot")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.snapshot, device_map={"": "cuda:0"}, local_files_only=True, attn_implementation="eager"
    ).eval()
    answers = {}
    for case in manifest["testcases"]:
        image = make_image(args.output.parent, case)
        content = [{"type": "text", "text": case["prompt"]}]
        if image is not None:
            content.insert(0, {"type": "image", "image": str(image)})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = inputs.to("cuda:0")
        with torch.inference_mode():
            sequences = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
                top_k=None,
                top_p=None,
            )
        tokens = sequences[0, inputs.input_ids.shape[1] :].tolist()
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
        if text.strip().casefold() != case["expected"].casefold():
            raise RuntimeError(f"Official reference failed {case['name']}: {text!r}")
        answers[case["name"]] = {
            "prompt": case["prompt"],
            "max_new_tokens": case["max_new_tokens"],
            "image_pixels_crc32": pixel_digest(image),
            "reference_text": text,
            "reference_ids": tokens,
        }
    data = {
        "hf_revision": manifest["hf_revision"],
        "transformers": transformers.__version__,
        "cases": answers,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
