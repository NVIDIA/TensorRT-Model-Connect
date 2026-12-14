# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Microsoft's original implementation independently of the export graph."""

import json
from pathlib import Path
import sys

import torch
from PIL import Image, __version__ as pillow_version
from transformers import AutoModelForCausalLM, AutoProcessor


def main():
    path, limit, *images = sys.argv[1:]
    if pillow_version != "13.0.0":
        raise RuntimeError(f"Florence-2 reference resize requires Pillow 13.0.0, got {pillow_version}")
    for name in ("configuration_florence2.py", "modeling_florence2.py", "processing_florence2.py"):
        if not (Path(path) / name).is_file():
            raise ValueError(f"Expected the pinned Microsoft Florence-2 snapshot to contain {name}")
    torch.set_num_threads(6)
    # This adapter runs against the locally staged, pinned Microsoft snapshot.
    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info[name] for name in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise RuntimeError(f"Checkpoint weights did not load exactly: {info}")
    model.eval()
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    results = []
    for image in images:
        with Image.open(image) as source:
            inputs = processor(text="<CAPTION>", images=source.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(limit),
                use_cache=False,
            )[0]
        results.append(
            {
                "image": Path(image).name,
                "token_ids": output[1:].tolist(),
                "text": processor.decode(
                    output, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
