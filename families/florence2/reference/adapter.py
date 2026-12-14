# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Microsoft's original implementation independently of the export graph."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from PIL import Image, __version__ as pillow_version
from transformers import AutoModelForCausalLM, AutoProcessor


SOURCE_HASHES = {
    "configuration_florence2.py": "de2e45a975b3582de05d2f4d963a3e9f9a3d20dccf78d28e0052932a0be93bdf",
    "modeling_florence2.py": "5162bf465e61b6e29cc113a467630ec3cb56ed8e4d46eb6207157f10fb9b8a24",
    "processing_florence2.py": "f146023a507c009f425a49ee39aa037f4f25c64e14336e3e4f3f1d7377a68e98",
}


def main():
    path, limit, *images = sys.argv[1:]
    if pillow_version != "13.0.0":
        raise RuntimeError(f"Florence-2 reference resize requires Pillow 13.0.0, got {pillow_version}")
    for name, digest in SOURCE_HASHES.items():
        if sha256((Path(path) / name).read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Expected the original Microsoft Florence-2 reference source for {name}"
            )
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
