# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the published Transformers model and processor in the reference environment."""

import json
import sys
from pathlib import Path


def main(checkpoint: Path, image_path: Path, output: Path) -> None:
    import torch
    from PIL import Image
    from transformers import PPOCRV6SmallRecImageProcessor, PPOCRV6TinyRecForTextRecognition

    torch.set_num_threads(2)
    processor = PPOCRV6SmallRecImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model, info = PPOCRV6TinyRecForTextRecognition.from_pretrained(
        checkpoint, use_safetensors=True, local_files_only=True, output_loading_info=True
    )
    missing = [key for key in info["missing_keys"] if not key.endswith(".num_batches_tracked")]
    if missing or info["unexpected_keys"] or info["mismatched_keys"]:
        raise ValueError(f"reference did not load the exact checkpoint: {info}")
    with Image.open(image_path) as source:
        inputs = processor(images=source.convert("RGB"), return_tensors="pt")
    model.eval()
    with torch.inference_mode():
        prediction = model(**inputs)
    text = processor.post_process_text_recognition(prediction)[0]["text"]
    ids = prediction.last_hidden_state.argmax(dim=-1)[0]
    keep = ids.ne(0)
    keep[1:] &= ids[1:].ne(ids[:-1])
    output.write_text(
        json.dumps({"text": text, "token_ids": ids[keep].tolist()}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
