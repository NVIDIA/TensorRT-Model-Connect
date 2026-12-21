# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the official CPU detector and reading-order model from a cached snapshot."""

import json
import sys
from pathlib import Path


def main(checkpoint: Path, image_path: Path, output: Path) -> None:
    import torch
    from PIL import Image
    from transformers import PPDocLayoutV2ForObjectDetection, PPDocLayoutV2ImageProcessor

    torch.set_num_threads(4)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    processor = PPDocLayoutV2ImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model, loading = PPDocLayoutV2ForObjectDetection.from_pretrained(
        checkpoint, use_safetensors=True, local_files_only=True, output_loading_info=True
    )
    missing = [key for key in loading["missing_keys"] if not key.endswith(".num_batches_tracked")]
    if missing or loading["unexpected_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"PP-DocLayoutV2 reference checkpoint load mismatch: {loading}")
    model.eval()
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        (detected,) = processor.post_process_object_detection(
            model(**inputs), target_sizes=[(image.height, image.width)]
        )
    results = [
        {"box": box, "score": score, "label": label, "order": rank}
        for box, score, label, rank in zip(
            *(detected[key].tolist() for key in ("boxes", "scores", "labels", "order_seq")),
            strict=True,
        )
    ]
    output.write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(argument) for argument in sys.argv[1:]))
