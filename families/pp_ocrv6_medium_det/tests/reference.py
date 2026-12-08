# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the official detector and image processor in the isolated reference environment."""

import json
import sys
from pathlib import Path


def main(model_dir: Path, image_path: Path, output: Path) -> None:
    import torch
    from PIL import Image
    from transformers import PPOCRV5ServerDetImageProcessor, PPOCRV6MediumDetForObjectDetection

    torch.set_num_threads(4)
    image = Image.open(image_path).convert("RGB")
    processor = PPOCRV5ServerDetImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model, loading = PPOCRV6MediumDetForObjectDetection.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    missing = [key for key in loading["missing_keys"] if not key.endswith(".num_batches_tracked")]
    assert not missing and not loading["unexpected_keys"] and not loading["mismatched_keys"], (
        loading
    )
    model.eval()
    pixels = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        prediction = model(pixel_values=pixels["pixel_values"])
    detections = processor.post_process_object_detection(
        prediction,
        target_sizes=pixels["target_sizes"],
        threshold=0.2,
        box_threshold=0.45,
        max_candidates=3000,
        unclip_ratio=1.4,
    )[0]
    boxes = []
    for polygon, score, label in zip(
        detections["boxes"].tolist(),
        detections["scores"].tolist(),
        detections["labels"].tolist(),
        strict=True,
    ):
        xs, ys = zip(*polygon, strict=True)
        boxes.append({"box": [min(xs), min(ys), max(xs), max(ys)], "score": score, "label": label})
    output.write_text(json.dumps(boxes), encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(argument) for argument in sys.argv[1:]))
