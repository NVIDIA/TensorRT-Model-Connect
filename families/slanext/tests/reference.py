# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline reference for greedy table structure recognition."""

from PIL import Image


def reference(checkpoint, image):
    import torch
    import transformers
    from transformers import SLANeXtForTableRecognition, SLANeXtImageProcessor

    with Image.open(image) as opened:
        rgb = opened.convert("RGB")
    processor = SLANeXtImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = SLANeXtForTableRecognition.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32
    ).eval()
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.inference_mode():
        output = model(**inputs)
        decoded = processor.post_process_table_recognition(output)
        ids = output.last_hidden_state[0].argmax(dim=-1).tolist()
    return {
        "text": "".join(decoded["structure"]),
        "token_ids": ids,
        "structure_score": decoded["structure_score"],
        "transformers_version": transformers.__version__,
        "precision": "fp32",
    }
