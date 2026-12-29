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


def encoder_reference(checkpoint, image):
    """Resized RGB bytes and FP32 backbone features for references/encoder_features.npz."""
    import numpy as np
    import torch
    import transformers
    from transformers import SLANeXtForTableRecognition, SLANeXtImageProcessor

    with Image.open(image) as opened:
        rgb = opened.convert("RGB")
    processor = SLANeXtImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = SLANeXtForTableRecognition.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32
    ).eval()
    pixels = processor(images=rgb, return_tensors="pt")["pixel_values"]
    long_side = max(rgb.size)
    height = max(1, round(rgb.height * 512 / long_side))
    width = max(1, round(rgb.width * 512 / long_side))
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None] * np.float32(255)
    std = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None] * np.float32(255)
    resized = np.rint(pixels[0, :, :height, :width].numpy() * std + mean).astype(np.uint8)
    rebuilt = np.zeros_like(pixels[0].numpy())
    rebuilt[:, :height, :width] = (resized - mean) / std
    assert np.array_equal(rebuilt, pixels[0].numpy())
    with torch.inference_mode():
        features = model.backbone(pixels).last_hidden_state[0].numpy()
    # FP16 storage adds a relative error of about 2e-4.
    return resized, features.astype(np.float16), transformers.__version__
