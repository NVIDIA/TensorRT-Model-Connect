# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the unchanged published model and original NATTEN operators."""
import sys
import numpy as np
import torch


def main():
    torch.set_num_threads(8)
    mode, source, destination = sys.argv[1:4]
    if mode == "logits":
        from PIL import Image
        from transformers import DinatForImageClassification, AutoImageProcessor
        checkpoint = source
        image = Image.open(sys.argv[4]).convert("RGB")
        model = DinatForImageClassification.from_pretrained(checkpoint, local_files_only=True).eval()
        processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        with torch.inference_mode():
            output = model(**processor(image, return_tensors="pt")).logits[0].numpy()
    elif mode == "neighborhood":
        from natten.functional import natten2dqkrpb, natten2dav
        with np.load(source) as data:
            q, k, v, bias = [torch.from_numpy(data[name]) for name in ("q", "k", "v", "bias")]
            kernel, dilation = int(data["kernel"]), int(data["dilation"])
        with torch.inference_mode():
            scores = natten2dqkrpb(q / q.shape[-1]**0.5, k, bias, kernel, dilation)
            output = natten2dav(scores.softmax(-1), v, kernel, dilation).numpy()
    else:
        raise ValueError("unknown reference operation")
    np.save(destination, output)


if __name__ == "__main__":
    main()
