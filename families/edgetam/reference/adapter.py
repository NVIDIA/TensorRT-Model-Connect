# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EdgeTAM point masks using the checkpoint's FP32 ONNX graphs on CPU."""

from pathlib import Path

import numpy as np


class Adapter:
    def __init__(self, spec, host):
        import onnxruntime
        from huggingface_hub import snapshot_download
        from transformers import Sam2ImageProcessorFast

        if spec.precision != "fp32" or spec.mode != "eager":
            raise ValueError("EdgeTAM's CPU ONNX reference requires eager FP32")
        self.host = host
        path = Path(spec.model)
        if not path.is_dir():
            path = Path(snapshot_download(repo_id=spec.model, revision=spec.revision, local_files_only=True))
        self.processor = Sam2ImageProcessorFast.from_pretrained(path, local_files_only=True)
        self.encoder = onnxruntime.InferenceSession(
            str(path / "onnx/vision_encoder.onnx"), providers=["CPUExecutionProvider"],
        )
        self.decoder = onnxruntime.InferenceSession(
            str(path / "onnx/prompt_encoder_mask_decoder.onnx"), providers=["CPUExecutionProvider"],
        )

    def invoke(self, request, artifact_base):
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        values = self.processor(images=image, return_tensors="pt")["pixel_values"].numpy()
        x = float(self.host.required(request, "point_x"))
        y = float(self.host.required(request, "point_y"))
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise self.host.Error("EdgeTAM point coordinates must be in [0, 1]")
        # The typed worker floors normalized points to original image pixels before the model resize.
        x_pixel, y_pixel = int(x * image.width), int(y * image.height)
        points = np.array(
            [[[[1024 * x_pixel / image.width, 1024 * y_pixel / image.height]]]], dtype=np.float32,
        )
        labels = np.array([[[int(request.get("is_foreground", True))]]], dtype=np.int64)

        def infer():
            embeddings = self.encoder.run(None, {"pixel_values": values})
            return self.decoder.run(None, {
                "input_points": points, "input_labels": labels, "input_boxes": np.zeros((1, 0, 4), dtype=np.float32),
                **{f"image_embeddings.{index}": value for index, value in enumerate(embeddings)},
            })

        (scores, logits, _), model_ms = self.host.timed(infer)
        masks = self.processor.post_process_masks(
            torch.from_numpy(logits), original_sizes=[[image.height, image.width]], binarize=False,
        )[0][0]
        return self.host.invocation({
            "segmented_images": 1, "num_masks": len(masks), "height": image.height, "width": image.width,
            "mask_kind": "logits", "masks": masks.flatten().tolist(), "iou_scores": scores[0, 0].tolist(),
        }, model_ms, reference_device="cpu")
