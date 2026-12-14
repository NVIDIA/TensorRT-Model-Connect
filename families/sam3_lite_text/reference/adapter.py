# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sam3LiteText instance segmentation at the bundle's fixed 1008-pixel input size."""


class Adapter:
    def __init__(self, spec, host):
        from transformers import Sam3LiteTextModel, Sam3Processor

        self.spec, self.host = spec, host
        self.processor = Sam3Processor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = Sam3LiteTextModel.from_pretrained(
            spec.model, attn_implementation="eager", device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()

    def invoke(self, request, artifact_base):
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        if image.size != (1008, 1008):
            raise self.host.Error("Sam3LiteText requires a 1008 by 1008 RGB image")
        prompt = str(self.host.required(request, "prompt"))
        batch = self.processor(images=image, text=prompt, return_tensors="pt").to(self.spec.device)
        outputs, model_ms = self.host.timed(lambda: self.model(
            pixel_values=batch.pixel_values, input_ids=batch.input_ids, attention_mask=batch.attention_mask,
        ))
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=0.3, mask_threshold=0.5, target_sizes=[(1008, 1008)],
        )[0]
        masks = result["masks"]
        return self.host.invocation({
            "segmented_images": 1, "num_masks": len(masks), "height": 1008, "width": 1008,
            "mask_kind": "binary", "masks": masks.flatten().tolist(),
            "iou_scores": result["scores"].tolist(), "boxes": result["boxes"].tolist(),
        }, model_ms)
