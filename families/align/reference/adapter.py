# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ALIGN relevance using the checkpoint's joint image-text processor."""


class Adapter:
    def __init__(self, spec, host):
        from transformers import AlignModel, AlignProcessor

        self.spec, self.host = spec, host
        self.processor = AlignProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = AlignModel.from_pretrained(spec.model, **spec.model_kwargs(), device_map=spec.device_map).eval()

    def invoke(self, request, artifact_base):
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        queries = list(self.host.required(request, "queries"))
        inputs = self.processor(text=queries, images=image, truncation=True, return_tensors="pt")
        inputs = inputs.to(self.spec.device)
        scores, model_ms = self.host.timed(lambda: self.model(**inputs).logits_per_image[0])
        values = scores.float().tolist()
        return self.host.invocation(
            {"scored_pairs": len(values), "scores": values, "queries": queries, "top_class": int(scores.argmax())},
            model_ms,
        )
