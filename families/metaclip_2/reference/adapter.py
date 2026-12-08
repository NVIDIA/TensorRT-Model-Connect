# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MetaCLIP 2 relevance using the checkpoint's 77-token context."""


class Adapter:
    def __init__(self, spec, host):
        from transformers import AutoTokenizer, CLIPImageProcessor, MetaClip2Model

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.processor = CLIPImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = MetaClip2Model.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map,
        ).eval()

    def invoke(self, request, artifact_base):
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        queries = list(self.host.required(request, "queries"))
        texts = self.tokenizer(
            queries, padding="max_length", truncation=True, max_length=77, return_tensors="pt",
        ).to(self.spec.device)
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(self.spec.device, self.spec.dtype)
        scores, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels, **texts).logits_per_image[0])
        values = scores.float().tolist()
        return self.host.invocation(
            {"scored_pairs": len(values), "scores": values, "queries": queries, "top_class": int(scores.argmax())},
            model_ms,
        )
