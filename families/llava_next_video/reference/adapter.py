# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transformers reference for the two-frame LLaVA-NeXT-Video profile."""

import numpy as np


class Adapter:
    def __init__(self, spec, host):
        from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

        self.host = host
        self.spec = spec
        self.processor = LlavaNextVideoProcessor.from_pretrained(
            spec.model, **spec.pretrained_kwargs()
        )
        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        )
        self.model = host.maybe_compile(model.to(spec.device).eval(), spec)

    def _video(self, request):
        paths = request.get("frame_paths")
        if paths is None:
            if request.get("num_frames") != 2:
                raise self.host.Error("The repeated image must form a two-frame clip")
            paths = [self.host.required(request, "image_path")] * 2
        elif not isinstance(paths, (list, tuple)) or len(paths) != 2:
            raise self.host.Error("Expected two ordered frame paths")
        frames = []
        for path in paths:
            frame = self.host.load_image(str(path))
            if frame.size != (336, 336) or frame.mode != "RGB":
                raise self.host.Error("Expected 336 by 336 RGB frames")
            frames.append(np.asarray(frame, dtype=np.uint8))
        return np.stack(frames)

    def invoke(self, request, artifact_base):
        prompt = self.host.required(request, "prompt")
        limit = request.get("max_new_tokens", 128)
        if type(limit) is not int or not 1 <= limit <= 128:
            raise self.host.Error("Expected 1 to 128 new tokens")
        content = [{"type": "video"}, {"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=text, videos=self._video(request), return_tensors="pt")
        inputs = inputs.to(self.spec.device, self.spec.dtype)
        length = inputs["input_ids"].shape[1]
        if length + limit > 512:
            raise self.host.Error("Video prefix and output exceed 512 tokens")
        output, elapsed = self.host.timed(
            lambda: self.model.generate(
                **inputs, use_cache=False, do_sample=False, max_new_tokens=limit
            )
        )
        ids = output[0, length:].tolist()
        return self.host.invocation(
            {
                "text": self.processor.tokenizer.decode(ids, skip_special_tokens=True),
                "token_ids": ids,
                "prompt_tokens": length,
                "generated_tokens": len(ids),
            },
            elapsed,
        )
