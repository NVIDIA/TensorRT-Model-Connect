# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaVA-OneVision's Transformers reference for ``generate`` on ``video_text_to_text``,
matching families/llava_onevision/tests/test_e2e.py."""

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import (
            AutoTokenizer,
            LlavaOnevisionForConditionalGeneration,
            LlavaOnevisionImageProcessor,
            LlavaOnevisionProcessor,
            LlavaOnevisionVideoProcessor,
        )

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        vision = config["vision_config"]
        chat_template = json.loads((checkpoint / "chat_template.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        self.processor = LlavaOnevisionProcessor(
            image_processor=LlavaOnevisionImageProcessor.from_pretrained(str(checkpoint), local_files_only=True),
            tokenizer=self.tokenizer,
            video_processor=LlavaOnevisionVideoProcessor.from_pretrained(str(checkpoint), local_files_only=True),
            chat_template=chat_template["chat_template"],
            num_image_tokens=(vision["image_size"] // vision["patch_size"]) ** 2,
            vision_feature_select_strategy=config["vision_feature_select_strategy"],
            vision_aspect_ratio=config["vision_aspect_ratio"],
        )
        self.model = host.maybe_compile(LlavaOnevisionForConditionalGeneration.from_pretrained(
            str(checkpoint), **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        max_new_tokens = int(request.get("max_new_tokens") or 64)
        if request.get("frame_paths"):
            frames = [np.asarray(self.host.load_image(str(p)), dtype=np.uint8) for p in request["frame_paths"]]
            video = np.stack(frames, axis=0)
        else:
            image = np.asarray(self.host.load_image(str(self.host.required(request, "image_path"))), dtype=np.uint8)
            count = int(request.get("num_frames", 4))
            video = np.repeat(image[None], count, axis=0)
        content = [{"type": "video"}, {"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=text, videos=[video], return_tensors="pt")
        batch = {
            key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
            else value.to(self.spec.device)
            for key, value in inputs.items()
        }
        prompt_tokens = int(batch["input_ids"].shape[-1])
        output_ids, model_ms = self.host.timed(
            lambda: self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)[0, prompt_tokens:]
        )
        generated = output_ids.tolist()
        answer = self.tokenizer.decode(generated, skip_special_tokens=True)
        return self.host.invocation({
            "text": answer,
            "token_ids": generated,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(generated),
        }, model_ms)
