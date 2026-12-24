# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nougat VisionEncoderDecoder greedy reference for ``generate`` (``images_text_to_text``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, NougatImageProcessor, VisionEncoderDecoderModel

        self.spec, self.host = spec, host
        self.processor = NougatImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            VisionEncoderDecoderModel.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager", device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("prompt"):
            raise self.host.Error("nougat accepts only an image and an empty text part")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.spec.device, self.spec.dtype
        )
        limit = int(request.get("max_new_tokens", 32))
        bad_words = [[int(self.tokenizer.unk_token_id)]] if self.tokenizer.unk_token_id is not None else None
        gen_kwargs: dict[str, Any] = {
            "decoder_start_token_id": 0,
            "max_new_tokens": limit,
            "do_sample": False,
            "num_beams": 1,
        }
        if bad_words is not None:
            gen_kwargs["bad_words_ids"] = bad_words
        output, model_ms = self.host.timed(lambda: self.model.generate(pixel_values, **gen_kwargs))
        tokens = output[0].tolist()
        ids = tokens[1:] if tokens and tokens[0] == 0 else tokens
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
