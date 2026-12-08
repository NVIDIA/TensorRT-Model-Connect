# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference adapter for MGP-STR scene-text recognition."""

from pathlib import Path
from typing import Any, Mapping

from families.mgp_str.model import BPE_REPOSITORY, BPE_REVISION, WP_REPOSITORY, WP_REVISION


def _load_pinned_processor(model_source: str, **pretrained_kwargs: Any):
    from huggingface_hub import snapshot_download
    from transformers import (
        AutoTokenizer,
        MgpstrProcessor,
        MgpstrTokenizer,
        ProcessorMixin,
        ViTImageProcessor,
    )

    local_only = bool(pretrained_kwargs.get("local_files_only", False))
    gpt2_dir = snapshot_download(
        repo_id=BPE_REPOSITORY,
        revision=BPE_REVISION,
        allow_patterns=[
            "config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        local_files_only=local_only,
    )
    bert_dir = snapshot_download(
        repo_id=WP_REPOSITORY,
        revision=WP_REVISION,
        allow_patterns=["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json"],
        local_files_only=local_only,
    )
    image_processor = ViTImageProcessor.from_pretrained(model_source, **pretrained_kwargs)
    char_tokenizer = MgpstrTokenizer.from_pretrained(model_source, **pretrained_kwargs)
    bpe_tokenizer = AutoTokenizer.from_pretrained(gpt2_dir, local_files_only=local_only)
    wp_tokenizer = AutoTokenizer.from_pretrained(bert_dir, local_files_only=local_only)

    processor = MgpstrProcessor.__new__(MgpstrProcessor)
    processor.char_tokenizer = char_tokenizer
    processor.bpe_tokenizer = bpe_tokenizer
    processor.wp_tokenizer = wp_tokenizer
    ProcessorMixin.__init__(processor, image_processor, char_tokenizer)
    return processor


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import MgpstrForSceneTextRecognition

        self.spec, self.host = spec, host
        self.processor = _load_pinned_processor(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            MgpstrForSceneTextRecognition.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, self.dtype_or_fp32())
            .eval(),
            spec,
        )

    def dtype_or_fp32(self) -> Any:
        return self.spec.dtype

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if request.get("prompt"):
            raise self.host.Error("mgp_str takes no text prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.spec.device, self.spec.dtype
        )

        def forward() -> Any:
            with torch.inference_mode():
                return self.model(pixels).logits

        logits, model_ms = self.host.timed(forward)
        fp32_logits = tuple(tensor.float().cpu() for tensor in logits)
        text = self.processor.batch_decode(fp32_logits)["generated_text"][0]
        return self.host.invocation({"text": text, "token_ids": [], "output_tokens": 0}, model_ms)
