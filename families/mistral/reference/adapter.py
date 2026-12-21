# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native FP32 reference for the pinned Mistral GPTQ-v1 W8A16 checkpoint."""

from pathlib import Path
from typing import Any, Mapping

from families.mistral.reference.gptq import load_fp32


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        self.spec, self.host = spec, host
        directory = Path(spec.model)
        if not directory.is_dir():
            directory = Path(snapshot_download(spec.model, revision=spec.revision))
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = host.maybe_compile(load_fp32(directory, torch, spec.device), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        if request.get("use_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = inputs.to(self.spec.device)
        prefix = inputs["input_ids"].shape[1]
        budget = int(request.get("max_new_tokens", 64))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=budget, do_sample=False, num_beams=1))
        ids = output[0, prefix:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
