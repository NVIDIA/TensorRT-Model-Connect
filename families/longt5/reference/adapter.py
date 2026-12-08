# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native LongT5 scientific summarization using the family's greedy decoder."""

from pathlib import Path
from typing import Any, Mapping

from families.longt5.reference.model import load_reference, reference_ids


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        if spec.precision != "fp32" or spec.mode != "eager":
            raise ValueError("LongT5's accuracy reference requires eager FP32")

        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        self.host = host
        path = Path(spec.model)
        if not path.is_dir():
            path = Path(snapshot_download(repo_id=spec.model, revision=spec.revision))
        self.model = load_reference(path, spec.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        source = self.tokenizer(prompt)["input_ids"]
        if len(source) > 4096:
            raise self.host.Error("LongT5 requires at most 4096 source tokens")
        ids, model_ms = self.host.timed(lambda: reference_ids(self.model, source, int(request["max_new_tokens"])))
        return self.host.invocation(
            {"text": self.tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids, "output_tokens": len(ids)},
            model_ms, prompt_tokens=len(source),
        )
