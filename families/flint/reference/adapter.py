# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned PyTorch Flint generation on the selected device."""

from pathlib import Path
from typing import Any, Mapping

from families.flint.reference.equations import Reference


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        self.spec, self.host = spec, host
        directory = Path(spec.model)
        if not directory.is_dir():
            directory = Path(snapshot_download(spec.model, revision=spec.revision))
        self.reference = Reference(directory, spec.device)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        prefix = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        limit = int(request.get("max_new_tokens", 64))
        if not prefix or limit <= 0:
            raise self.host.Error("Flint needs a nonempty prompt and a positive generation budget")
        if float(request.get("temperature", 0.0)) > 0.0 and int(request.get("top_k", 0)) != 1:
            raise self.host.Error("Flint's reference implements greedy decoding")
        eos = request.get("eos_token_id")
        stop_ids = self.reference.config["eos_token_id"] if eos is None or int(eos) < 0 else int(eos)
        stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]

        def generate():
            cache = self.reference.new_cache()
            for position, token in enumerate(prefix):
                logits = self.reference.step(token, position, cache)
            ids = []
            for index in range(limit):
                token = int(logits.argmax())
                ids.append(token)
                if token in stop_ids:
                    break
                if index + 1 < limit:
                    logits = self.reference.step(token, len(prefix) + index, cache)
            return ids

        ids, model_ms = self.host.timed(generate)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)},
                                    model_ms, prompt_tokens=len(prefix))
