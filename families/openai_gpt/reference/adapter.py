# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification reference for OpenAI GPT's full-sequence decoder."""

from pathlib import Path
from typing import Any, Mapping

from families.openai_gpt.reference.decoding import decode_tokens


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM

        self.host = host
        directory = Path(spec.model)
        if not directory.is_dir():
            directory = Path(snapshot_download(spec.model, revision=spec.revision))
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.model = host.maybe_compile(AutoModelForCausalLM.from_pretrained(
            directory, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        prefix = self.tokenizer.encode(prompt).ids
        budget = int(request.get("max_new_tokens", 128))
        temperature, top_k = float(request.get("temperature", 1.0)), int(request.get("top_k", 1))
        if not prefix or budget <= 0:
            raise self.host.Error("OpenAI GPT requires a nonempty input and a positive token budget")
        capacity = int(self.model.config.n_positions)
        if len(prefix) + budget - 1 > capacity:
            raise self.host.Error("OpenAI GPT prompt and decode budget exceed the position limit")

        choose = None
        if temperature > 0 and top_k != 1:
            import torch
            from transformers import (
                LogitsProcessorList, MinPLogitsWarper, TemperatureLogitsWarper,
                TopKLogitsWarper, TopPLogitsWarper,
            )

            processors = LogitsProcessorList([TemperatureLogitsWarper(temperature)])
            if top_k > 0:
                processors.append(TopKLogitsWarper(top_k))
            if (top_p := float(request.get("top_p", 1.0))) < 1:
                processors.append(TopPLogitsWarper(top_p))
            if (min_p := float(request.get("min_p", 0.0))) > 0:
                processors.append(MinPLogitsWarper(min_p))
            seed = int(request.get("seed", -1))
            generator = torch.Generator(device=self.model.device).manual_seed(max(0, seed))

            def choose(inputs, scores):
                probabilities = processors(inputs, scores.float()).softmax(dim=-1)
                return int(torch.multinomial(probabilities, 1, generator=generator)[0, 0])

        ids, model_ms = self.host.timed(
            lambda: decode_tokens(self.model, prefix, budget, choose=choose, stop_ids=self.stop_ids))
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms,
                                    prompt_tokens=len(prefix))
