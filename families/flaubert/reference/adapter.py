# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native masked-token scores for the FlauBERT checkpoint."""


class Adapter:
    def __init__(self, spec, host):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = AutoModelForMaskedLM.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map,
        ).eval()

    def invoke(self, request, artifact_base):
        import torch

        ids = self.host.required(request, "token_ids")
        if not 1 <= len(ids) <= 512:
            raise self.host.Error("Masked-token scoring requires 1 to 512 input tokens")
        masked = [index for index, value in enumerate(ids) if value == self.tokenizer.mask_token_id]
        rows = masked or list(range(len(ids)))
        tokens = torch.tensor([ids], device=self.spec.device)
        logits, model_ms = self.host.timed(lambda: self.model(input_ids=tokens).logits[0, rows].float())
        return self.host.invocation(
            {"scored_sequences": 1, "logits": logits.flatten().tolist(), "logits_shape": list(logits.shape)},
            model_ms,
        )
