# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native masked-token scores for the I-BERT checkpoint."""


class Adapter:
    def __init__(self, spec, host):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        # The family validates both bundles against the checkpoint's FP32 logits.
        if spec.precision != "fp32":
            raise ValueError("I-BERT qualification uses the FP32 native reference")
        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = AutoModelForMaskedLM.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map,
        ).eval()
        # Transformers may leave the decoder bias untied for this checkpoint.
        self.model.lm_head.decoder.bias = self.model.lm_head.bias

    def invoke(self, request, artifact_base):
        import torch

        ids = request.get("token_ids")
        if ids is None:
            ids = self.tokenizer(str(self.host.required(request, "prompt")))["input_ids"]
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
