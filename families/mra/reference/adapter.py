# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers MraForMaskedLM reference with pure-PyTorch MRA block operators."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import threading
from typing import Any, Mapping
from unittest.mock import patch

from families.mra.model import SPECIAL_IDS, tokenizer_path

_PATCH_LOCK = threading.Lock()
SEQUENCE = 512


class _TorchMraOperators:
    @staticmethod
    def index_max(block_maxima, indices, query_blocks, key_blocks):
        query = (indices.long() // key_blocks).unsqueeze(1).expand_as(block_maxima)
        maxima = block_maxima.new_full((*block_maxima.shape[:2], query_blocks), -1e8)
        maxima.scatter_reduce_(2, query, block_maxima, reduce="amax")
        full = maxima.transpose(1, 2).flatten(1)
        return full, maxima.gather(2, query)

    @staticmethod
    def mm_to_sparse(query, key, indices):
        import torch

        batches = torch.arange(query.size(0), device=query.device)[:, None]
        selected_queries = query[batches, indices.long() // key.size(1)]
        selected_keys = key[batches, indices.long() % key.size(1)]
        return selected_keys.transpose(-1, -2) @ selected_queries

    @staticmethod
    def sparse_dense_mm(weights, indices, values, query_blocks):
        import torch

        batches = torch.arange(values.size(0), device=values.device)[:, None]
        selected = values[batches, indices.long() % values.size(1)]
        contributions = selected @ weights
        result = values.new_zeros((values.size(0), query_blocks, *values.shape[2:]))
        destinations = (indices.long() // values.size(1))[:, :, None, None]
        result.scatter_add_(1, destinations.expand_as(contributions), contributions)
        return result


def _mra_extended_mask(attention_mask, input_shape):
    import torch

    if attention_mask.shape != input_shape:
        raise ValueError("MRA reference needs one mask value per input token")
    return (1 - attention_mask[:, None, None, :].to(torch.float32)) * -10000.0


def _mra_bidirectional_mask(*, config, inputs_embeds, attention_mask, **kwargs):
    if attention_mask is None:
        return None
    return _mra_extended_mask(attention_mask, inputs_embeds.shape[:2]).to(inputs_embeds.dtype)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from tokenizers import Tokenizer
        from transformers import MraForMaskedLM

        self.spec, self.host = spec, host
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path()))
        self.model = (
            MraForMaskedLM.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval()
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch
        from transformers.models.mra import modeling_mra

        raw_ids = request.get("token_ids")
        prompt = None if raw_ids is not None else str(self.host.required(request, "prompt"))
        mask_id = SPECIAL_IDS["<mask>"]
        pad_id = SPECIAL_IDS["<pad>"]

        def run():
            ids = list(raw_ids) if raw_ids is not None else list(self.tokenizer.encode(prompt).ids)
            if not (1 <= len(ids) <= SEQUENCE):
                raise self.host.Error(f"MRA requires 1..{SEQUENCE} tokens, got {len(ids)}")
            masked = [i for i, tok in enumerate(ids) if int(tok) == mask_id]
            selected = masked or list(range(len(ids)))
            padded = torch.tensor([ids + [pad_id] * (SEQUENCE - len(ids))], dtype=torch.long, device=self.spec.device)
            mask = torch.tensor([[1] * len(ids) + [0] * (SEQUENCE - len(ids))], dtype=torch.long, device=self.spec.device)
            with _PATCH_LOCK, ExitStack() as stack:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    stack.enter_context(patch.object(modeling_mra, "mra_cuda_kernel", _TorchMraOperators))
                    stack.enter_context(
                        patch.object(self.model.mra, "get_extended_attention_mask", _mra_extended_mask)
                    )
                    if hasattr(modeling_mra, "create_bidirectional_mask"):
                        stack.enter_context(
                            patch.object(modeling_mra, "create_bidirectional_mask", _mra_bidirectional_mask)
                        )
                    out = self.model(input_ids=padded, attention_mask=mask).logits[0, selected].float()
                    return out.cpu().numpy()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        logits, model_ms = self.host.timed(run)
        obs = self.host.deferred_values(
            {"scored_sequences": 1, "logits_shape": list(logits.shape)},
            {"logits": logits},
        )
        return self.host.invocation(obs, model_ms)
