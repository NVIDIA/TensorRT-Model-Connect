# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Transformers MRA on CPU with ordinary PyTorch replacements for its CUDA operators."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch


class _CpuOperators:
    @staticmethod
    def index_max(block_maxima, indices, query_blocks, key_blocks):
        # The CUDA operator uses -1e8 for query blocks with no fine samples.
        query = (indices.long() // key_blocks).unsqueeze(1).expand_as(block_maxima)
        maxima = block_maxima.new_full((*block_maxima.shape[:2], query_blocks), -1e8)
        maxima.scatter_reduce_(2, query, block_maxima, reduce="amax")
        full = maxima.transpose(1, 2).flatten(1)
        return full, maxima.gather(2, query)

    @staticmethod
    def mm_to_sparse(query, key, indices):
        batches = torch.arange(query.size(0))[:, None]
        selected_queries = query[batches, indices.long() // key.size(1)]
        selected_keys = key[batches, indices.long() % key.size(1)]
        return selected_keys.transpose(-1, -2) @ selected_queries

    @staticmethod
    def sparse_dense_mm(weights, indices, values, query_blocks):
        batches = torch.arange(values.size(0))[:, None]
        selected = values[batches, indices.long() % values.size(1)]
        contributions = selected @ weights
        # Accumulate into the blocks of queries addressed by the sampled pairs.
        result = values.new_zeros((values.size(0), query_blocks, *values.shape[2:]))
        destinations = (indices.long() // values.size(1))[:, :, None, None]
        result.scatter_add_(1, destinations.expand_as(contributions), contributions)
        return result


def load_reference(checkpoint: Path):
    from transformers import MraForMaskedLM

    model, details = MraForMaskedLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32, output_loading_info=True,
    )
    assert not details["missing_keys"], details
    assert not details["mismatched_keys"], details
    return model.eval()


def _mra_extended_mask(attention_mask, input_shape):
    # MraSelfAttention inverts an additive -10000 mask. The generic
    # Transformers helper now uses finfo.min, which becomes INT_MIN after
    # MRA's float-to-int cast instead of the required zero.
    if attention_mask.shape != input_shape:
        raise ValueError("MRA reference needs one mask value per input token")
    return (1 - attention_mask[:, None, None, :].to(torch.float32)) * -10000.0


def run_reference(model, ids: list[int], selected: list[int], *, all_fine_blocks=False):
    from transformers.models.mra import modeling_mra

    mask = torch.tensor([[1] * len(ids) + [0] * (512 - len(ids))])
    padded = torch.tensor([ids + [1] * (512 - len(ids))])
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.object(modeling_mra, "mra_cuda_kernel", _CpuOperators))
        stack.enter_context(patch.object(model.mra, "get_extended_attention_mask", _mra_extended_mask))
        if all_fine_blocks:
            for layer in model.mra.encoder.layer:
                stack.enter_context(patch.object(layer.attention.self, "num_block", 16**2))
        logits = model(input_ids=padded, attention_mask=mask).logits
    return logits[0, selected].numpy()
