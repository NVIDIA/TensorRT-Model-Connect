# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autoregressive decoding with OpenAI GPT's uncached full-sequence forward."""

from collections.abc import Callable, Collection

import torch


def decode_tokens(
    model,
    prefix: list[int],
    limit: int,
    *,
    choose: Callable[[torch.Tensor, torch.Tensor], int] | None = None,
    stop_ids: Collection[int] = (),
) -> list[int]:
    """Evaluate each prefix with the model's default positions.

    In Transformers 5.2, generate() passes only the newest token's position
    after step one. OpenAI GPT has no KV cache and would broadcast that
    position to the entire sequence it still receives.
    """
    sequence = list(prefix)
    with torch.inference_mode():
        for _ in range(limit):
            inputs = torch.tensor([sequence], device=model.device)
            logits = model(inputs).logits[:, -1]
            token = int(logits.argmax()) if choose is None else choose(inputs, logits)
            sequence.append(token)
            if token in stop_ids:
                break
    return sequence[len(prefix):]
