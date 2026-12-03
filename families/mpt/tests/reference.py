# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference inference through the stock Transformers MPT implementation."""

from pathlib import Path
from unittest.mock import patch

from huggingface_hub import hf_hub_download


def checkpoint(hf_id, revision):
    paths = [
        Path(
            hf_hub_download(
                hf_id,
                filename,
                revision=revision,
                local_files_only=True,
            )
        )
        for filename in ("config.json", "pytorch_model.bin", "tokenizer.json")
    ]
    return paths[0].parent


def load_reference(directory):
    import torch
    from transformers import MptConfig, MptForCausalLM

    config = MptConfig.from_json_file(directory / "config.json")
    model = MptForCausalLM(config).eval()
    state = torch.load(
        directory / "pytorch_model.bin",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    # The legacy checkpoint stores only the embedding. The stock class has a
    # second state-dict entry for the same tied parameter.
    model.load_state_dict({**state, "lm_head.weight": state["transformer.wte.weight"]}, strict=True)
    return model


def greedy(model, prompt_ids, count):
    import torch

    ids = torch.tensor([prompt_ids], dtype=torch.int64)
    outputs = []
    with torch.inference_mode():
        for _ in range(count):
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            assert torch.isfinite(logits).all()
            token = int(torch.argmax(logits).item())
            outputs.append(token)
            if token == model.config.eos_token_id:
                break
            ids = torch.cat((ids, torch.tensor([[token]], dtype=ids.dtype)), dim=1)
    return outputs


def logit_control(model, prompt_ids):
    """Return reference logits and a deliberately wrong ALiBi head order."""
    import torch

    ids = torch.tensor([prompt_ids])
    build_alibi = model.transformer.build_mpt_alibi_tensor
    with torch.inference_mode():
        expected = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        with patch.object(
            model.transformer,
            "build_mpt_alibi_tensor",
            side_effect=lambda *args, **kwargs: build_alibi(*args, **kwargs).flip(0),
        ):
            wrong = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
    return expected, wrong
