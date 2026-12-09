# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the pinned Transformers implementation as an independent oracle."""


def load_reference(directory, device):
    import torch
    from transformers import T5GemmaForConditionalGeneration

    model, info = T5GemmaForConditionalGeneration.from_pretrained(
        directory,
        dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"], info
    assert not info["unexpected_keys"], info
    assert not info["mismatched_keys"], info
    assert model.get_output_embeddings().weight is model.get_decoder().embed_tokens.weight
    return model.to(device).eval()


def reference_ids(model, source_ids, count):
    import torch

    source = torch.tensor([source_ids], dtype=torch.long, device=model.device)
    mask = torch.ones_like(source)
    with torch.inference_mode():
        result = model.generate(
            input_ids=source,
            attention_mask=mask,
            max_new_tokens=count,
            do_sample=False,
            use_cache=False,
        )
    return result[0, 1:].tolist()
