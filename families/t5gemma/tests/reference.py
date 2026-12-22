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


def greedy_gaps(model, source_ids, generated):
    """Per generated token: the largest logit minus that token's logit, given the same prefix."""
    import torch

    source = torch.tensor([source_ids], dtype=torch.long, device=model.device)
    generation = model.generation_config
    start = generation.decoder_start_token_id
    start = [generation.bos_token_id if start is None else start]
    # The last generated token is never fed back.
    decoder = torch.tensor([start + generated[:-1]], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = (
            model(
                input_ids=source,
                attention_mask=torch.ones_like(source),
                decoder_input_ids=decoder,
                use_cache=False,
            )
            .logits[0]
            .float()
        )
    chosen = logits.gather(1, torch.tensor(generated, device=model.device)[:, None])[:, 0]
    return (logits.max(dim=1).values - chosen).tolist()
