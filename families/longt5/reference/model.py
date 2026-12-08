# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face LongT5 reference with the checkpoint's shared input embeddings."""


def load_reference(directory, device):
    import torch
    from transformers import LongT5ForConditionalGeneration

    model, report = LongT5ForConditionalGeneration.from_pretrained(
        directory, dtype=torch.float32, use_safetensors=True, local_files_only=True,
        output_loading_info=True,
    )
    aliases = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    assert set(report["missing_keys"]) <= aliases, report
    assert not report["unexpected_keys"] and not report["mismatched_keys"], report
    # The legacy safetensors stores both input aliases as shared.weight.
    # Transformers 5.2 skips its tie map when the LM head is untied.
    model.set_input_embeddings(model.shared)
    assert model.get_encoder().get_input_embeddings() is model.shared
    assert model.get_decoder().get_input_embeddings() is model.shared
    assert model.lm_head.weight is not model.shared.weight
    return model.to(device).eval()


def reference_ids(model, ids, count):
    import torch

    source = torch.tensor([ids], dtype=torch.long, device=model.device)
    mask = torch.ones_like(source)
    with torch.inference_mode():
        encoder = model.get_encoder()(input_ids=source, attention_mask=mask)
        token = torch.tensor([[model.config.decoder_start_token_id]], device=model.device)
        cache = None
        output = []
        for _ in range(count):
            result = model(
                encoder_outputs=encoder, attention_mask=mask,
                decoder_input_ids=token, past_key_values=cache, use_cache=True,
            )
            cache = result.past_key_values
            token = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            selected = int(token.item())
            output.append(selected)
            if selected == model.config.eos_token_id:
                break
    return output


def greedy_gaps(model, ids, generated):
    """Per generated token: the largest logit minus that token's logit, given the same prefix."""
    import torch

    source = torch.tensor([ids], dtype=torch.long, device=model.device)
    start = [model.config.decoder_start_token_id]
    # The last generated token is never fed back.
    decoder = torch.tensor([start + generated[:-1]], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = model(
            input_ids=source, attention_mask=torch.ones_like(source), decoder_input_ids=decoder
        ).logits[0].float()
    chosen = logits.gather(1, torch.tensor(generated, device=model.device)[:, None])[:, 0]
    return (logits.max(dim=1).values - chosen).tolist()
