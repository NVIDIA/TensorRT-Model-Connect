# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import ClvpConfig, ClvpDecoderConfig, ClvpEncoderConfig
from transformers.models.clvp.modeling_clvp import ClvpModelForConditionalGeneration

from families.clvp.decoder import SpeechDecoder


@pytest.fixture
def components():
    torch.manual_seed(0)
    encoder = ClvpEncoderConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        projection_dim=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        use_rotary_embedding=False,
    )
    decoder = ClvpDecoderConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        max_text_tokens=16,
        num_mel_attn_blocks=1,
    )
    config = ClvpConfig(
        text_config=encoder.to_dict(),
        speech_config=encoder.to_dict(),
        decoder_config=decoder.to_dict(),
        projection_dim=16,
    )
    model = ClvpModelForConditionalGeneration(config).eval()
    return model.speech_decoder_model, model.conditioning_encoder


@pytest.mark.parametrize("text, speech", [([15, 3, 0], [30]), ([15, 4, 6, 0], [30, 18, 19])])
def test_decoder_logits_and_latents_match_transformers(components, text, speech):
    lm, condition = components
    voice = torch.randn(1, 1, 32)
    text = torch.tensor([text])
    speech = torch.tensor([speech])
    native = SpeechDecoder(lm, condition)
    decoder = lm.model.decoder
    with torch.inference_mode():
        actual_logits, actual_latents = native(text, speech, voice)
        text_pos = torch.arange(text.shape[1])
        speech_pos = torch.arange(speech.shape[1])
        text_embed = condition.text_token_embedding(text) + condition.text_position_embedding(
            text_pos
        )
        speech_embed = decoder.input_embeds_layer(speech) + decoder.position_embeds_layer(
            speech_pos
        )
        embeddings = torch.cat((voice, text_embed, speech_embed), dim=1)
        pos = torch.arange(embeddings.shape[1]).unsqueeze(0)
        reference = decoder(
            inputs_embeds=embeddings - decoder.position_embeds_layer(pos),
            position_ids=pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        reference = lm.final_norm(reference[:, -speech.shape[1] :])
        torch.testing.assert_close(actual_latents, reference, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            actual_logits, lm.lm_head(reference[:, -1]), atol=2e-6, rtol=2e-5
        )


def test_decoder_latents_are_causal(components):
    lm, condition = components
    decoder = SpeechDecoder(lm, condition)
    voice = torch.randn(1, 1, 32)
    text = torch.tensor([[15, 4, 6, 0]])
    with torch.inference_mode():
        _, first = decoder(text, torch.tensor([[30, 18, 19]]), voice)
        _, second = decoder(text, torch.tensor([[30, 18, 20]]), voice)
    torch.testing.assert_close(first[:, :2], second[:, :2], atol=1e-7, rtol=1e-6)
    assert not torch.allclose(first[:, 2], second[:, 2])
