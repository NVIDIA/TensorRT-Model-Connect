# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLVP causal acoustic decoder for export to a strongly typed network."""

import torch
from torch import nn


class SpeechDecoder(nn.Module):
    """Return next-code logits and the speech positions used by diffusion."""

    def __init__(self, language_model, conditioning):
        super().__init__()
        decoder = language_model.model.decoder
        self.text_tokens = conditioning.text_token_embedding
        self.text_positions = conditioning.text_position_embedding
        self.speech_tokens = decoder.input_embeds_layer
        self.speech_positions = decoder.position_embeds_layer
        self.layers = decoder.layers
        self.layer_norm = decoder.layer_norm
        self.final_norm = language_model.final_norm
        self.lm_head = language_model.lm_head

    def forward(self, text_ids, speech_ids, voice):
        text_positions = torch.arange(text_ids.shape[1], device=text_ids.device)
        speech_positions = torch.arange(speech_ids.shape[1], device=speech_ids.device)
        text = self.text_tokens(text_ids) + self.text_positions(text_positions)
        speech = self.speech_tokens(speech_ids) + self.speech_positions(speech_positions)
        # Each modality has its own position table. The prepended voice
        # latent does not get a positional embedding.
        hidden = torch.cat((voice, text, speech), dim=1)
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        future = positions[:, None] < positions[None, :]
        for layer in self.layers:
            attn = layer.attn
            normed = layer.input_layernorm(hidden)
            shape = (normed.shape[0], normed.shape[1], attn.num_heads, attn.head_dim)
            query = attn.q_proj(normed).reshape(shape).transpose(1, 2) * attn.scale
            key = attn.k_proj(normed).reshape(shape).transpose(1, 2)
            value = attn.v_proj(normed).reshape(shape).transpose(1, 2)
            scores = query @ key.transpose(-1, -2)
            weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
            context = (weights @ value).transpose(1, 2).reshape_as(hidden)
            hidden = hidden + attn.out_proj(context)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        speech_hidden = self.layer_norm(hidden[:, text_ids.shape[1] + 1 :])
        latents = self.final_norm(speech_hidden)
        return self.lm_head(latents[:, -1]), latents
