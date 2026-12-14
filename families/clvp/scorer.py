# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score a candidate with the checkpoint's CLVP text and speech encoders."""

import torch
from torch import nn
from torch.nn import functional as F


class CandidateScorer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.text_encoder = model.text_encoder_model
        self.speech_encoder = model.speech_encoder_model
        self.logit_scale = model.logit_scale

    def forward(self, text_ids, speech_ids):
        text = self._encode(self.text_encoder, text_ids)
        speech = self._encode(self.speech_encoder, speech_ids)
        return (F.normalize(text.float(), dim=-1) * F.normalize(speech.float(), dim=-1)).sum(
            dim=-1
        ) * self.logit_scale.float().exp()

    @staticmethod
    def _encode(encoder, token_ids):
        # The input is unpadded. Recompute the rotary positions from the
        # input shape instead of tracing Transformers' mutable rotary cache.
        hidden = encoder.token_embedding(token_ids)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        inv_freq = encoder.rotary_pos_emb.inv_freq
        phases = positions[:, None].to(inv_freq.dtype) * inv_freq
        rotary = torch.cat((phases, phases), dim=-1).unsqueeze(0)
        for layer in encoder.layers:
            hidden = layer(hidden, rotary, None, positions.unsqueeze(0))[0]
        return encoder.projection(encoder.sequence_summary(encoder.final_layer_norm(hidden)))
