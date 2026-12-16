# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F


class TextEncoder(torch.nn.Module):
    def __init__(self, decoder, layers, prefix):
        super().__init__()
        self.decoder = decoder
        self.layers = tuple(layers)
        self.prefix = prefix

    def forward(self, tokens, valid, positions):
        output = self.decoder(
            input_ids=tokens, attention_mask=valid.bool(),
            position_ids=positions[None].expand(3, -1, -1),
            use_cache=False, output_hidden_states=True,
        )
        states = torch.stack([output.hidden_states[layer] for layer in self.layers], dim=2)
        return states[:, self.prefix:]


class DenoiserInput(torch.nn.Module):
    def __init__(self, model, coordinates, image_tokens):
        super().__init__()
        self.time_embed = model.time_embed
        self.time_mod_proj = model.time_mod_proj
        self.text_fusion = model.text_fusion
        self.txt_in = model.txt_in
        self.img_in = model.img_in
        self.image_tokens = image_tokens
        with torch.inference_mode():
            cos, sin = model.rotary_emb(coordinates)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, latent, text, timestep, mask):
        time_embedding = self.time_embed(timestep, dtype=latent.dtype)
        modulation = self.time_mod_proj(F.gelu(time_embedding, approximate="tanh"))
        text = self.text_fusion(text, attention_mask=mask.bool()[:, None, None, :])
        hidden = torch.cat((self.txt_in(text), self.img_in(latent)), dim=1)
        image_mask = mask.new_ones((mask.shape[0], self.image_tokens))
        attention_mask = torch.cat((mask, image_mask), dim=1)[:, None, None, :]
        return hidden, time_embedding, modulation, attention_mask, self.cos, self.sin


class DenoiserOutput(torch.nn.Module):
    def __init__(self, model, text_tokens):
        super().__init__()
        self.blocks = model.transformer_blocks
        self.final_layer = model.final_layer
        self.text_tokens = text_tokens

    def forward(self, hidden, time_embedding, modulation, attention_mask, cos, sin):
        attention_mask = attention_mask.bool()
        for block in self.blocks:
            hidden = block(hidden, modulation, (cos, sin), attention_mask)
        return self.final_layer(hidden[:, self.text_tokens:], time_embedding)


class ImageDecoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        mean = torch.tensor(model.config.latents_mean, dtype=torch.bfloat16)
        std = torch.tensor(model.config.latents_std, dtype=torch.bfloat16)
        self.register_buffer("mean", mean.view(1, -1, 1, 1, 1))
        self.register_buffer("inverse_std", 1 / std.view(1, -1, 1, 1, 1))

    def forward(self, latents):
        prepared = latents.to(torch.bfloat16) / self.inverse_std + self.mean
        return self.model.decode(prepared, return_dict=False)[0].float().clamp(-1, 1)
