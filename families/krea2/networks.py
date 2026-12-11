# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch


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


class Denoiser(torch.nn.Module):
    def __init__(self, model, coordinates):
        super().__init__()
        self.model = model
        self.register_buffer("coordinates", coordinates)

    def forward(self, latent, text, timestep, mask):
        return self.model(
            hidden_states=latent, encoder_hidden_states=text, timestep=timestep,
            position_ids=self.coordinates, encoder_attention_mask=mask.bool(), return_dict=False,
        )[0]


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
