# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lower the checkpoint's text encoder, diffusion prior and implicit field."""

import math

import torch
from torch import nn

EMBEDDING = 768
TEXT_LENGTH = 77
LATENT_DIM = 1024
LATENT_COUNT = 1024
FIELD_BATCH = 16384
FIELD_GRID = 128
WEIGHT_DIMS = (93, 256, 256, 256)
WEIGHT_NAMES = tuple(f"weight_{index}" for index in range(len(WEIGHT_DIMS)))
STEPS = 8


class TextEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, token_ids):
        embedding = self.encoder(token_ids).text_embeds
        embedding = embedding * (math.sqrt(EMBEDDING) / torch.linalg.vector_norm(embedding, dim=-1, keepdim=True))
        return torch.cat((torch.zeros_like(embedding), embedding))


class Prior(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.prior = prior

    def forward(self, latents, timestep, embedding):
        result = self.prior(
            latents, timestep=timestep, proj_embedding=embedding
        ).predicted_image_embedding
        return result[..., :LATENT_DIM]


class Projection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def forward(self, latents):
        return tuple(param.squeeze(0) for param in self.projection(latents).values())


class Field(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.layers = mlp.mlp
        self.insert_direction_at = mlp.config.insert_direction_at

    def forward(self, positions, weight_0, weight_1, weight_2, weight_3):
        from diffusers.pipelines.shap_e.renderer import encode_direction, encode_position

        weights = (weight_0, weight_1, weight_2, weight_3)
        activation = encode_position(positions)
        for index, layer in enumerate(self.layers):
            if index == self.insert_direction_at:
                activation = torch.cat((activation, encode_direction(positions)), dim=-1)
            weight = weights[index] if index < len(weights) else layer.weight
            activation = activation @ weight.transpose(-1, -2) + layer.bias
            if index < len(self.layers) - 1:
                activation = nn.functional.silu(activation)
        return torch.cat((activation[..., :1].tanh(), activation[..., 3:6].sigmoid()), dim=-1)


def _networks(pipeline):
    tokens = torch.zeros((1, TEXT_LENGTH), dtype=torch.int32)
    tokens[0, :2] = torch.tensor((49406, 49407))
    renderer = pipeline.shap_e_renderer
    return (
        ("text_encoder", TextEncoder(pipeline.text_encoder), (tokens,),
         ["token_ids"], ["embedding"]),
        ("prior", Prior(pipeline.prior),
         (torch.zeros(2, LATENT_COUNT, LATENT_DIM), torch.ones(1), torch.zeros(2, EMBEDDING)),
         ["latents", "timestep", "embedding"], ["predicted_sample"]),
        ("projection", Projection(renderer.params_proj),
         (torch.zeros(1, LATENT_COUNT, LATENT_DIM),), ["latents"], list(WEIGHT_NAMES)),
        ("field", Field(renderer.mlp),
         (torch.zeros(FIELD_BATCH, 3), *(torch.zeros(256, dim) for dim in WEIGHT_DIMS)),
         ["positions", *WEIGHT_NAMES], ["sdf_and_rgb"]),
    )


def export_networks(pipeline, directory):
    """Yield each exported graph path after tracing its checkpoint component."""
    for name, model, inputs, input_names, output_names in _networks(pipeline):
        path = directory / f"{name}.onnx"
        with torch.no_grad():
            torch.onnx.export(
                model.eval(), inputs, str(path), opset_version=18, dynamo=False,
                input_names=input_names, output_names=output_names,
            )
        yield name, path
