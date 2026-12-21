# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch reference using the CI-pinned Transformers components."""

import json

import torch
from safetensors.torch import load_file
from transformers import (
    Idefics3Processor,
    ModernBertConfig,
    ModernBertModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)

_BACKBONE = "encoder.encoder.model."
_HEAD = "encoder.mlm_head."


def _prefix(weights, prefix):
    return {
        name.removeprefix(prefix): value
        for name, value in weights.items()
        if name.startswith(prefix)
    }


def _load_processor(snapshot):
    return Idefics3Processor.from_pretrained(snapshot, local_files_only=True)


class Reference:
    def __init__(self, snapshot):
        with (snapshot / "config.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        self.processor = _load_processor(snapshot)
        vision_config = SiglipVisionConfig(**config["vision_config"])
        vision_config._attn_implementation = "eager"
        self.vision = SiglipVisionModel(vision_config).eval()
        text_config = ModernBertConfig(**config["text_config"])
        text_config._attn_implementation = "eager"
        self.text = ModernBertModel(text_config).eval()
        self.factor = config["pixel_shuffle_factor"]
        self.image_token_id = config["image_token_id"]
        self.scale = text_config.hidden_size**-0.25
        weights = load_file(snapshot / "model.safetensors")
        vision = _prefix(weights, _BACKBONE + "vision_model.")
        self.vision.vision_model.load_state_dict(vision, strict=True)
        text = _prefix(weights, _BACKBONE + "text_model.")
        text["embeddings.tok_embeddings.weight"] = torch.cat(
            (
                text["embeddings.tok_embeddings.weight"],
                text.pop("embeddings.tok_embeddings.additional_embedding.weight"),
            )
        )
        self.text.load_state_dict(text, strict=True)
        self.connector = weights[_BACKBONE + "connector.modality_projection.proj.weight"].float()
        self.head = {name: value.float() for name, value in _prefix(weights, _HEAD).items()}
        self.lookup = load_file(snapshot / "query_0_VSPLADEStaticEmbedding" / "model.safetensors")[
            "weight"
        ]

    @torch.inference_mode()
    def document(self, text="", image=None, *, perturb=None):
        if image is None:
            encoded = self.processor.tokenizer(text, return_tensors="pt")
        else:
            prompt = f"User:<image>{text}<end_of_utterance>\nAssistant:"
            encoded = self.processor(text=prompt, images=image, return_tensors="pt")
        ids = encoded["input_ids"]
        embeddings = self.text.get_input_embeddings()(ids)
        if image is not None:
            tiles = encoded["pixel_values"].squeeze(0)
            patches = self.vision(tiles).last_hidden_state
            side = int(patches.shape[1] ** 0.5)
            factor = self.factor
            # ModernVBERT orders each spatial tile's patch rows before projecting into text width.
            grouped = patches.reshape(
                patches.shape[0], side // factor, factor, side // factor, factor, patches.shape[2]
            )
            grouped = grouped.permute(0, 1, 3, 2, 4, 5).flatten(3).flatten(1, 2)
            visual = torch.nn.functional.linear(grouped, self.connector)
            embeddings[ids == self.image_token_id] = visual.flatten(0, 1)
        hidden = self.text(
            inputs_embeds=embeddings, attention_mask=encoded["attention_mask"]
        ).last_hidden_state
        h = self.head
        projected = torch.nn.functional.linear(hidden, h["dense.weight"], h["dense.bias"])
        activated = torch.nn.functional.gelu(projected)
        normalized = torch.nn.functional.layer_norm(
            activated, (activated.shape[-1],), h["norm.weight"], h["norm.bias"]
        )
        logits = torch.nn.functional.linear(normalized, h["decoder.weight"], h["decoder.bias"])
        logits[..., [50280, 50281, 50282, 50283, 50284]] = 0
        terms = torch.log1p(torch.relu(logits * self.scale)).float()
        if perturb == "mean_pool":
            return terms.mean(dim=1).squeeze(0).numpy()
        return terms.amax(dim=1).squeeze(0).numpy()

    @torch.inference_mode()
    def query(self, text):
        ids = self.processor.tokenizer(text, return_tensors="pt")["input_ids"].flatten()
        valid = ids[ids < self.lookup.numel()]
        return torch.zeros_like(self.lookup).scatter_add_(0, valid, self.lookup[valid]).numpy()
