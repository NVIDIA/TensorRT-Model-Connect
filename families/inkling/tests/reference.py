# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute Transformers components over the full Inkling checkpoint layer by layer."""

import copy
import json

import torch
from safetensors import safe_open
from transformers.models.inkling.modeling_inkling import (
    InklingAttention, InklingAudioModel, InklingMLP, InklingRMSNorm, InklingSharedExperts,
    InklingShortConvolution, InklingTopkRouter, InklingVisionModel,
)

from .components.verify_decoder import ATTENTION_KEYS


class Reference:
    def __init__(self, checkpoint, config):
        self.root = checkpoint
        self.index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        self.config = config
        self.text = config.text_config
        self.text._attn_implementation = "eager"

    def tensor(self, key, row=None):
        with safe_open(self.root / self.index[key], framework="pt") as reader:
            if row is None:
                return reader.get_tensor(key).float()
            return reader.get_slice(key)[row:row + 1][0].float()

    def load(self, cls, bindings, *args):
        with torch.device("meta"):
            model = cls(*args).eval()
        model.load_state_dict(bindings, strict=True, assign=True)
        return model

    @torch.inference_mode()
    def media(self, inputs):
        config = self.config
        audio = self.load(InklingAudioModel, {
            "embed_audio_tokens.embed_audio_tokens.weight": self.tensor("model.audio.encoder.weight"),
            "norm.weight": self.tensor("model.audio.final_norm.weight"),
        }, config.audio_config)
        audio.embed_audio_tokens.audio_tokens_offsets = (
            torch.arange(config.audio_config.n_mel_bins) * config.audio_config.mel_vocab_size
        )
        with torch.device("meta"):
            vision = InklingVisionModel(config.vision_config).eval()
        bindings = {"final_norm.weight": self.tensor("model.visual.final_norm.weight")}
        for index, layer in enumerate(vision.encoder_layers):
            base = f"encoder_layers.{index}."
            bindings[base + "projection.weight"] = self.tensor(f"model.visual.layers.linear_{index}.weight")
            if layer.add_norm:
                bindings[base + "layer_norm.weight"] = self.tensor(f"model.visual.layers.norm_{index}.weight")
        vision.load_state_dict(bindings, strict=True, assign=True)
        codes = inputs["audio_input_ids"]
        mask = inputs.get("audio_input_ids_mask")
        flat = codes[mask.bool()] if mask is not None else codes.reshape(-1, codes.shape[-1])
        audio = audio(flat).pooler_output
        image = vision(inputs["pixel_values"]).pooler_output.reshape(-1, self.text.hidden_size)
        return audio.reshape(-1, self.text.hidden_size), image

    @torch.inference_mode()
    def greedy(self, processor, inputs, limit):
        audio, image = self.media(inputs)
        ids = inputs["input_ids"][0]
        generated = []
        tokenizer = processor.tokenizer
        stop = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>"),
                tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")}
        for _ in range(limit):
            x = self.logits(ids, audio, image, processor)
            token = int(x.argmax())
            if token in stop:
                break
            generated.append(token)
            ids = torch.cat((ids, torch.tensor([token], dtype=ids.dtype)))
        return generated

    @torch.inference_mode()
    def logits(self, ids, audio, image, processor):
        cfg = self.text
        prefix = "model.llm."
        with safe_open(self.root / self.index[prefix + "embed.weight"], framework="pt") as reader:
            table = reader.get_slice(prefix + "embed.weight")
            hidden = torch.stack([table[token:token + 1][0] for token in ids.tolist()])[None]
        norm_emb = self.load(InklingRMSNorm, {"weight": self.tensor(prefix + "embed_norm.weight")},
                             cfg.hidden_size, cfg.rms_norm_eps)
        hidden = norm_emb(hidden.float()).to(torch.bfloat16)
        hidden[0, ids == processor.audio_token_id] = audio.to(hidden.dtype)
        hidden[0, ids == processor.image_token_id] = image.to(hidden.dtype)
        positions = torch.arange(ids.numel())
        distance = positions[:, None] - positions[None, :]
        for i, kind in enumerate(cfg.layer_types):
            root = f"{prefix}layers.{i}."
            mask = distance < 0
            if kind == "hybrid_sliding":
                mask = mask | (distance >= cfg.sliding_window_size)
            additive = torch.zeros_like(distance, dtype=torch.float32).masked_fill(mask, float("-inf"))[None, None]
            attention = self.load(InklingAttention, {
                dst.removeprefix("self_attn."): self.tensor(root + src)
                for src, dst in ATTENTION_KEYS.items() if dst.startswith("self_attn.")
            }, cfg, i)
            input_norm = self.load(InklingRMSNorm, {"weight": self.tensor(root + "attn_norm.weight")},
                                   cfg.hidden_size, cfg.rms_norm_eps)
            conv = self.load(InklingShortConvolution, {"conv1d.weight": self.tensor(root + "attn_sconv.weight")},
                             cfg.hidden_size, cfg.conv_kernel_size, i, 2)
            attended = attention(input_norm(hidden.float()), additive)[0]
            hidden = (hidden.float() + conv(attended)).to(torch.bfloat16)
            del attention
            post = self.load(InklingRMSNorm, {"weight": self.tensor(root + "mlp_norm.weight")},
                             cfg.hidden_size, cfg.rms_norm_eps)
            values = post(hidden.float())
            if cfg.mlp_layer_types[i] == "dense":
                packed = self.tensor(root + "mlp.w13_dn.weight")
                mlp = self.load(InklingMLP, {
                    "gate_proj.weight": packed[::2],
                    "up_proj.weight": packed[1::2],
                    "down_proj.weight": self.tensor(root + "mlp.w2_md.weight"),
                    "global_scale": self.tensor(root + "mlp.global_scale"),
                }, cfg)
                result = mlp(values)
            else:
                gate = self.load(InklingTopkRouter, {
                    "weight": self.tensor(root + "mlp.gate.weight"),
                    "e_score_correction_bias": self.tensor(root + "mlp.gate.bias"),
                    "global_scale": self.tensor(root + "mlp.gate.global_scale"),
                }, cfg)
                _, probs, chosen, shared_prob = gate(values)
                result = torch.zeros_like(values)
                expert_cfg = copy.copy(cfg)
                expert_cfg.intermediate_size = cfg.moe_intermediate_size
                for expert in chosen.unique(sorted=True).tolist():
                    row, rank = torch.where(chosen == expert)
                    packed = self.tensor(root + "mlp.experts.w13_weight", expert)
                    mlp = self.load(InklingMLP, {
                        "gate_proj.weight": packed[::2], "up_proj.weight": packed[1::2],
                        "down_proj.weight": self.tensor(root + "mlp.experts.w2_weight", expert),
                        "global_scale": torch.ones(1),
                    }, expert_cfg)
                    result[0].index_add_(0, row, mlp(values[0, row]) * probs[row, rank, None])
                packed = self.tensor(root + "mlp.shared_experts.shared_w13_weight")
                shared = self.load(InklingSharedExperts, {
                    "gate_proj": packed[:, ::2], "up_proj": packed[:, 1::2],
                    "down_proj": self.tensor(root + "mlp.shared_experts.shared_w2_weight"),
                }, cfg)
                result += shared(values, shared_prob)
            residual = self.load(InklingShortConvolution, {"conv1d.weight": self.tensor(root + "mlp_sconv.weight")},
                                 cfg.hidden_size, cfg.conv_kernel_size, i, 3)
            hidden = (hidden.float() + residual(result)).to(torch.bfloat16)
        norm = self.load(InklingRMSNorm, {"weight": self.tensor(prefix + "norm.weight")},
                         cfg.hidden_size, cfg.rms_norm_eps)
        last = norm(hidden[:, -1].float()) / cfg.logits_mup_width_multiplier
        return torch.nn.functional.linear(last, self.tensor(prefix + "unembed.weight"))[0, :cfg.unpadded_vocab_size]
