# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-checkpoint adapters around the official Transformers 5.2.0 model.

No native graph helpers or copied inference equations are used as the oracle.
"""

import json
from pathlib import Path
import torch
from safetensors import safe_open
from torch.nn import functional as F
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_next.modeling_qwen3_next import (
    Qwen3NextDecoderLayer,
    Qwen3NextDynamicCache,
    Qwen3NextRMSNorm,
    Qwen3NextRotaryEmbedding,
)


class OfficialReference:
    def __init__(self, directory):
        self.root = Path(directory)
        self.config = AutoConfig.from_pretrained(self.root, trust_remote_code=False)
        self.config._attn_implementation = "eager"
        # Keep the same grouped expert implementation for both comparisons.
        self.config._experts_implementation = "grouped_mm"
        self.files = json.loads((self.root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.readers = {}

    def weight(self, name):
        filename = self.files[name]
        if filename not in self.readers:
            self.readers[filename] = safe_open(self.root / filename, framework="pt", device="cpu")
        return self.readers[filename].get_tensor(name)

    def layer(self, index):
        with torch.device("meta"):
            layer = Qwen3NextDecoderLayer(self.config, index)
        parameters = {}
        prefix = f"model.layers.{index}."
        for name, _ in layer.named_parameters():
            if name == "mlp.experts.gate_up_proj":
                parameters[name] = torch.stack(
                    [
                        torch.cat(
                            (
                                self.weight(prefix + f"mlp.experts.{e}.gate_proj.weight"),
                                self.weight(prefix + f"mlp.experts.{e}.up_proj.weight"),
                            ),
                            dim=0,
                        )
                        for e in range(self.config.num_experts)
                    ]
                )
            elif name == "mlp.experts.down_proj":
                parameters[name] = torch.stack(
                    [
                        self.weight(prefix + f"mlp.experts.{e}.down_proj.weight")
                        for e in range(self.config.num_experts)
                    ]
                )
            else:
                parameters[name] = self.weight(prefix + name)
        layer.load_state_dict(parameters, strict=True, assign=True)
        return layer.eval()

    @torch.inference_mode()
    def run_layer(self, index, hidden, inputs, position):
        layer = self.layer(index)
        cache = Qwen3NextDynamicCache(self.config)
        x = hidden.reshape(1, 1, -1)
        linear = self.config.layer_types[index] == "linear_attention"
        if x.dtype == torch.float32:
            mixer = layer.linear_attn if linear else layer.self_attn
            mixer.float()
            layer.input_layernorm.float()
            layer.post_attention_layernorm.float()
            layer.mlp.gate.float()

            def bf16_input(_module, args):
                return (args[0].bfloat16(), *args[1:])

            layer.mlp.experts.register_forward_pre_hook(bf16_input)
            layer.mlp.shared_expert.register_forward_pre_hook(bf16_input)
            layer.mlp.shared_expert_gate.register_forward_pre_hook(bf16_input)
        cache_position = torch.tensor([position], dtype=torch.int64)
        if linear:
            history = inputs["conv_state"]
            # The official update retains four entries; the oldest one is not
            # used by the next convolution. The native cache retains three.
            cache.conv_states[index] = torch.cat(
                (torch.zeros_like(history[:, :1]), history), dim=-1
            ).unsqueeze(0)
            cache.recurrent_states[index] = inputs["recurrent_state"].unsqueeze(0)
            if cache.last_linear_layer != index:
                cache.conv_states[cache.last_linear_layer] = torch.zeros(1)
            output = layer(
                x, position_embeddings=None, past_key_values=cache, cache_position=cache_position
            )
            return {
                "hidden_out": output.reshape(1, -1),
                "present_conv": cache.conv_states[index][0, :, -history.shape[-1] :],
                "present_recurrent": cache.recurrent_states[index][0],
            }
        cache.key_cache[index] = inputs["past_k"].unsqueeze(0)
        cache.value_cache[index] = inputs["past_v"].unsqueeze(0)
        rope = Qwen3NextRotaryEmbedding(self.config)
        embeddings = rope(x, cache_position.reshape(1, 1))
        output = layer(
            x,
            position_embeddings=embeddings,
            past_key_values=cache,
            cache_position=cache_position,
            attention_mask=inputs["mask"].to(x.dtype).unsqueeze(0),
        )
        return {
            "hidden_out": output.reshape(1, -1),
            "present_k": cache.key_cache[index][0],
            "present_v": cache.value_cache[index][0],
        }

    @torch.inference_mode()
    def replay_fp32(self, prompt_ids, generated_ids):
        """Run the upstream layers in FP32 with bounded weight residency."""
        batches = [prompt_ids, *([token] for token in generated_ids[:-1])]
        embedding = self.weight("model.embed_tokens.weight")
        hidden = [F.embedding(torch.tensor([batch]), embedding).float() for batch in batches]
        del embedding

        positions = []
        start = 0
        for batch in batches:
            positions.append(torch.arange(start, start + len(batch)))
            start += len(batch)

        config = self.config
        rotary = Qwen3NextRotaryEmbedding(config)
        embeddings = [
            rotary(values, position[None, :])
            for values, position in zip(hidden, positions, strict=True)
        ]

        # Each decoder layer owns its cache. Replay all chunks for one layer
        # before loading the next layer's weights. Keep the full-prompt prefill
        # and one-token decode calls used by the upstream model.
        for index, layer_type in enumerate(config.layer_types):
            layer = self.layer(index).float()
            cache = Qwen3NextDynamicCache(config)
            linear = layer_type == "linear_attention"
            if linear:
                cache.last_linear_layer = index
            else:
                cache.transformer_layers = [index]
            for step, (position, rope) in enumerate(zip(positions, embeddings, strict=True)):
                values = hidden[step]
                position_ids = position[None, :]
                mask = None
                if not linear:
                    mask = create_causal_mask(
                        config=config,
                        inputs_embeds=values,
                        attention_mask=None,
                        cache_position=position,
                        past_key_values=cache,
                        position_ids=position_ids,
                    )
                hidden[step] = layer(
                    values,
                    position_embeddings=rope,
                    attention_mask=mask,
                    position_ids=position_ids,
                    past_key_values=cache,
                    cache_position=position,
                    use_cache=True,
                )
            del layer

        norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({"weight": self.weight("model.norm.weight").float()}, assign=True)
        head = self.weight("lm_head.weight").float()
        return torch.stack([F.linear(norm(values), head)[0, -1] for values in hidden]).numpy()
