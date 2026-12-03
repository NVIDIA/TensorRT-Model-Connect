# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor layout of the original Hugging Face checkpoint."""

from __future__ import annotations

from contextlib import ExitStack

from .config import ModelConfig

VISION = "vision_tower.vision_model"
TEXT = "language_model.model"
PROJECTOR = "multi_modal_projector"


def expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    vision, text = config.vision, config.text
    vh, th = vision.hidden_size, text.hidden_size
    kv = text.num_key_value_heads * text.head_dim
    result = {
        f"{VISION}.embeddings.patch_embedding.weight": (vh, 3, vision.patch_size, vision.patch_size),
        f"{VISION}.embeddings.position_embedding.weight": (vision.patches_per_side ** 2, vh),
        f"{VISION}.embeddings.patch_embedding.bias": (vh,),
        f"{VISION}.post_layernorm.weight": (vh,),
        f"{VISION}.post_layernorm.bias": (vh,),
        f"{PROJECTOR}.linear_1.weight": (th, vh),
        f"{PROJECTOR}.linear_1.bias": (th,),
        f"{PROJECTOR}.linear_2.weight": (th, th),
        f"{PROJECTOR}.linear_2.bias": (th,),
        f"{TEXT}.embed_tokens.weight": (text.vocab_size, th),
        f"{TEXT}.norm.weight": (th,),
        "image_newline": (th,),
    }
    for layer in range(vision.num_hidden_layers):
        prefix = f"{VISION}.encoder.layers.{layer}"
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            result[f"{prefix}.self_attn.{projection}.weight"] = (vh, vh)
            result[f"{prefix}.self_attn.{projection}.bias"] = (vh,)
        for name in ("layer_norm1", "layer_norm2"):
            result[f"{prefix}.{name}.weight"] = (vh,)
            result[f"{prefix}.{name}.bias"] = (vh,)
        intermediate = vision.intermediate_size
        result[f"{prefix}.mlp.fc1.weight"] = (intermediate, vh)
        result[f"{prefix}.mlp.fc1.bias"] = (intermediate,)
        result[f"{prefix}.mlp.fc2.weight"] = (vh, intermediate)
        result[f"{prefix}.mlp.fc2.bias"] = (vh,)
    for layer in range(text.num_hidden_layers):
        prefix = f"{TEXT}.layers.{layer}"
        for projection, width in (("q_proj", th), ("k_proj", kv), ("v_proj", kv)):
            result[f"{prefix}.self_attn.{projection}.weight"] = (width, th)
            result[f"{prefix}.self_attn.{projection}.bias"] = (width,)
        result[f"{prefix}.self_attn.o_proj.weight"] = (th, th)
        for name in ("input_layernorm", "post_attention_layernorm"):
            result[f"{prefix}.{name}.weight"] = (th,)
        intermediate = text.intermediate_size
        result[f"{prefix}.mlp.gate_proj.weight"] = (intermediate, th)
        result[f"{prefix}.mlp.up_proj.weight"] = (intermediate, th)
        result[f"{prefix}.mlp.down_proj.weight"] = (th, intermediate)
    return result


class CheckpointWeights:
    """Validate the full tensor schema before exposing the mapped checkpoint."""

    def __init__(self, root, shapes):
        self.path = root / "model.safetensors"
        self.shapes = shapes
        self.stream = None
        self.stack = ExitStack()

    def __enter__(self):
        from safetensors import safe_open

        with ExitStack() as stack:
            stream = stack.enter_context(safe_open(self.path, framework="np"))
            actual = set(stream.keys())
            expected = self.shapes.keys()
            if actual != expected:
                missing = sorted(expected - actual)[:8]
                unexpected = sorted(actual - expected)[:8]
                raise ValueError(f"LLaVA-OneVision weights differ: missing {missing}, unexpected {unexpected}")
            for key, shape in self.shapes.items():
                tensor = stream.get_slice(key)
                if tensor.get_dtype() != "F16" or tuple(tensor.get_shape()) != shape:
                    raise ValueError(f"{key} requires F16 with shape {shape}")
            self.stream = stream
            self.stack = stack.pop_all()
        return self

    def __getitem__(self, key):
        if self.stream is None:
            raise RuntimeError("The LLaVA-OneVision weight mapping is closed")
        return self.stream.get_tensor(key)

    def __exit__(self, *exc):
        self.stream = None
        return self.stack.__exit__(*exc)
