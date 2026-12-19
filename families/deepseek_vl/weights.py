# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-VL 1.3B safetensors inventory and component weight mapping."""

import numpy as np
from safetensors import safe_open

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.vision_model.vision_model."
ALIGNER_PREFIX = "model.aligner."
EMBEDDING = TEXT_PREFIX + "embed_tokens.weight"


def expected_shapes(config):
    text, vision = config.text, config.vision
    hidden, intermediate = text["hidden_size"], text["intermediate_size"]
    vocab = text["vocab_size"]
    shapes = {
        EMBEDDING: (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        TEXT_PREFIX + "norm.weight": (hidden,),
    }
    for index in range(text["num_hidden_layers"]):
        prefix = f"{TEXT_PREFIX}layers.{index}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + name + ".weight"] = (hidden,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[prefix + f"self_attn.{name}.weight"] = (hidden, hidden)
        for name in ("gate_proj", "up_proj"):
            shapes[prefix + f"mlp.{name}.weight"] = (intermediate, hidden)
        shapes[prefix + "mlp.down_proj.weight"] = (hidden, intermediate)

    width, middle, patch = vision["hidden_size"], vision["intermediate_size"], vision["patch_size"]
    shapes.update({
        VISION_PREFIX + "embeddings.patch_embedding.weight": (width, 3, patch, patch),
        VISION_PREFIX + "embeddings.patch_embedding.bias": (width,),
        VISION_PREFIX + "embeddings.position_embedding.weight": (config.image_token_count, width),
        VISION_PREFIX + "post_layernorm.weight": (width,),
        VISION_PREFIX + "post_layernorm.bias": (width,),
        ALIGNER_PREFIX + "linear1.weight": (hidden, width),
        ALIGNER_PREFIX + "linear1.bias": (hidden,),
        ALIGNER_PREFIX + "linear2.weight": (hidden, hidden),
        ALIGNER_PREFIX + "linear2.bias": (hidden,),
    })
    for index in range(vision["num_hidden_layers"]):
        prefix = f"{VISION_PREFIX}encoder.layers.{index}."
        for name in ("layer_norm1", "layer_norm2"):
            shapes[prefix + name + ".weight"] = (width,)
            shapes[prefix + name + ".bias"] = (width,)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[prefix + f"self_attn.{name}.weight"] = (width, width)
            shapes[prefix + f"self_attn.{name}.bias"] = (width,)
        for name, shape in (("fc1", (middle, width)), ("fc2", (width, middle))):
            shapes[prefix + f"mlp.{name}.weight"] = shape
            shapes[prefix + f"mlp.{name}.bias"] = (shape[0],)
    return shapes


def validate_inventory(shapes, names, metadata):
    actual, expected = set(names), set(shapes)
    if actual != expected:
        raise ValueError(f"DeepSeek-VL tensor inventory differs: missing {sorted(expected - actual)}, "
                         f"unexpected {sorted(actual - expected)}")
    for name, shape in shapes.items():
        actual_shape, dtype = metadata(name)
        if tuple(actual_shape) != shape or dtype != "F16":
            raise ValueError(f"DeepSeek-VL tensor {name} requires FP16 storage and shape {shape}")


class Checkpoint:
    def __init__(self, directory, config):
        self.path = directory / "model.safetensors"
        self.shapes = expected_shapes(config)

    def validate(self):
        with safe_open(self.path, framework="np") as source:
            def metadata(name):
                tensor = source.get_slice(name)
                return tensor.get_shape(), tensor.get_dtype()

            validate_inventory(self.shapes, source.keys(), metadata)

    def embedding(self):
        with safe_open(self.path, framework="np") as source:
            return np.ascontiguousarray(source.get_tensor(EMBEDDING), dtype="<f2")

    def vision(self):
        with safe_open(self.path, framework="np") as source:
            weights = {name.removeprefix(VISION_PREFIX): source.get_tensor(name)
                       for name in self.shapes if name.startswith(VISION_PREFIX)}
            weights.update({name.removeprefix("model."): source.get_tensor(name)
                            for name in self.shapes if name.startswith(ALIGNER_PREFIX)})
        return weights

    def decoder(self):
        with safe_open(self.path, framework="np") as source:
            weights = {name.removeprefix(TEXT_PREFIX): source.get_tensor(name)
                       for name in self.shapes if name.startswith(TEXT_PREFIX) and name != EMBEDDING}
            weights["lm_head.weight"] = source.get_tensor("lm_head.weight")
        return weights
