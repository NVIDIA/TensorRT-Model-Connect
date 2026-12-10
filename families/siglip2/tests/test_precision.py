# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SigLIP 2 engines at a tiny config: the fp16 build (the default) tracks the fp32 build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.siglip2 import config as config_module, model as model_module  # noqa: E402

from .test_model import _GRID, _HIDDEN, _INTERMEDIATE, _LAYERS, _PATCH, _VOCAB, _WINDOW  # noqa: E402
from .test_model import _model_dir  # noqa: E402

PATCHES = 12


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights for every tensor both engines read."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix):
        return {f"{prefix}.weight": np.ones(_HIDDEN, np.float32), f"{prefix}.bias": normal(_HIDDEN)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    weights = {"logit_scale": np.zeros((1,), np.float32), "logit_bias": np.zeros((1,), np.float32)}
    for prefix in ("text_model", "vision_model"):
        for index in range(_LAYERS):
            base = f"{prefix}.encoder.layers.{index}"
            weights.update(norm(f"{base}.layer_norm1"))
            weights.update(norm(f"{base}.layer_norm2"))
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                weights.update(linear(f"{base}.self_attn.{name}", _HIDDEN, _HIDDEN))
            weights.update(linear(f"{base}.mlp.fc1", _INTERMEDIATE, _HIDDEN))
            weights.update(linear(f"{base}.mlp.fc2", _HIDDEN, _INTERMEDIATE))
    weights["text_model.embeddings.token_embedding.weight"] = normal(_VOCAB, _HIDDEN)
    weights["text_model.embeddings.position_embedding.weight"] = normal(_WINDOW, _HIDDEN)
    weights.update(norm("text_model.final_layer_norm"))
    weights.update(linear("text_model.head", _HIDDEN, _HIDDEN))
    weights.update(linear("vision_model.embeddings.patch_embedding", _HIDDEN, 3 * _PATCH * _PATCH))
    weights["vision_model.embeddings.position_embedding.weight"] = normal(_GRID * _GRID, _HIDDEN)
    weights.update(norm("vision_model.post_layernorm"))
    weights["vision_model.head.probe"] = normal(1, 1, _HIDDEN)
    weights["vision_model.head.attention.in_proj_weight"] = normal(3 * _HIDDEN, _HIDDEN)
    weights["vision_model.head.attention.in_proj_bias"] = normal(3 * _HIDDEN)
    weights.update(linear("vision_model.head.attention.out_proj", _HIDDEN, _HIDDEN))
    weights.update(norm("vision_model.head.layernorm"))
    weights.update(linear("vision_model.head.mlp.fc1", _INTERMEDIATE, _HIDDEN))
    weights.update(linear("vision_model.head.mlp.fc2", _HIDDEN, _INTERMEDIATE))
    return weights


def tiny_config(tmp_path: Path, weights: dict) -> dict:
    """The resolved config of the tiny checkpoint (four heads per tower)."""
    config = {
        "architectures": ["Siglip2Model"],
        "model_type": "siglip2",
        "text_config": {"num_attention_heads": 4},
        "vision_config": {"num_attention_heads": 4},
    }
    return config_module.resolve(_model_dir(tmp_path, config=config), weights)


class Engine:
    """A deserialized plan that can be run on CUDA tensors."""

    def __init__(self, plan: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def run(self, torch, inputs: dict, output: str):
        for name, value in inputs.items():
            self.context.set_input_shape(name, tuple(value.shape))
            self.context.set_tensor_address(name, value.data_ptr())
        out = torch.empty(tuple(self.context.get_tensor_shape(output)), device="cuda")
        self.context.set_tensor_address(output, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out.reshape(-1)

    def layer_kinds(self) -> list[str]:
        inspector = self.engine.create_engine_inspector()
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        return [json.dumps(layer) for layer in info["Layers"]]


def run_tiny(torch, weights, cfg, precision, quant_ctx=None) -> dict:
    """Build both tiny engines at ``precision`` and run them on fixed random inputs."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    vision = cfg["vision"]
    pixels = torch.randn(PATCHES, vision["patch_features"], device="cuda", generator=generator)
    taps = torch.rand(PATCHES, vision["num_positions"], device="cuda", generator=generator)
    taps = taps / taps.sum(-1, keepdim=True)
    ids = torch.randint(
        0,
        _VOCAB,
        (cfg["text"]["max_text_len"],),
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )
    kwargs = {"precision": precision}
    if quant_ctx is not None:
        kwargs["quant_ctx"] = quant_ctx
    vision_plan = model_module.build_vision_engine(weights, cfg, **kwargs)
    text_plan = model_module.build_text_engine(weights, cfg, **kwargs)
    return {
        "image_embeds": Engine(vision_plan).run(
            torch, {"pixel_values": pixels, "position_weights": taps}, "image_embeds"
        ),
        "text_embeds": Engine(text_plan).run(torch, {"input_ids": ids}, "text_embeds"),
        "plans": (vision_plan, text_plan),
    }


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engines_track_fp32(tmp_path: Path) -> None:
    """The fp16 towers (norms in fp32) give the fp32 embeddings closely and are finite."""
    torch = pytest.importorskip("torch")
    weights = tiny_weights()
    cfg = tiny_config(tmp_path, weights)
    reference = run_tiny(torch, weights, cfg, "fp32")
    actual = run_tiny(torch, weights, cfg, "fp16")
    for name in ("image_embeds", "text_embeds"):
        assert torch.isfinite(actual[name]).all(), name
        cosine = torch.nn.functional.cosine_similarity(reference[name], actual[name], dim=0).item()
        assert cosine > 0.999, (name, cosine)
