# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLIPSeg engines at a tiny config: the fp16 build tracks the fp32 build."""

from __future__ import annotations

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import model  # noqa: E402

TEXT_WIDTH, VISION_WIDTH, LAYERS, HEADS, PATCH, GRID = 64, 64, 3, 4, 16, 4
VOCAB, WINDOW, PROJ, REDUCE = 50, 8, 32, 16


def tiny_config() -> dict:
    """A tiny ``config.json`` with the fields the builders and the scale key read."""
    tower = {
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "layer_norm_eps": 1e-5,
        "hidden_act": "quick_gelu",
    }
    return {
        "model_type": "clipseg",
        "projection_dim": PROJ,
        "extract_layers": [0, 1],
        "reduce_dim": REDUCE,
        "conditional_layer": 0,
        "decoder_num_attention_heads": 2,
        "decoder_intermediate_size": 2 * REDUCE,
        "use_complex_transposed_convolution": True,
        "text_config": dict(
            tower,
            hidden_size=TEXT_WIDTH,
            intermediate_size=2 * TEXT_WIDTH,
            vocab_size=VOCAB,
            max_position_embeddings=WINDOW,
        ),
        "vision_config": dict(
            tower,
            hidden_size=VISION_WIDTH,
            intermediate_size=2 * VISION_WIDTH,
            patch_size=PATCH,
            image_size=PATCH * GRID,
        ),
    }


def tiny_weights(cfg: dict, seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights for every tensor both engines read."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix, width):
        return {f"{prefix}.weight": np.ones(width, np.float32), f"{prefix}.bias": normal(width)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    weights: dict[str, np.ndarray] = {}
    for tower, width in (("vision", VISION_WIDTH), ("text", TEXT_WIDTH)):
        for layer in range(LAYERS):
            prefix = f"clip.{tower}_model.encoder.layers.{layer}"
            weights.update(norm(f"{prefix}.layer_norm1", width))
            weights.update(norm(f"{prefix}.layer_norm2", width))
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                weights.update(linear(f"{prefix}.self_attn.{name}", width, width))
            weights.update(linear(f"{prefix}.mlp.fc1", 2 * width, width))
            weights.update(linear(f"{prefix}.mlp.fc2", width, 2 * width))
    weights["clip.text_model.embeddings.token_embedding.weight"] = normal(VOCAB, TEXT_WIDTH)
    weights["clip.text_model.embeddings.position_embedding.weight"] = normal(WINDOW, TEXT_WIDTH)
    weights.update(norm("clip.text_model.final_layer_norm", TEXT_WIDTH))
    weights["clip.text_projection.weight"] = normal(PROJ, TEXT_WIDTH)
    prefix = "clip.vision_model"
    weights[f"{prefix}.embeddings.patch_embedding.weight"] = normal(VISION_WIDTH, 3, PATCH, PATCH)
    weights[f"{prefix}.embeddings.class_embedding"] = normal(VISION_WIDTH)
    weights[f"{prefix}.embeddings.position_embedding.weight"] = normal(
        GRID * GRID + 1, VISION_WIDTH
    )
    weights.update(norm(f"{prefix}.pre_layrnorm", VISION_WIDTH))
    for index in range(len(cfg["extract_layers"])):
        weights.update(linear(f"decoder.reduces.{index}", REDUCE, VISION_WIDTH))
        layer = f"decoder.layers.{index}"
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights.update(linear(f"{layer}.self_attn.{name}", REDUCE, REDUCE))
        weights.update(linear(f"{layer}.mlp.fc1", 2 * REDUCE, REDUCE))
        weights.update(linear(f"{layer}.mlp.fc2", REDUCE, 2 * REDUCE))
        weights.update(norm(f"{layer}.layer_norm1", REDUCE))
        weights.update(norm(f"{layer}.layer_norm2", REDUCE))
    weights.update(linear("decoder.film_mul", REDUCE, PROJ))
    weights.update(linear("decoder.film_add", REDUCE, PROJ))
    conv = "decoder.transposed_convolution"
    weights[f"{conv}.0.weight"] = normal(REDUCE, REDUCE, 3, 3)
    weights[f"{conv}.0.bias"] = normal(REDUCE)
    weights[f"{conv}.2.weight"] = normal(REDUCE, REDUCE // 2, 4, 4)
    weights[f"{conv}.2.bias"] = normal(REDUCE // 2)
    weights[f"{conv}.4.weight"] = normal(REDUCE // 2, 1, 4, 4)
    weights[f"{conv}.4.bias"] = normal(1)
    return weights


class Engine:
    """A deserialized plan that can be run on CUDA tensors."""

    def __init__(self, plan: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def run(self, torch, inputs: dict, output: str):
        out = torch.empty(tuple(self.engine.get_tensor_shape(output)), device="cuda")
        for name, value in inputs.items():
            self.context.set_tensor_address(name, value.data_ptr())
        self.context.set_tensor_address(output, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out


def run_tiny(torch, weights, cfg, precision) -> dict:
    """Build both tiny engines at ``precision`` and run them on fixed random inputs."""
    size = PATCH * GRID
    text = model.build_text(weights, cfg, False, precision)
    mask = model.build_mask(weights, cfg, size, False, precision)
    generator = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(
        0, VOCAB - 1, (WINDOW,), dtype=torch.int32, device="cuda", generator=generator
    )
    eos = torch.tensor([WINDOW - 2], dtype=torch.int32, device="cuda")
    pixels = torch.randn(1, 3, size, size, device="cuda", generator=generator)
    condition = Engine(text).run(
        torch, {"input_ids": ids, "eos_index": eos}, "conditional_embeddings"
    )
    masks = Engine(mask).run(
        torch, {"pixel_values": pixels, "conditional_embeddings": condition}, "masks"
    )
    return {"conditional_embeddings": condition, "masks": masks}


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engines_track_fp32() -> None:
    """The fp16 build (the default) stays close to the fp32 build and is finite."""
    torch = pytest.importorskip("torch")
    cfg = tiny_config()
    weights = tiny_weights(cfg)
    reference = run_tiny(torch, weights, cfg, "fp32")
    actual = run_tiny(torch, weights, cfg, "fp16")
    for name in ("conditional_embeddings", "masks"):
        assert torch.isfinite(actual[name]).all(), name
        cosine = torch.nn.functional.cosine_similarity(
            reference[name].reshape(-1), actual[name].reshape(-1), dim=0
        ).item()
        assert cosine > 0.999, (name, cosine)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("precision", "bf16", "fp16 or fp32"), ("quantization", "fp8", "fp16 or fp32")],
)
def test_build_rejects_unsupported_requests(tmp_path, field, value, match) -> None:
    """Only unquantized fp16 / fp32 builds are accepted."""
    from tensorrt_model_connect import BuildRequest

    fields = {"precision": "fp16", "quantization": None, field: value}
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="clipseg",
        task="image_text_to_foreground_probability_map",
        **fields,
    )
    with pytest.raises(NotImplementedError, match=match):
        model.build(request, None)
