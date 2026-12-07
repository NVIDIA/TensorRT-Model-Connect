# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViLT VQA engine at a tiny config: the fp16 build tracks the fp32 build."""

from __future__ import annotations

import json

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import model  # noqa: E402

WIDTH, LAYERS, HEADS, FFN, VOCAB, LENGTH, LABELS = 64, 2, 4, 128, 50, 12, 5
PATCHES = (model.CANVAS // model.PATCH) ** 2


def tiny_config() -> dict:
    """A tiny ``config.json`` with the fields the builder and the scale key read."""
    return {
        "hidden_size": WIDTH,
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "intermediate_size": FFN,
        "layer_norm_eps": 1e-12,
        "patch_size": model.PATCH,
        "max_position_embeddings": 40,
        "id2label": {str(index): f"answer{index}" for index in range(LABELS)},
    }


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights for every tensor the engine reads."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix, width=WIDTH):
        return {f"{prefix}.weight": np.ones(width, np.float32), f"{prefix}.bias": normal(width)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    prefix = "vilt.embeddings"
    weights = {
        f"{prefix}.text_embeddings.word_embeddings.weight": normal(VOCAB, WIDTH),
        f"{prefix}.text_embeddings.token_type_embeddings.weight": normal(2, WIDTH),
        f"{prefix}.text_embeddings.position_embeddings.weight": normal(40, WIDTH),
        f"{prefix}.token_type_embeddings.weight": normal(2, WIDTH),
        f"{prefix}.patch_embeddings.projection.weight": normal(WIDTH, 3, model.PATCH, model.PATCH),
        f"{prefix}.patch_embeddings.projection.bias": normal(WIDTH),
        f"{prefix}.cls_token": normal(1, 1, WIDTH),
    }
    weights.update(norm(f"{prefix}.text_embeddings.LayerNorm"))
    for layer in range(LAYERS):
        base = f"vilt.encoder.layer.{layer}"
        weights.update(norm(f"{base}.layernorm_before"))
        weights.update(norm(f"{base}.layernorm_after"))
        for name in ("query", "key", "value"):
            weights.update(linear(f"{base}.attention.attention.{name}", WIDTH, WIDTH))
        weights.update(linear(f"{base}.attention.output.dense", WIDTH, WIDTH))
        weights.update(linear(f"{base}.intermediate.dense", FFN, WIDTH))
        weights.update(linear(f"{base}.output.dense", WIDTH, FFN))
    weights.update(norm("vilt.layernorm"))
    weights.update(linear("vilt.pooler.dense", WIDTH, WIDTH))
    weights.update(linear("classifier.0", 2 * WIDTH, WIDTH))
    weights.update(norm("classifier.1", 2 * WIDTH))
    weights.update(linear("classifier.3", LABELS, 2 * WIDTH))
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
        return out.reshape(-1)

    def layer_kinds(self) -> list[str]:
        inspector = self.engine.create_engine_inspector()
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        return [json.dumps(layer) for layer in info["Layers"]]


def tiny_inputs(torch) -> dict:
    """Fixed random inputs: a question with padding and an image covering part of the canvas."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, VOCAB, (LENGTH,), dtype=torch.int32, device="cuda", generator=generator)
    valid = torch.ones(LENGTH, dtype=torch.int32, device="cuda")
    valid[LENGTH - 3 :] = 0
    pixels = torch.randn(1, 3, model.CANVAS, model.CANVAS, device="cuda", generator=generator)
    positions = 0.05 * torch.randn(PATCHES + 1, WIDTH, device="cuda", generator=generator)
    image_valid = torch.zeros(PATCHES + 1, dtype=torch.int32, device="cuda")
    image_valid[: PATCHES // 2] = 1
    return {
        "input_ids": ids,
        "attention_mask": valid,
        "pixel_values": pixels,
        "image_positions": positions,
        "image_mask": image_valid,
    }


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_fp32() -> None:
    """The fp16 build (the default) gives the fp32 logits closely and is finite."""
    torch = pytest.importorskip("torch")
    cfg, weights = tiny_config(), tiny_weights()
    inputs = tiny_inputs(torch)
    reference = Engine(model.build_engine(weights, cfg, LENGTH, precision="fp32"))
    actual = Engine(model.build_engine(weights, cfg, LENGTH, precision="fp16"))
    expected = reference.run(torch, inputs, "logits")
    got = actual.run(torch, inputs, "logits")
    assert torch.isfinite(got).all()
    assert torch.nn.functional.cosine_similarity(expected, got, dim=0).item() > 0.999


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
        family="vilt",
        task="images_text_to_text",
        **fields,
    )
    with pytest.raises(NotImplementedError, match=match):
        model.build(request, None)
