# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests: fp16 and fp32 engines of a small random MetaCLIP 2 agree."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

WIDTH, HEADS, LAYERS, INNER, PROJECTION = 64, 4, 2, 256, 32
SIZE, PATCH, LENGTH, VOCAB = 32, 16, 8, 50


def _write_checkpoint(path):
    from safetensors.numpy import save_file

    rng = np.random.default_rng(0)
    patches = (SIZE // PATCH) ** 2
    shapes = {
        "vision_model.embeddings.patch_embedding.weight": (WIDTH, 3, PATCH, PATCH),
        "vision_model.embeddings.class_embedding": (WIDTH,),
        "vision_model.embeddings.position_embedding.weight": (patches + 1, WIDTH),
        "vision_model.pre_layrnorm": None,
        "vision_model.post_layernorm": None,
        "visual_projection.weight": (PROJECTION, WIDTH),
        "text_model.embeddings.token_embedding.weight": (VOCAB, WIDTH),
        "text_model.embeddings.position_embedding.weight": (LENGTH, WIDTH),
        "text_model.final_layer_norm": None,
        "text_projection.weight": (PROJECTION, WIDTH),
    }
    for tower in ("vision_model", "text_model"):
        for index in range(LAYERS):
            base = f"{tower}.encoder.layers.{index}"
            for key in ("q_proj", "k_proj", "v_proj", "out_proj"):
                shapes[f"{base}.self_attn.{key}.weight"] = (WIDTH, WIDTH)
                shapes[f"{base}.self_attn.{key}.bias"] = (WIDTH,)
            shapes[f"{base}.mlp.fc1.weight"] = (INNER, WIDTH)
            shapes[f"{base}.mlp.fc1.bias"] = (INNER,)
            shapes[f"{base}.mlp.fc2.weight"] = (WIDTH, INNER)
            shapes[f"{base}.mlp.fc2.bias"] = (WIDTH,)
            shapes[f"{base}.layer_norm1"] = None
            shapes[f"{base}.layer_norm2"] = None
    tensors = {}
    for name, shape in shapes.items():
        if shape is None:  # layer norm
            tensors[name + ".weight"] = rng.uniform(0.5, 1.5, WIDTH).astype(np.float32)
            tensors[name + ".bias"] = (0.1 * rng.standard_normal(WIDTH)).astype(np.float32)
        elif len(shape) == 1:
            tensors[name] = (0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:  # He-scaled weights keep the random activations in range
            scale = np.sqrt(2.0 / np.prod(shape[1:]))
            tensors[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    save_file(tensors, str(path))


def _embeddings(path, dtype):
    import tensorrt as trt
    import torch
    from safetensors import safe_open

    from families.metaclip_2.config import Tower
    from families.metaclip_2.model import Weights, serialize, text_output, vision_output

    cfg = Tower(WIDTH, LAYERS, HEADS, INNER, 1e-5)
    with safe_open(path, framework="numpy") as handle:
        weights = Weights(handle)
        vision_plan = serialize(
            False,
            "image_embeds",
            lambda net: vision_output(net, weights, cfg, SIZE, PATCH, PROJECTION, dtype),
        )
        text_plan = serialize(
            False,
            "text_embeds",
            lambda net: text_output(net, weights, cfg, LENGTH, LENGTH, VOCAB, PROJECTION, dtype),
        )
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    pixels = torch.from_numpy(
        np.random.default_rng(1).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
    ).cuda()
    ids = torch.tensor([0, 7, 12, 31, 2, 1, 1, 1], dtype=torch.int32, device="cuda")
    eos = torch.tensor([4], dtype=torch.int32, device="cuda")
    result = []
    stream = torch.cuda.Stream()
    for plan, name, inputs in (
        (vision_plan, "image_embeds", {"pixel_values": pixels}),
        (text_plan, "text_embeds", {"input_ids": ids, "eos_index": eos}),
    ):
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine.get_tensor_dtype(name) == trt.float32
        context = engine.create_execution_context()
        output = torch.empty((1, PROJECTION), dtype=torch.float32, device="cuda")
        for key, value in inputs.items():
            context.set_tensor_address(key, value.data_ptr())
        context.set_tensor_address(name, output.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        result.append(output.cpu().numpy())
    return result


@covers_variant(precision="fp32")
def test_fp32_engines_run(tmp_path):
    path = tmp_path / "model.safetensors"
    _write_checkpoint(path)
    for embeds in _embeddings(path, np.float32):
        assert np.isfinite(embeds).all()
        assert embeds.std() > 0.05


@covers_variant(precision="fp16")
def test_fp16_and_fp32_engines_agree(tmp_path):
    path = tmp_path / "model.safetensors"
    _write_checkpoint(path)
    fp32 = _embeddings(path, np.float32)
    fp16 = _embeddings(path, np.float16)
    for low, high in zip(fp16, fp32, strict=True):
        assert np.isfinite(low).all()
        cosine = float((low * high).sum() / (np.linalg.norm(low) * np.linalg.norm(high)))
        assert cosine > 0.999
        np.testing.assert_allclose(low, high, atol=0.05 * float(np.abs(high).max()))
