# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU check: fp16 and FP32 engines of a small random Nougat build, run and agree."""

import numpy as np
import pytest

from families.nougat import swin
from families.nougat.config import Decoder, Encoder
from families.nougat.weights import tensor_shapes
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

ENCODER = Encoder(height=224, width=224, depths=(2, 2, 2, 2), heads=(1, 2, 4, 8), width_first=16)
DECODER = Decoder(
    num_layers=2,
    num_heads=2,
    hidden_size=128,
    intermediate_size=256,
    max_positions=64,
    vocab_size=96,
)
CAPACITY = 8


def random_weights(seed=0):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in tensor_shapes(ENCODER, DECODER).items():
        if name.endswith("relative_position_index"):
            weights[name] = swin.relative_position_index(ENCODER.window).astype(np.int64)
        elif name.endswith(("norm.weight", "layer_norm.weight", "layernorm_embedding.weight")):
            weights[name] = (1 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:
            weights[name] = (0.05 * rng.standard_normal(shape)).astype(np.float32)
    return weights


def build_plans(weights, dtype):
    import tensorrt as trt

    from families.nougat import decoder, model

    def encode(network):
        pixels = network.add_input(
            "pixel_values", trt.float32, (1, 3, ENCODER.height, ENCODER.width)
        )
        states = swin.encode(network, pixels, weights, ENCODER, dtype)
        decoder.cross_attention_inputs(network, states, weights, DECODER)

    def decode(network):
        decoder.decode(network, weights, DECODER, ENCODER.sequence_length, CAPACITY, dtype)

    return model._serialize("encoder", False, encode), model._serialize("decoder", False, decode)


def run(plans, pixels, tokens):
    import tensorrt as trt
    import torch

    torch_dtype = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}
    logger = trt.Logger(trt.Logger.WARNING)
    buffers, contexts = {}, []
    for plan in plans:
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if name not in buffers:
                shape = tuple(engine.get_tensor_shape(name))
                dtype = torch_dtype[engine.get_tensor_dtype(name)]
                buffers[name] = torch.zeros(shape, dtype=dtype, device="cuda")
            context.set_tensor_address(name, buffers[name].data_ptr())
        contexts.append((engine, context))
    stream = torch.cuda.current_stream().cuda_stream
    buffers["pixel_values"].copy_(pixels)
    assert contexts[0][1].execute_async_v3(stream)
    logits = []
    for position, token in enumerate(tokens):
        buffers["token_id"].fill_(token)
        buffers["position"].fill_(position)
        assert contexts[1][1].execute_async_v3(stream)
        for new, cache in (("new_key", "cache_key"), ("new_value", "cache_value")):
            buffers[cache][:, :, position : position + 1].copy_(buffers[new])
        logits.append(buffers["logits"][0].float().cpu().clone())
    torch.cuda.synchronize()
    return torch.stack(logits)


@covers_variant(precision="fp16")
def test_fp16_engines_match_fp32_engines():
    import torch

    weights = random_weights()
    pixels = torch.from_numpy(
        np.random.default_rng(1).standard_normal((1, 3, ENCODER.height, ENCODER.width))
    ).float()
    tokens = [0, 5, 17, 42, 7]
    reference = run(build_plans(weights, np.float32), pixels, tokens)
    result = run(build_plans(weights, np.float16), pixels, tokens)
    assert torch.isfinite(result).all()
    cosine = torch.nn.functional.cosine_similarity(result, reference, dim=1)
    assert cosine.min() > 0.999, cosine
    assert torch.equal(result.argmax(1), reference.argmax(1))
