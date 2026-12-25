# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""InstructBLIP work precision: bf16 (the default) tracks fp32 at a tiny model config."""

from __future__ import annotations

import numpy as np
import pytest

SOURCE, QFORMER, CACHE = 16, 8, 12


def tiny_model(seed: int = 0):
    """A resolved tiny config and random float32 weights for every tensor the engines read."""
    from families.instructblip.model import required_shapes, resolve_config

    config = resolve_config(
        {
            "model_type": "instructblip",
            "num_query_tokens": 4,
            "vision_config": {
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "image_size": 16,
                "patch_size": 4,
            },
            "qformer_config": {
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 53,
                "max_position_embeddings": 32,
            },
            "text_config": {
                "model_type": "t5",
                "d_model": 32,
                "d_ff": 48,
                "d_kv": 8,
                "num_heads": 4,
                "num_layers": 2,
                "vocab_size": 71,
                "feed_forward_proj": "gated-gelu",
                "dense_act_fn": "gelu_new",
                "tie_word_embeddings": False,
                "layer_norm_epsilon": 1e-6,
                "decoder_start_token_id": 0,
            },
        }
    )
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in required_shapes(config).items():
        if (
            name.endswith("norm.weight")
            or "layer_norm" in name
            or "LayerNorm.weight" in name
            or name.endswith("layernorm.weight")
        ):
            weights[name] = (1 + rng.normal(0, 0.05, shape)).astype(np.float32)
        else:
            scale = (
                shape[-1] ** -0.5
                if len(shape) == 2 and not name.endswith("embeddings.weight")
                else 0.5
            )
            weights[name] = rng.normal(0, scale, shape).astype(np.float32)
    return config, weights


def run_plan(plan, inputs):
    """Run a serialized plan on numpy ``inputs``; return every float32 output."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = {
        name: torch.from_numpy(np.ascontiguousarray(value)).cuda() for name, value in inputs.items()
    }
    outputs = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            assert engine.get_tensor_dtype(name) == trt.float32
            outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
    for name, tensor in {**tensors, **outputs}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu().numpy() for name, value in outputs.items()}


def _relative(actual, expected):
    expected = np.asarray(expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest.mark.gpu
@pytest.mark.trt
def test_bf16_engines_track_fp32():
    """The bf16 encoder and decoder give the fp32 engines' outputs closely, with fp32 I/O."""
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.instructblip.model import compile_engine

    config, weights = tiny_model()
    rng = np.random.default_rng(1)
    encoder_inputs = {
        "pixel_values": rng.normal(0, 0.5, (1, 3, 16, 16)).astype(np.float32),
        "qformer_ids": rng.integers(0, 53, QFORMER).astype(np.int32),
        "qformer_mask": np.array([1] * 5 + [0] * 3, np.float32),
        "text_ids": rng.integers(0, 71, SOURCE - 4).astype(np.int32),
        "source_mask": np.array([1] * 10 + [0] * 6, np.float32),
    }
    results = {}
    for precision in ("fp32", "bf16"):
        plan = compile_engine(
            config, weights, SOURCE, QFORMER, CACHE, "encoder", precision=precision
        )
        encoded = run_plan(plan, encoder_inputs)
        plan = compile_engine(
            config, weights, SOURCE, QFORMER, CACHE, "decoder", precision=precision
        )
        state = {name: value for name, value in encoded.items() if name.startswith("cross_")}
        for layer in range(2):
            for kind in "kv":
                state[f"past_{kind}_{layer}"] = np.zeros((CACHE, 32), np.float32)
        logits = []
        for position, token in enumerate([0, 5, 17, 3]):
            step = run_plan(
                plan,
                {
                    **state,
                    "input_ids": np.array([token], np.int32),
                    "position": np.array([position], np.int32),
                    "source_mask": encoder_inputs["source_mask"],
                },
            )
            logits.append(step["logits"])
            state.update(
                {
                    "past" + name[7:]: value
                    for name, value in step.items()
                    if name.startswith("present")
                }
            )
        results[precision] = (encoded, np.stack(logits))
    (encoded32, logits32), (encoded16, logits16) = results["fp32"], results["bf16"]
    for name in encoded32:
        assert np.isfinite(encoded16[name]).all()
        assert _relative(encoded16[name], encoded32[name]) < 0.03, name
    assert np.isfinite(logits16).all()
    assert _relative(logits16, logits32) < 0.03
    assert (logits16.argmax(-1) == logits32.argmax(-1)).all()


@pytest.mark.parametrize("precision", ["fp16", "int8"])
def test_unqualified_precision_fails_before_loading(precision, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.instructblip.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "unused.bundle",
        "instructblip",
        "vision_language_generation",
        precision,
    )
    with pytest.raises(ValueError, match="BF16 or FP32"):
        build(request, object())
