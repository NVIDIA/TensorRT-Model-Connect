# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny CPM-Ant engines: fp16 against FP32, build options."""

from types import SimpleNamespace

import numpy as np
import pytest

from families.cpmant.checkpoint import Config, expected_shapes
from families.cpmant.tests.test_checkpoint import CONFIG

# A small model with the attention geometry of CPM-Ant-10B (32 heads of 128) and a
# cache whose unused rows must be masked.
TINY = {
    **CONFIG,
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 32,
    "dim_head": 128,
    "dim_ff": 1024,
    "vocab_size": 256,
    "prompt_length": 32,
    "position_bias_num_buckets": 512,
    "position_bias_max_distance": 2048,
}
CAPACITY = 160
PREFIX = list(range(6, 70))


def random_weights(config: Config, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in expected_shapes(config).items():
        if name.endswith("layernorm.weight") or "layernorm_before" in name:
            weights[name] = (1 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:
            weights[name] = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)
    # A position bias as large as the trained model's.
    weights["position_bias.relative_attention_bias"] *= 30
    return weights


class Runner:
    """Drives both profiles of one engine with the native runtime's cache protocol."""

    def __init__(self, plan: bytes, config: Config, capacity: int):
        import tensorrt as trt
        import torch

        self.torch, self.config, self.capacity = torch, config, capacity
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.stream = torch.cuda.Stream()
        self.contexts = []
        for profile in (0, 1):
            context = self.engine.create_execution_context()
            context.set_optimization_profile_async(profile, self.stream.cuda_stream)
            self.contexts.append(context)
        dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[
            self.engine.get_tensor_dtype("cache_k_0")
        ]
        shape = (1, config.num_attention_heads, capacity, config.dim_head)
        self.buffers = {
            "logits": torch.empty((1, config.vocab_size), dtype=torch.float32, device="cuda")
        }
        for index in range(config.num_hidden_layers):
            for kind in "kv":
                cache = torch.full(shape, float("nan"), dtype=dtype, device="cuda")
                self.buffers[f"cache_{kind}_{index}"] = cache
                self.buffers[f"present_{kind}_{index}"] = cache
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if name not in self.buffers and mode == trt.TensorIOMode.OUTPUT:
                self.buffers[name] = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
        for context in self.contexts:
            for name, tensor in self.buffers.items():
                context.set_tensor_address(name, tensor.data_ptr())
        self.key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
        self.length = 0

    def step(self, tokens: list[int]) -> np.ndarray:
        torch = self.torch
        count = len(tokens)
        context = self.contexts[0 if self.length == 0 else 1]
        inputs = {
            "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(
                self.length, self.length + count, dtype=torch.int32, device="cuda"
            ),
            "cache_write_indices": torch.tensor([self.length], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor(
                [self.length + count], dtype=torch.int32, device="cuda"
            ),
        }
        for name, tensor in inputs.items():
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        rows = min((self.length + count + 31) // 32 * 32, self.capacity)
        context.set_input_shape("key_positions", (rows,))
        context.set_tensor_address("key_positions", self.key_positions.data_ptr())
        torch.cuda.synchronize()
        assert context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        self.length += count
        return self.buffers["logits"].cpu().numpy()[0]

    def generate(self, prefix: list[int], steps: int) -> list[np.ndarray]:
        config = self.config
        trained = [
            config.vocab_size + 2 * config.prompt_length + offset
            for offset in range(config.prompt_length)
        ]
        rows = [self.step(trained + prefix)]
        for token in range(steps):
            rows.append(self.step([5 + token]))
        return rows


def _logits(precision: str, weights, config):
    from families.cpmant.graph import build_engine

    plan = build_engine(config, weights, capacity=CAPACITY, verbose=False, precision=precision)
    return np.stack(Runner(plan, config, CAPACITY).generate(PREFIX, 8))


def test_fp16_engine_matches_fp32_engine():
    # TensorRT 11.5 got this wrong with a -inf masked attention score (top-1 agreement 0).
    config = Config.from_dict(TINY)
    weights = random_weights(config)
    fp32 = _logits("fp32", weights, config)
    fp16 = _logits("fp16", weights, config)
    assert np.isfinite(fp16).all()
    np.testing.assert_allclose(fp16, fp32, atol=2e-2, rtol=0)
    assert (fp16[:, 1:].argmax(-1) == fp32[:, 1:].argmax(-1)).all()


def _request(**overrides):
    fields = dict(
        task="text_continuation",
        backend="trt",
        precision="fp16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        quantization=None,
        fp32_layers=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        model_dir="/nonexistent-cpmant-checkpoint",
        max_sequence_length=None,
        verbose=False,
    )
    return SimpleNamespace(**{**fields, **overrides})


@pytest.mark.parametrize("precision", ["bf16", "fp8", "int8"])
def test_build_refuses_other_precisions(precision):
    from families.cpmant.model import build

    with pytest.raises(ValueError, match="fp16 or FP32"):
        build(_request(precision=precision), None)


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_build_accepts_fp16_and_fp32(precision):
    from families.cpmant.model import build

    # Validation passes; the missing checkpoint is the first error.
    with pytest.raises(FileNotFoundError):
        build(_request(precision=precision), None)
