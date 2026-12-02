# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the mixed-window decoder across its exact sliding boundary."""

from dataclasses import replace

import numpy as np
import pytest

from .test_model_contract import config


class _Engine:
    """Drives the engine with the runtime's KV-cache and mask contract."""

    def __init__(self, trt, torch, plan, cfg) -> None:
        self.torch = torch
        self.cfg = cfg
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.stream = self.torch.cuda.Stream()
        self.contexts = []
        for profile in (0, 1):
            context = self.engine.create_execution_context()
            assert context.set_optimization_profile_async(profile, self.stream.cuda_stream)
            self.contexts.append(context)
        width = cfg.kv_width
        # The KV cache is stored in the engine's working precision.
        self.kv_dtype = torch.bfloat16
        self.cache = [
            (
                self.torch.zeros(self.cfg.max_position_embeddings, width, device="cuda", dtype=self.kv_dtype),
                self.torch.zeros(self.cfg.max_position_embeddings, width, device="cuda", dtype=self.kv_dtype),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        self.position = 0

    def run(self, tokens: list[int], profile: int):
        context = self.contexts[profile]
        rows = len(tokens)
        width = self.cfg.max_position_embeddings + rows
        mask = self.torch.full((rows, width), -1.0e4, device="cuda")
        mask[:, : self.position] = 0.0
        for row in range(rows):
            mask[row, self.cfg.max_position_embeddings : self.cfg.max_position_embeddings + row + 1] = 0.0
        tensors = {
            "token_id": self.torch.tensor(tokens, dtype=self.torch.int32, device="cuda"),
            "position_id": self.torch.arange(
                self.position, self.position + rows, dtype=self.torch.int32, device="cuda"
            ),
            "attention_mask": mask,
            "logits": self.torch.empty(1, self.cfg.vocab_size, device="cuda"),
        }
        for layer, (k, v) in enumerate(self.cache):
            tensors[f"cache_k_{layer}"] = k
            tensors[f"cache_v_{layer}"] = v
            for name in (f"present_k_{layer}", f"present_v_{layer}"):
                tensors[name] = self.torch.empty(rows, self.cfg.kv_width, device="cuda", dtype=self.kv_dtype)
        for name in ("token_id", "position_id", "attention_mask"):
            assert context.set_input_shape(name, tuple(tensors[name].shape))
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        self.torch.cuda.synchronize()
        assert context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        for layer, (k, v) in enumerate(self.cache):
            k[self.position : self.position + rows] = tensors[f"present_k_{layer}"]
            v[self.position : self.position + rows] = tensors[f"present_v_{layer}"]
        self.position += rows
        return tensors["logits"][0].clone()


@pytest.mark.gpu
@pytest.mark.trt
def test_prefill_and_decode_match_mixed_window_reference():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers.models.olmo3")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from families.olmo3.checkpoint import BF16, expected_tensors
    from families.olmo3.model import _build_plan

    cfg = config()
    reference_cfg = hf.Olmo3Config(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads, num_key_value_heads=cfg.num_key_value_heads,
        num_hidden_layers=cfg.num_hidden_layers, max_position_embeddings=cfg.max_position_embeddings,
        layer_types=list(cfg.layer_types), sliding_window=cfg.sliding_window,
        rms_norm_eps=cfg.rms_norm_eps, tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "yarn", "rope_theta": cfg.rope_theta, "factor": cfg.rope_factor,
            "attention_factor": cfg.attention_factor, "beta_fast": cfg.beta_fast,
            "beta_slow": cfg.beta_slow,
            "original_max_position_embeddings": cfg.original_max_position_embeddings,
        },
    )
    reference_cfg._attn_implementation = "eager"
    model = hf.Olmo3ForCausalLM(reference_cfg).eval()
    rng = np.random.default_rng(91)
    weights = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            shape = expected_tensors(cfg)[name]
            sample = (
                1 + 0.3 * rng.normal(size=shape)
                if len(shape) == 1
                else rng.normal(size=shape) / shape[-1]**0.5
            )
            weights[name] = np.ascontiguousarray(sample.astype(BF16))
            parameter.copy_(torch.from_numpy(weights[name].astype(np.float32)))
    model = model.to(device="cuda", dtype=torch.float32)
    tokens = [7, 11, 42, 71, 12, 91, 5, 15, 88, 125, 43, 66]
    with torch.inference_mode():
        reference = model(torch.tensor([tokens], device="cuda"), use_cache=False).logits[0]
    assert torch.isfinite(reference).all()

    def rows(window):
        engine_cfg = replace(cfg, sliding_window=window)
        plan, _ = _build_plan(engine_cfg, weights, cfg.max_position_embeddings, False)
        prefill = _Engine(trt, torch, plan, engine_cfg)
        decode = _Engine(trt, torch, plan, engine_cfg)
        prefill_rows = torch.stack([prefill.run(tokens[i:i+2], 0) for i in range(0, len(tokens), 2)])
        decode_rows = torch.stack([decode.run([token], 1) for token in tokens])
        return prefill_rows, decode_rows

    def relative_l2(actual, target):
        return torch.linalg.vector_norm(actual - target, dim=1) / torch.linalg.vector_norm(target, dim=1)

    native_prefill, native_decode = rows(cfg.sliding_window)
    assert torch.all(relative_l2(native_prefill, reference[1::2]) < 0.045)
    assert torch.all(relative_l2(native_decode, reference) < 0.045)
    for off_by_one in (-1, 1):
        wrong_prefill, wrong_decode = rows(cfg.sliding_window + off_by_one)
        assert torch.any(relative_l2(wrong_prefill, reference[1::2]) >= 0.045)
        assert torch.any(relative_l2(wrong_decode, reference) >= 0.045)
