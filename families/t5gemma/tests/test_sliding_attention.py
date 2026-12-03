# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare real TensorRT encoder and decoder window boundaries with Transformers."""

from dataclasses import replace

import pytest

from families.t5gemma.config import parse_config


_SLOTS = 8
_WINDOW = 3
_SOURCE = [4, 8, 40, 7, 2, 12, 19]
_TARGET = [2, 7, 9, 12, 32, 15, 20, 44]


class _TensorSource:
    def __init__(self, tensors):
        self.tensors = tensors

    def get_tensor(self, name):
        return self.tensors[name]


def _checkpoint(torch):
    from transformers import T5GemmaConfig, T5GemmaForConditionalGeneration

    module = {
        "model_type": "t5_gemma_module",
        "hidden_size": 32,
        "intermediate_size": 48,
        "vocab_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": _WINDOW,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": _SLOTS,
        "query_pre_attn_scalar": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "initializer_range": 0.2,
    }
    decoder = {**module, "is_decoder": True, "cross_attention_hidden_size": 32}
    raw = {
        "model_type": "t5gemma",
        "architectures": ["T5GemmaForConditionalGeneration"],
        "is_encoder_decoder": True,
        "encoder": module,
        "decoder": decoder,
    }
    cfg = parse_config(raw, {"bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0}, _SLOTS)
    model_cfg = T5GemmaConfig(
        encoder=module,
        decoder=decoder,
        vocab_size=64,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1234)
        model = T5GemmaForConditionalGeneration(model_cfg).eval()
    weights = _TensorSource(model.state_dict())
    return cfg, model, weights


class _Engine:
    def __init__(self, construct, cfg, weights):
        import tensorrt as trt

        from families.t5gemma.graph import Graph, network_builder

        self.logger, builder, network, options = network_builder(False)
        graph = Graph(network, {name: weights for name in weights.tensors})
        construct(graph, cfg)
        plan = builder.build_serialized_network(network, options)
        assert plan is not None
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()
        assert self.context is not None
        self.outputs = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
            == trt.TensorIOMode.OUTPUT
        ]

    def __call__(self, torch, inputs):
        outputs = {
            name: torch.empty(tuple(self.engine.get_tensor_shape(name)), device="cuda")
            for name in self.outputs
        }
        for name, tensor in {**inputs, **outputs}.items():
            assert self.context.set_tensor_address(name, tensor.data_ptr())
        stream = torch.cuda.current_stream()
        assert self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs


def _encoder_outputs(torch, model, engine, source=_SOURCE):
    ids = torch.tensor([source], device="cuda")
    mask = torch.ones_like(ids)
    encoded = model.get_encoder()(ids, attention_mask=mask)
    expected = {}
    for index, layer in enumerate(model.get_decoder().layers):
        for role in ("k", "v"):
            projection = getattr(layer.cross_attn, f"{role}_proj")
            expected[f"cross_{role}_{index}"] = projection(encoded.last_hidden_state)[0]
    result = engine(
        torch,
        {
            "input_ids": torch.tensor(
                source + [0] * (_SLOTS - len(source)), device="cuda", dtype=torch.int32
            ),
            "source_length": torch.tensor([len(source)], device="cuda", dtype=torch.int32),
        },
    )
    return encoded, mask, expected, result


def _decode_step(torch, engine, cfg, inputs, token, position):
    inputs["token_id"].fill_(token)
    inputs["position"].fill_(position)
    outputs = engine(torch, inputs)
    for index in range(len(cfg.decoder.layers)):
        for role in ("k", "v"):
            inputs[f"cache_{role}_{index}"][position].copy_(outputs[f"present_{role}_{index}"][0])
    return outputs["logits"][0]


def _decoder_logits(torch, model, engine, cfg, encoded, mask, cross):
    integer = dict(device="cuda", dtype=torch.int32)
    inputs = {
        **cross,
        "token_id": torch.empty(1, **integer),
        "position": torch.empty(1, **integer),
        "source_length": torch.tensor([len(_SOURCE)], **integer),
    }
    for index in range(len(cfg.decoder.layers)):
        for role in ("k", "v"):
            inputs[f"cache_{role}_{index}"] = torch.zeros(
                (_SLOTS, cfg.decoder.kv_width), device="cuda"
            )
    logits, expected = [], []
    for position, token in enumerate(_TARGET):
        logits.append(_decode_step(torch, engine, cfg, inputs, token, position))
        target = torch.tensor([_TARGET[: position + 1]], device="cuda")
        reference = model(
            encoder_outputs=encoded,
            attention_mask=mask,
            decoder_input_ids=target,
            use_cache=False,
        ).logits
        expected.append(reference[0, -1])
    return torch.stack(logits), torch.stack(expected)


@pytest.fixture
def fp32_torch():
    import torch

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield torch
    finally:
        torch.set_float32_matmul_precision(precision)


@pytest.mark.trt
def test_sliding_attention_matches_transformers_at_window_edges(fp32_torch):
    from families.t5gemma.engines import _decoder, _encoder

    torch = fp32_torch
    assert torch.cuda.is_available()
    cfg, model, weights = _checkpoint(torch)
    model = model.cuda()
    comparisons = {"rtol": 2e-4, "atol": 2e-5}

    with torch.inference_mode():
        encoder = _Engine(_encoder, cfg, weights)
        encoded, mask, expected, cross = _encoder_outputs(torch, model, encoder)
        for key, value in expected.items():
            torch.testing.assert_close(cross[key][: len(_SOURCE)], value, **comparisons)
        _, _, full_expected, full_cross = _encoder_outputs(torch, model, encoder, _SOURCE + [23])
        for key, value in full_expected.items():
            torch.testing.assert_close(full_cross[key], value, **comparisons)
        actual, reference = _decoder_logits(
            torch, model, _Engine(_decoder, cfg, weights), cfg, encoded, mask, cross
        )
        torch.testing.assert_close(actual, reference, **comparisons)
        for wrong_window in (_WINDOW - 1, _WINDOW + 1):
            wrong_encoder = replace(cfg, encoder=replace(cfg.encoder, window=wrong_window))
            *_, wrong_cross = _encoder_outputs(
                torch, model, _Engine(_encoder, wrong_encoder, weights)
            )
            assert any(
                not torch.allclose(wrong_cross[key][: len(_SOURCE)], value, **comparisons)
                for key, value in expected.items()
            )
            wrong_decoder = replace(cfg, decoder=replace(cfg.decoder, window=wrong_window))
            wrong, _ = _decoder_logits(
                torch, model, _Engine(_decoder, wrong_decoder, weights), cfg, encoded, mask, cross
            )
            torch.testing.assert_close(wrong[0], reference[0], **comparisons)
            assert not torch.allclose(wrong[-1], reference[-1], **comparisons)
