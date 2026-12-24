# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dia fp16 build: request checks and a tiny engine against the float32 engine."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest

from families.dia.model import build


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_build_rejects_unqualified_precision(tmp_path, precision) -> None:
    request = BuildRequest(tmp_path, tmp_path / "dia.bundle", "dia", "text_to_speech", "fp16")
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(replace(request, precision=precision), None)


def tiny_logits(precision: str, quant_scale: float | None = None):
    """Logits of a tiny random Dia built at ``precision`` (FP8 projections at ``quant_scale``)."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from transformers import DiaConfig, DiaForConditionalGeneration

    from families.dia.model import compile_engine

    torch.manual_seed(5)
    c = DiaConfig(
        encoder_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            vocab_size=64,
        ),
        decoder_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            cross_hidden_size=64,
            cross_num_attention_heads=4,
            cross_num_key_value_heads=4,
            cross_head_dim=16,
            vocab_size=40,
            num_channels=3,
            bos_token_id=38,
            eos_token_id=36,
            pad_token_id=37,
        ),
        delay_pattern=[0, 2, 3],
    ).to_dict()
    model = DiaForConditionalGeneration(DiaConfig(**c)).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    quant = None
    if quant_scale is not None:
        from families.dia.quantization import DiaQuantContext, projections

        layers = dict(num_hidden_layers=2)
        names = projections(dict(encoder_config=layers, decoder_config=layers))
        quant = DiaQuantContext({name: quant_scale for name in names})
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    generator = torch.Generator().manual_seed(9)
    ids = torch.randint(3, 64, (1, 16), dtype=torch.int32, generator=generator).cuda()
    mask = torch.zeros(1, 1, 1, 16, device="cuda")
    mask[..., 11:] = -1e30
    audio = torch.randint(0, 36, (1, 24, 3), dtype=torch.int32, generator=generator).cuda()
    last = torch.tensor([9], dtype=torch.int32, device="cuda")

    def run(plan, inputs):
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        for name, value in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    plans = [
        compile_engine(weights, c, mode, 16, 24, precision=precision, quant=quant)
        for mode in ("encoder", "decoder")
    ]
    memory = run(plans[0], dict(input_ids=ids, text_mask=mask))["encoder_hidden"]
    assert memory.dtype == torch.float32
    feed = dict(audio_ids=audio, encoder_hidden=memory, text_mask=mask, last_index=last)
    logits = run(plans[1], feed)["logits"].cpu()
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    return logits


def test_tiny_fp16_engine_follows_fp32() -> None:
    expected = tiny_logits("fp32")
    error = float((tiny_logits("fp16") - expected).abs().max())
    assert error <= 0.01 * float(expected.abs().max()), error
