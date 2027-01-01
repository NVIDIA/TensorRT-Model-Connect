# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small translation encoder/decoder stages, padding positions and tied logits."""


def check_stages():
    for precision, tolerance in (("fp32", 5e-5), ("fp16", 2e-2)):
        _check_stages(precision, tolerance)
    # FP8 on FP16: every projection quantized, scales from this model's own inputs.
    _check_stages("fp16", None, fp8=True)


def _compare(actual, expected, tolerance):
    import torch

    if tolerance is not None:
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        return
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert cosine > 0.98, float(cosine)


def _fp8_context(model, c):
    """A ``QuantContext`` with input scales ``amax / 448`` of this tiny model's projections."""
    import torch
    from families.seamless_m4t.quantization import QuantContext, projection_names

    names = projection_names(c.to_dict())
    modules = dict(model.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(module, inputs, output):
            amax[name] = max(amax[name], float(inputs[0].abs().max()))

        return record

    handles = [modules[name].register_forward_hook(hook(name)) for name in names]
    with torch.inference_mode():
        for length in (7, 16):
            ids = torch.randint(4, 97, (1, length))
            model(input_ids=ids, decoder_input_ids=torch.randint(4, 97, (1, length)))
    for handle in handles:
        handle.remove()
    return QuantContext({name: value / 448 for name, value in amax.items()})


def _check_stages(precision, tolerance, fp8=False):
    import torch
    import tensorrt as trt
    from transformers import SeamlessM4TConfig, SeamlessM4TForTextToText
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.seamless_m4t.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(443)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = SeamlessM4TConfig(
        hidden_size=32,
        vocab_size=97,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=48,
        decoder_ffn_dim=48,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        decoder_start_token_id=3,
    )
    model = SeamlessM4TForTextToText(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    quant = _fp8_context(model, c) if fp8 else None
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode in ("encoder", "decoder"):
        e = runtime.deserialize_cuda_engine(
            compile_engine(
                weights,
                c.to_dict(),
                mode,
                capacity=16,
                debug=True,
                precision=precision,
                quant=quant,
            )
        )
        assert e is not None
        engines[mode] = e, e.create_execution_context()

    def run(mode, inputs):
        e, ctx = engines[mode]
        values = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(e.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**values, **outputs}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    model = model.cuda().eval()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for length in (7, 16):
            ids = torch.randint(4, 97, (1, 16), device="cuda")
            ids[:, length:] = 0
            mask = (ids != 0).to(torch.float32)
            positions = torch.cumsum(mask.to(torch.int32), 1) * mask.to(torch.int32)
            additive = (mask[:, None, None] - 1) * 1e30
            expected = {}
            handles = []

            def hook(name):
                def capture(m, a, o):
                    expected[name] = o.detach().cpu()

                return capture

            for i, layer in enumerate(model.text_encoder.layers):
                handles.append(layer.register_forward_hook(hook(f"encoder_{i}")))
            memory = model.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            expected["encoder_hidden"] = memory.cpu()
            expected["encoder_embedding"] = (
                model.text_encoder.embed_tokens(ids) + model.text_encoder.embed_positions(ids)
            ).cpu()
            actual = run(
                "encoder",
                dict(
                    input_ids=ids.to(torch.int32),
                    position_ids=positions.to(torch.int32),
                    attention_mask=additive,
                ),
            )
            for name, value in expected.items():
                _compare(actual[name], value, tolerance)
                print(precision, fp8, length, name, float((actual[name] - value).abs().max()))
            for handle in handles:
                handle.remove()
            decoded = torch.randint(4, 97, (1, 16), device="cuda")
            decoded[:, length:] = 0
            posmask = (decoded != 0).to(torch.int32)
            pos = torch.cumsum(posmask, 1) * posmask
            expected = {}
            handles = []
            for i, layer in enumerate(model.text_decoder.layers):
                handles.append(layer.register_forward_hook(hook(f"decoder_{i}")))
            output = model(
                input_ids=ids, attention_mask=mask, decoder_input_ids=decoded, use_cache=False
            )
            expected["decoder_embedding"] = (
                model.text_decoder.embed_tokens(decoded)
                + model.text_decoder.embed_positions(decoded)
            ).cpu()
            expected["logits"] = output.logits[:, length - 1 : length].cpu()
            actual = run(
                "decoder",
                dict(
                    input_ids=decoded.to(torch.int32),
                    position_ids=pos.to(torch.int32),
                    encoder_hidden=memory,
                    attention_mask=additive,
                    last_index=torch.tensor([length - 1], device="cuda", dtype=torch.int32),
                ),
            )
            for name, value in expected.items():
                _compare(actual[name], value, tolerance)
                print(precision, fp8, length, name, float((actual[name] - value).abs().max()))
            for handle in handles:
                handle.remove()
