# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded ProbSparse, circular distillation and autoregressive mean stage checks."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import InformerConfig, InformerForPrediction
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.informer.model import compile_engine, attention_samples

    torch.set_num_threads(8)
    torch.manual_seed(359)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = InformerConfig(
        context_length=12,
        prediction_length=4,
        d_model=16,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=24,
        decoder_ffn_dim=24,
        sampling_factor=2,
        attention_type="prob",
        distil=True,
        distribution_output="student_t",
        scaling="mean",
        num_static_categorical_features=1,
        cardinality=[4],
        embedding_dimension=[2],
        num_time_features=2,
        lags_sequence=[1, 3, 5],
    )
    model = InformerForPrediction(c).eval()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            with torch.no_grad():
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    enc_samples, dec_samples, memory_length = attention_samples(c.to_dict())
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def load(plan):
        e = runtime.deserialize_cuda_engine(plan)
        assert e is not None
        return e, e.create_execution_context()

    enc = load(compile_engine(weights, c.to_dict(), "encoder", enc_samples, debug=True))
    dec = [
        load(compile_engine(weights, c.to_dict(), "decoder", samples, i, memory_length, debug=True))
        for i, samples in enumerate(dec_samples, 1)
    ]

    def run(pair, inputs):
        e, ctx = pair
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
    past = c.context_length + max(c.lags_sequence)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for missing in (False, True):
            values = torch.arange(1, past + 1, device="cuda", dtype=torch.float32)[None] * 0.13
            mask = torch.ones_like(values)
            if missing:
                mask[:, ::3] = 0
                values[:, ::3] = 0
            past_features = torch.linspace(-0.4, 0.4, past * 2, device="cuda").reshape(1, past, 2)
            future_features = torch.linspace(
                0.4, 0.7, c.prediction_length * 2, device="cuda"
            ).reshape(1, c.prediction_length, 2)
            category = torch.tensor([[2]], device="cuda")
            net, loc, scale, static = model.model.create_network_inputs(
                values, past_features, static_categorical_features=category, past_observed_mask=mask
            )
            expected = {}
            handles = []

            def hook(name):
                def capture(m, a, o):
                    expected[name] = o.detach().cpu()

                return capture

            for i, layer in enumerate(model.model.encoder.layers):
                handles.append(layer.register_forward_hook(hook(f"encoder_{i}")))
            for i, layer in enumerate(model.model.encoder.conv_layers):
                if layer is not None:
                    handles.append(layer.register_forward_hook(hook(f"distil_{i}")))
            torch.manual_seed(0)
            memory = model.model.encoder(inputs_embeds=net).last_hidden_state
            history = (values - loc) / scale
            features = torch.cat(
                [static[:, None].expand(-1, c.prediction_length, -1), future_features], -1
            )
            expected.update(
                encoder_hidden=memory.cpu(),
                scale=scale.cpu(),
                normalized_history=history.cpu(),
                future_features=features.cpu(),
            )
            actual = run(
                enc,
                dict(
                    past_values=values,
                    observed_mask=mask,
                    past_time_features=past_features,
                    future_time_features=future_features,
                    static_category=category.to(torch.int32),
                ),
            )
            for name, value in expected.items():
                torch.testing.assert_close(actual[name], value, atol=5e-5, rtol=5e-5)
                print("encoder", missing, name, float((actual[name] - value).abs().max()))
            for handle in handles:
                handle.remove()
            for step in range(1, c.prediction_length + 1):
                expected = {}
                handles = [
                    layer.register_forward_hook(hook(f"decoder_{i}"))
                    for i, layer in enumerate(model.model.decoder.layers)
                ]
                lagged = model.model.get_lagged_subsequences(
                    history, subsequences_length=step, shift=1
                )
                inputs = torch.cat([lagged.reshape(1, step, -1), features[:, :step]], -1)
                output = model.model.decoder(
                    inputs_embeds=inputs, encoder_hidden_states=memory, use_cache=False
                )
                hidden = output.last_hidden_state[:, -1:]
                params = model.parameter_projection(hidden)
                mean = model.output_distribution(params, loc=loc, scale=scale).mean
                expected.update(
                    normalized_mean=params[1].reshape(1, 1).cpu(),
                    forecast=mean.reshape(1, 1).cpu(),
                    df_logits=model.parameter_projection.proj[0](hidden).cpu(),
                    scale_logits=model.parameter_projection.proj[2](hidden).cpu(),
                )
                actual = run(
                    dec[step - 1],
                    dict(
                        history=history,
                        features=features[:, :step],
                        encoder_hidden=memory,
                        scale=scale,
                    ),
                )
                for name, value in expected.items():
                    torch.testing.assert_close(actual[name], value, atol=5e-5, rtol=5e-5)
                print(
                    "decoder",
                    missing,
                    step,
                    float((actual["forecast"] - expected["forecast"]).abs().max()),
                )
                history = torch.cat([history, (mean - loc) / scale], 1)
                for handle in handles:
                    handle.remove()
