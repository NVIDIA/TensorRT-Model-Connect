# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw CLAP, T5, projection and GPT-2 conditioning comparisons."""


def check_text(precision="fp32"):
    """Compare tiny engines with upstream modules; 16-bit builds use a relative bound."""
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from transformers import (
        ClapTextConfig,
        ClapTextModelWithProjection,
        T5Config,
        T5EncoderModel,
        GPT2Config,
        GPT2Model,
    )
    from diffusers.models.condition_embedders.condition_embedder_audioldm2 import (
        AudioLDM2ProjectionModel,
    )
    from families.audioldm2.model import compile_engine, component_precision

    torch.set_num_threads(8)
    torch.manual_seed(437)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configs = {
        "clap": ClapTextConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=97,
            projection_dim=16,
            max_position_embeddings=66,
        ),
        "t5": T5Config(
            d_model=32,
            d_kv=8,
            d_ff=48,
            num_layers=2,
            num_heads=4,
            vocab_size=97,
            feed_forward_proj="gated-gelu",
            dropout_rate=0.0,
        ),
        "language": GPT2Config(
            n_embd=24, n_layer=2, n_head=4, n_positions=64, n_ctx=64, vocab_size=97
        ),
    }
    models = {
        "clap": ClapTextModelWithProjection(configs["clap"]).eval(),
        "t5": T5EncoderModel(configs["t5"]).eval(),
        "language": GPT2Model(configs["language"]).eval(),
        "projection": AudioLDM2ProjectionModel(
            text_encoder_dim=16, text_encoder_1_dim=32, langauge_model_dim=24
        ).eval(),
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode, model in models.items():
        config = dict(model.config) if mode == "projection" else configs[mode].to_dict()
        weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        engine = runtime.deserialize_cuda_engine(
            compile_engine(
                weights,
                config,
                mode,
                capacity=16,
                debug=True,
                precision=component_precision(mode, precision),
            )
        )
        assert engine is not None
        engines[mode] = engine, engine.create_execution_context()
        models[mode] = model.cuda().eval()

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

    def compare(name, actual, expected):
        if precision != "fp32":
            expected = expected.cpu()
            error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
            assert error <= 2e-2, (name, error)
            print(name, error, flush=True)
            return
        torch.testing.assert_close(actual, expected.cpu(), atol=5e-5, rtol=5e-5)
        print(name, float((actual - expected.cpu()).abs().max()))

    def hook(store, name):
        def capture(m, a, o):
            store[name] = (o[0] if isinstance(o, tuple) else o).detach().cpu()

        return capture

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for length in (7, 16):
            ids = torch.randint(4, 97, (2, 16), device="cuda")
            ids[:, length:] = 1
            mask = (ids != 1).to(torch.float32)
            pos = torch.cumsum(mask.to(torch.int32), 1) * mask.to(torch.int32) + 1
            expected = {}
            model = models["clap"]
            handles = [
                layer.register_forward_hook(hook(expected, f"clap_{i}"))
                for i, layer in enumerate(model.text_model.encoder.layer)
            ]
            handles.append(
                model.text_model.embeddings.register_forward_hook(hook(expected, "clap_embedding"))
            )
            result = model(input_ids=ids, attention_mask=mask)
            expected["clap_embedding_output"] = torch.nn.functional.normalize(
                result.text_embeds, dim=-1
            )[:, None].cpu()
            actual = run(
                "clap",
                dict(
                    input_ids=ids.to(torch.int32),
                    position_ids=pos.to(torch.int32),
                    attention_mask=(mask[:, None, None] - 1) * 1e30,
                ),
            )
            for name, value in expected.items():
                compare(name, actual[name], value)
            for handle in handles:
                handle.remove()
            ids = torch.randint(4, 97, (2, 16), device="cuda")
            ids[:, length:] = 0
            mask = (ids != 0).to(torch.float32)
            expected = {}
            model = models["t5"]
            handles = [
                layer.register_forward_hook(hook(expected, f"t5_{i}"))
                for i, layer in enumerate(model.encoder.block)
            ]
            result = model(input_ids=ids, attention_mask=mask)
            expected["t5_embedding_output"] = result.last_hidden_state.cpu()
            actual = run(
                "t5",
                dict(
                    input_ids=ids.to(torch.int32), attention_mask=(mask[:, None, None] - 1) * 1e30
                ),
            )
            for name, value in expected.items():
                compare(name, actual[name], value)
            for handle in handles:
                handle.remove()
        clap = torch.randn(2, 1, 16, device="cuda")
        t5 = torch.randn(2, 16, 32, device="cuda")
        expected = models["projection"](hidden_states=clap, hidden_states_1=t5).hidden_states
        actual = run("projection", dict(clap_embedding=clap, t5_embedding=t5))
        compare("projection", actual["projected_hidden"], expected)
        for length in (7, 16):
            embeddings = torch.randn(2, 16, 24, device="cuda")
            mask = torch.ones(2, 16, device="cuda")
            mask[0, 2] = 0
            expected = {}
            model = models["language"]
            handles = [
                layer.register_forward_hook(hook(expected, f"language_{i}"))
                for i, layer in enumerate(model.h)
            ]
            result = model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False)
            expected["next_hidden"] = result.last_hidden_state[:, length - 1 : length].cpu()
            actual = run(
                "language",
                dict(
                    inputs_embeds=embeddings,
                    attention_mask=(mask[:, None, None] - 1) * 1e30,
                    last_index=torch.tensor([length - 1], device="cuda", dtype=torch.int32),
                ),
            )
            for name, value in expected.items():
                compare(name, actual[name], value)
            for handle in handles:
                handle.remove()
