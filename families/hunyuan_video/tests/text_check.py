# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw Llama hidden-state selection and CLIP conditioning comparisons."""


def check_text():
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from transformers import LlamaConfig, LlamaModel, CLIPTextConfig, CLIPTextModel
    from families.hunyuan_video.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(337)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configs = {
        "llama": LlamaConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            rope_theta=500000.0,
            rms_norm_eps=1e-5,
            pad_token_id=0,
        ),
        "clip": CLIPTextConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=16,
            eos_token_id=2,
            bos_token_id=1,
            pad_token_id=0,
        ),
    }
    models = {
        "llama": LlamaModel(configs["llama"]).eval(),
        "clip": CLIPTextModel(configs["clip"]).eval(),
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for name, model in models.items():
        weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        e = runtime.deserialize_cuda_engine(
            compile_engine(weights, configs[name].to_dict(), name, capacity=16, crop=3, debug=True)
        )
        assert e is not None
        engines[name] = (e, e.create_execution_context())
        models[name] = model.cuda()

    def call(mode, **inputs):
        e, ctx = engines[mode]
        inputs = {k: v.cuda().contiguous() for k, v in inputs.items()}
        out = {
            e.get_tensor_name(i): torch.empty(
                tuple(e.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**inputs, **out}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in out.items()}

    def hook(store, name):
        def capture(m, a, o):
            store[name] = (o[0] if isinstance(o, tuple) else o).detach().cpu()

        return capture

    def compare(name, a, b):
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)
        print(name, float((a - b.cpu()).abs().max()), flush=True)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for length in (7, 16):
            ids = torch.randint(3, 96, (1, 16), device="cuda")
            ids[:, length:] = 0
            mask = (ids != 0).float()
            position = torch.arange(16, device="cuda")[None]
            causal = position[:, None, :, None] < position[:, None, None, :]
            bias = (1 - mask[:, None, None]) * -1e30
            bias = bias + causal.float() * -1e30
            model = models["llama"]
            expected = {}
            handles = [
                b.register_forward_hook(hook(expected, f"llama_{i}"))
                for i, b in enumerate(model.layers[:2])
            ]
            handles.append(
                model.embed_tokens.register_forward_hook(hook(expected, "llama_embedding"))
            )
            result = model(
                ids,
                attention_mask=mask,
                position_ids=position,
                use_cache=False,
                output_hidden_states=True,
            )
            expected["text_hidden"] = result.hidden_states[-3][:, 3:].cpu()
            actual = call(
                "llama", input_ids=ids.int(), position_ids=position.int(), attention_bias=bias
            )
            for name, value in expected.items():
                compare(name, actual[name], value)
            for h in handles:
                h.remove()
            ids[:, length - 1 :] = 96
            model = models["clip"]
            expected = {}
            handles = [
                b.register_forward_hook(hook(expected, f"clip_{i}"))
                for i, b in enumerate(model.text_model.encoder.layers)
            ]
            handles.append(
                model.text_model.embeddings.register_forward_hook(hook(expected, "clip_embedding"))
            )
            result = model(ids)
            expected["pooled_projection"] = result.pooler_output.cpu()
            actual = call("clip", input_ids=ids.int(), pool_index=ids.argmax(-1).int())
            for name, value in expected.items():
                compare(name, actual[name], value)
            for h in handles:
                h.remove()
