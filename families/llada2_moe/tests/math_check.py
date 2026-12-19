# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw dense attention, grouped routing, experts and logits at varying prefix lengths."""


def check_math(root=None):
    import torch
    import tensorrt as trt
    from families.llada2_moe.tests.reference import upstream
    from families.llada2_moe.model import compile_engine, compile_full_decoder

    torch.set_num_threads(8)
    torch.manual_seed(387)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = upstream(root)
    c = source.LLaDA2MoeConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=2,
        topk_group=1,
        moe_intermediate_size=24,
        first_k_dense_replace=1,
        pad_token_id=0,
        use_bias=False,
        use_cache=False,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        output_dropout=0.0,
    )
    c._attn_implementation = "eager"
    model = source.LLaDA2MoeModelLM(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode, layer in (("embedding", 0), ("decoder", 0), ("decoder", 1), ("head", 0)):
        e = runtime.deserialize_cuda_engine(
            compile_engine(weights, c.to_dict(), mode, layer, capacity=24, debug=True)
        )
        assert e is not None
        engines[mode, layer] = e, e.create_execution_context()
    combined = runtime.deserialize_cuda_engine(
        compile_full_decoder(
            c.to_dict(),
            lambda layer: {
                k: v for k, v in weights.items() if k.startswith(f"model.layers.{layer}.")
            },
            capacity=24,
        )
    )
    assert combined is not None
    engines["full", 0] = combined, combined.create_execution_context()
    model = model.cuda().eval()

    def run(mode, layer=0, **inputs):
        e, ctx = engines[mode, layer]
        inputs = {k: v.cuda().contiguous() for k, v in inputs.items()}
        for name, value in inputs.items():
            assert ctx.set_input_shape(name, tuple(value.shape))
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(ctx.get_tensor_shape(e.get_tensor_name(i))),
                device="cuda",
                dtype=torch.int32
                if e.get_tensor_dtype(e.get_tensor_name(i)) == trt.int32
                else torch.float32,
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**inputs, **outputs}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(name, a, b):
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)
        print(name, float((a - b.cpu()).abs().max()), flush=True)

    with torch.inference_mode():
        for length in (8, 24, 16, 8):
            ids = torch.randint(1, 97, (1, length), device="cuda")
            positions = torch.arange(length, device="cuda")[None]
            block = torch.arange(length, device="cuda") // 8
            mask = (block[:, None] >= block[None, :]).float()[None, None]
            observed = {}
            handles = []

            def layer_hook(i):
                def capture(m, a, o):
                    observed[f"layer_{i}"] = o[0].detach().cpu()

                return capture

            for i, layer in enumerate(model.model.layers):
                handles.append(layer.register_forward_hook(layer_hook(i)))

            def route_hook(m, a, o):
                observed["expert_ids"], observed["expert_weights"], observed["router_logits"] = [
                    v.detach().cpu() for v in o
                ]

            handles.append(model.model.layers[1].mlp.gate.register_forward_hook(route_hook))
            expected = model(
                ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
                output_attentions=True,
            ).logits
            hidden = run("embedding", input_ids=ids.int())["hidden"]
            compare("embedding", hidden, model.model.word_embeddings(ids))
            combined = run("full", hidden=hidden, positions=positions.int(), attention_bias=mask)
            compare("combined decoder", combined["next_hidden"], observed["layer_1"])
            for i in range(2):
                actual = run(
                    "decoder", i, hidden=hidden, positions=positions.int(), attention_bias=mask
                )
                hidden = actual["next_hidden"]
                compare(f"layer_{i} length_{length}", hidden, observed[f"layer_{i}"])
                if i == 1:
                    for name in ("expert_ids", "expert_weights", "router_logits"):
                        if name == "expert_ids":
                            torch.testing.assert_close(
                                actual[name].long(), observed[name], atol=0, rtol=0
                            )
                        else:
                            compare(name, actual[name], observed[name])
            actual = run(
                "head",
                hidden=hidden,
                block_indices=torch.arange(length - 8, length, dtype=torch.int32),
            )
            compare("logits", actual["logits"], expected[:, -8:])
            torch.testing.assert_close(
                actual["tokens"].long(),
                expected[:, -8:].argmax(-1, keepdim=True).cpu(),
                atol=0,
                rtol=0,
            )
            compare(
                "confidence",
                actual["confidence"],
                expected[:, -8:].softmax(-1).max(-1, keepdim=True).values,
            )
            for h in handles:
                h.remove()
