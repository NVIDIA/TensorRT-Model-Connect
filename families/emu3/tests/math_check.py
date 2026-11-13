# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small VQ spatial/temporal stages, exact code indices and causal logits."""


def check_stages():
    import numpy as np
    import torch
    import tensorrt as trt
    from transformers import Emu3Config, Emu3ForConditionalGeneration
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.emu3.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(407)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = Emu3Config(
        text_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=97,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            max_position_embeddings=64,
        ),
        vq_config=dict(base_channels=32, hidden_size=128, codebook_size=17, num_res_blocks=2),
        vocabulary_map={
            "<image>": 3,
            "<|extra_200|>": 4,
            **{f"<|visual token {i:06d}|>": 5 + i for i in range(17)},
        },
    )
    model = Emu3ForConditionalGeneration(c).eval()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm3d):
            with torch.no_grad():
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
                module.weight.uniform_(0.8, 1.2)
                module.bias.uniform_(-0.1, 0.1)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode in ("vision", "text"):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, c.to_dict(), mode, size=32, capacity=24, debug=True)
        )
        assert engine is not None
        engines[mode] = engine, engine.create_execution_context()

    def run(mode, inputs):
        e, ctx = engines[mode]
        values = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {}
        for i in range(e.num_io_tensors):
            name = e.get_tensor_name(i)
            if e.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.from_numpy(
                    np.empty(
                        tuple(e.get_tensor_shape(name)), dtype=trt.nptype(e.get_tensor_dtype(name))
                    )
                ).cuda()
        for name, value in {**values, **outputs}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    expected, handles = {}, []

    def hook(name, first=False):
        def capture(module, args, output):
            expected[name] = output[:1].detach().cpu() if first else output.detach().cpu()

        return capture

    encoder = model.model.vqmodel.encoder
    for level, down in enumerate(encoder.down_block.down):
        for block in range(c.vq_config.num_res_blocks):
            target = down.attn[block] if len(down.attn) else down.block[block]
            if len(down.attn):
                # Attention returns before the spatial residual; record the
                # following block input, or downsample input, instead below.
                target = down.block[block]
            handles.append(target.register_forward_hook(hook(f"residual_{level}_{block}", True)))
        if level in c.vq_config.attn_resolutions:
            for block in range(c.vq_config.num_res_blocks):

                def capture_input(name):
                    def capture(module, args):
                        expected[name] = args[0][:1].detach().cpu()

                    return capture

                if block + 1 < c.vq_config.num_res_blocks:
                    next_module = down.block[block + 1]
                else:
                    next_module = encoder.middle_block
                handles.append(
                    next_module.register_forward_pre_hook(capture_input(f"spatial_{level}_{block}"))
                )
        else:
            for block in range(c.vq_config.num_res_blocks):
                handles.append(
                    down.block[block].register_forward_hook(hook(f"spatial_{level}_{block}", True))
                )
    for i, module in enumerate(encoder.time_conv):

        def temporal_hook(name):
            def capture(module, args, output):
                expected[name] = torch.nn.functional.silu(output).detach().cpu()

            return capture

        handles.append(module.register_forward_hook(temporal_hook(f"time_down_{i}")))
    for i, module in enumerate(encoder.time_res_stack):
        handles.append(module.register_forward_hook(hook(f"time_res_{i}")))
    handles.append(encoder.register_forward_hook(hook("encoded")))
    handles.append(model.model.vqmodel.quant_conv.register_forward_hook(hook("quantized_hidden")))
    model = model.cuda().eval()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for flip in (False, True):
            pixels = torch.randn(1, 3, 32, 32, device="cuda") * 0.4
            if flip:
                pixels = pixels.flip(-1)
            expected.clear()
            reference = model.model.vqmodel.encode(pixels, torch.tensor([[32, 32]], device="cuda"))
            actual = run("vision", {"pixel_values": pixels})
            for name, value in actual.items():
                if name == "image_codes":
                    torch.testing.assert_close(
                        value, reference.image_tokens[0].cpu().to(torch.int32), atol=0, rtol=0
                    )
                    continue
                ref = expected[name]
                if name == "encoded":
                    ref = ref.permute(0, 2, 1, 3, 4)
                torch.testing.assert_close(value, ref, atol=5e-5, rtol=5e-5)
                print("vq", flip, name, float((value - ref).abs().max()))
        for length in (7, 24):
            ids = torch.randint(0, 97, (1, 24), device="cuda")
            layers = []
            hooks = [
                module.register_forward_hook(lambda m, a, o: layers.append(o.detach().cpu()))
                for module in model.model.text_model.layers
            ]
            output = model(input_ids=ids, use_cache=False)
            actual = run(
                "text",
                {
                    "input_ids": ids.to(torch.int32),
                    "last_index": torch.tensor([length - 1], device="cuda", dtype=torch.int32),
                },
            )
            for i, value in enumerate(layers):
                torch.testing.assert_close(actual[f"text_layer_{i}"], value, atol=5e-5, rtol=5e-5)
            torch.testing.assert_close(
                actual["logits"], output.logits[:, length - 1 : length].cpu(), atol=5e-5, rtol=5e-5
            )
            print(
                "text",
                length,
                float((actual["logits"] - output.logits[:, length - 1 : length].cpu()).abs().max()),
            )
            for handle in hooks:
                handle.remove()
    for handle in handles:
        handle.remove()
