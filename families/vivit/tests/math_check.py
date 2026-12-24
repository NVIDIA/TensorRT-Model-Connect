# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nondegenerate upstream tubelet, encoder and class-head comparisons."""


def check_stages(precision="fp32"):
    import torch
    import tensorrt as trt
    from transformers import VivitConfig, VivitForVideoClassification
    from families.vivit.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(357)
    config = VivitConfig(
        image_size=16,
        num_frames=4,
        tubelet_size=[2, 4, 4],
        hidden_size=24,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=3,
        num_labels=7,
    )
    config._attn_implementation = "eager"
    model = VivitForVideoClassification(config).cuda().eval()
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    expected = {}

    def hook(name):
        def capture(_m, _a, value):
            expected[name] = value[0] if isinstance(value, tuple) else value

        return capture

    model.vivit.embeddings.patch_embeddings.register_forward_hook(hook("tubelets"))
    model.vivit.embeddings.register_forward_hook(hook("embeddings"))
    for i, layer in enumerate(model.vivit.encoder.layer):
        layer.register_forward_hook(hook(f"layer_{i}"))
    model.vivit.layernorm.register_forward_hook(hook("hidden"))
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    # fp16 engines are compared on their logits only; the stages stay an fp32 check.
    debug = precision == "fp32"
    tolerance = 5e-5 if debug else 1e-2
    engine = runtime.deserialize_cuda_engine(
        compile_engine(config.to_dict(), weights, debug=debug, precision=precision)
    )
    assert engine is not None
    context = engine.create_execution_context()
    for seed in (11, 13):
        torch.manual_seed(seed)
        pixels = torch.randn(1, 4, 3, 16, 16, device="cuda")
        with torch.inference_mode():
            expected["logits"] = model(pixels).logits
        source = pixels.permute(0, 2, 1, 3, 4).contiguous()
        context.set_tensor_address("pixel_values", source.data_ptr())
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=torch.float32
                )
                assert context.set_tensor_address(name, outputs[name].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert outputs.keys() == (expected.keys() if debug else {"logits"})
        for name, value in outputs.items():
            print(name, seed, float((value - expected[name]).abs().max()), flush=True)
            torch.testing.assert_close(value, expected[name], atol=tolerance, rtol=tolerance)
