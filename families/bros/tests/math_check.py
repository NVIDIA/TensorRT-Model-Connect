# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct upstream intermediate checks for relative boxes, masks and encoders."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import BrosConfig, BrosModel
    from families.bros.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(371)
    c = BrosConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=96,
        num_hidden_layers=2,
        vocab_size=127,
        max_position_embeddings=128,
    )
    model = BrosModel(c).cuda().eval()
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    expected = {}

    def hook(name):
        def capture(_m, _a, value):
            expected[name] = value[0] if isinstance(value, tuple) else value

        return capture

    model.embeddings.register_forward_hook(hook("embeddings"))

    def geometry(_m, _a, value):
        expected["geometry"] = value.permute(2, 0, 1, 3)

    model.bbox_embeddings.register_forward_hook(geometry)
    for i, layer in enumerate(model.encoder.layer):
        layer.register_forward_hook(hook(f"layer_{i}"))
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(
        compile_engine(c.to_dict(), weights, cap=8, debug=True)
    )
    assert engine is not None
    context = engine.create_execution_context()
    for seed in (21, 23):
        torch.manual_seed(seed)
        ids = torch.randint(c.vocab_size, (1, 8), device="cuda")
        types = torch.randint(2, (1, 8), device="cuda")
        corners = torch.rand(1, 8, 4, device="cuda")
        lo = torch.minimum(corners[..., :2], corners[..., 2:])
        hi = torch.maximum(corners[..., :2], corners[..., 2:])
        bbox = torch.cat((lo, hi), -1)
        mask = torch.ones(1, 8, device="cuda", dtype=torch.int64)
        mask[:, 3] = 0
        with torch.inference_mode():
            result = model(input_ids=ids, token_type_ids=types, bbox=bbox, attention_mask=mask)
            expected["token_features"] = result.last_hidden_state
            expected["pooled_features"] = result.pooler_output
        tensors = dict(
            input_ids=ids.to(torch.int32),
            token_type_ids=types.to(torch.int32),
            bbox=bbox.contiguous(),
            attention_mask=((1 - mask.float()) * torch.finfo(torch.float32).min).reshape(
                1, 1, 1, 8
            ),
        )
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=torch.float32
                )
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert expected.keys() == outputs.keys()
        for name, value in outputs.items():
            print(name, seed, float((value - expected[name]).abs().max()), flush=True)
            torch.testing.assert_close(value, expected[name], atol=5e-5, rtol=5e-5)
