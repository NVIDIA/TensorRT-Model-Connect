# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the complete small forecasting graph with the unmodified reference."""


def check_forecast_graph():
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import TimesFm2_5Config, TimesFm2_5ModelForPrediction
    from families.timesfm2_5.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2030)
    config = TimesFm2_5Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=8, patch_length=4,
        horizon_length=4, context_length=16, output_quantile_len=8,
        force_flip_invariance=True, infer_is_positive=True, decode_index=5,
        attn_implementation="eager")
    model = TimesFm2_5ModelForPrediction(config).eval()
    weights = {name: tensor.numpy() for name, tensor in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 16)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    series = [np.sin(np.arange(16, dtype=np.float32)), np.arange(7, dtype=np.float32) + 2,
              np.zeros(16, np.float32), np.full(16, 7, np.float32), np.array([-3], np.float32)]
    for values in series:
        padding = np.ones(16, np.float32)
        padding[-len(values):] = 0
        padded = np.zeros(16, np.float32)
        padded[-len(values):] = values
        inputs = {"past_values": torch.from_numpy(padded).cuda(), "padding": torch.from_numpy(padding).cuda(),
                  "is_positive": torch.tensor([float(np.min(values) >= 0)], device="cuda")}
        actual = torch.empty(4, device="cuda")
        for name, tensor in {**inputs, "forecast": actual}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = model(past_values=[torch.from_numpy(values).cuda()], forecast_context_len=16).mean_predictions[0]
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
