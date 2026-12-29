# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise all encoder hidden values, position IDs, and padding with upstream."""


# Bounds against the float32 Transformers model for the tiny random encoder.
TOLERANCE = {"fp32": 5e-5, "fp16": 5e-3}


def check_encoder(precision="fp32"):
    import tensorrt as trt
    import torch
    from transformers import XmodConfig, XmodModel
    from families.xmod.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2028)
    config = XmodConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=2,
        intermediate_size=64, vocab_size=64, max_position_embeddings=16, attn_implementation="eager", languages=["de_DE", "en_XX"],
        pre_norm=False, adapter_layer_norm=False, adapter_reuse_layer_norm=True, ln_before_adapter=True)
    model = XmodModel(config, add_pooling_layer=False).eval()
    model.set_default_language("en_XX")
    weights = {"roberta." + name: tensor.numpy() for name, tensor in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 8, precision=precision)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    for sequence in ([0, 5, 7, 2], [0, 9, 1, 17, 23, 2], [0, 2], [0, 5, 7, 2]):
        length = len(sequence)
        ids = torch.tensor(sequence + [1] * (8 - length), device="cuda", dtype=torch.int32)
        positions = (ids != 1).int().cumsum(0).int() * (ids != 1).int() + 1
        mask = torch.tensor([1] * length + [0] * (8 - length), device="cuda", dtype=torch.float32)
        actual = torch.empty(8, 32, device="cuda")
        for name, tensor in {"input_ids": ids, "position_ids": positions, "attention_mask": mask,
                             "hidden_states": actual}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = model(input_ids=ids.long()[None], attention_mask=mask[None]).last_hidden_state[0]
        torch.testing.assert_close(actual, expected, atol=TOLERANCE[precision], rtol=TOLERANCE[precision])
