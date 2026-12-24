# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny random ColQwen2 model and engine runner shared by the family GPU tests."""


def tiny_model(seed=11):
    import torch
    from transformers import ColQwen2Config, ColQwen2ForRetrieval

    torch.manual_seed(seed)
    c = ColQwen2Config(
        embedding_dim=16,
        vlm_config=dict(
            model_type="qwen2_vl",
            image_token_id=61,
            vision_start_token_id=60,
            vision_end_token_id=62,
            text_config=dict(
                model_type="qwen2_vl_text",
                hidden_size=64,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                vocab_size=64,
                max_position_embeddings=128,
                rope_parameters=dict(
                    rope_type="default", rope_theta=1000000.0, mrope_section=[2, 3, 3]
                ),
            ),
            vision_config=dict(
                model_type="qwen2_vl_vision",
                embed_dim=64,
                hidden_size=64,
                depth=2,
                num_heads=4,
                patch_size=4,
                spatial_merge_size=2,
                temporal_patch_size=2,
                hidden_act="quick_gelu",
            ),
        ),
    )
    model = ColQwen2ForRetrieval(c).eval()
    weights = {
        k.replace("vlm.model.", "vlm."): v.detach().float().numpy().copy()
        for k, v in model.state_dict().items()
    }
    return c.to_dict(), weights


def run_engine(plan, inputs):
    """Run a serialized plan once; ``inputs`` maps names to CPU torch tensors."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    values = {name: tensor.cuda().contiguous() for name, tensor in inputs.items()}
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
    for name, tensor in {**values, **outputs}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: tensor.cpu() for name, tensor in outputs.items()}


def text_inputs(count, capacity=48, image=True):
    import torch

    ids = torch.zeros(1, capacity, dtype=torch.int32)
    ids[0, :count] = (torch.arange(count) % 50) + 3
    indices = torch.zeros(1, capacity, dtype=torch.int32)
    if image:
        ids[0, 3:19] = 61
        indices[0, 3:19] = torch.arange(16, dtype=torch.int32)
    mask = torch.zeros(1, capacity)
    mask[0, :count] = 1
    return dict(input_ids=ids, attention_mask=mask, image_indices=indices)
