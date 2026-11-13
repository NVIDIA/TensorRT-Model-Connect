# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every Swin stage and decoder output, including irregular pooling bins."""


def check_graph():
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import SwinConfig, UperNetConfig, UperNetForSemanticSegmentation
    from families.upernet.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2051)
    backbone = SwinConfig(image_size=96, embed_dim=12, depths=[2, 2, 2, 2],
        num_heads=[3, 3, 6, 6], window_size=3, out_features=["stage1", "stage2", "stage3", "stage4"],
        hidden_act="gelu", attn_implementation="eager")
    config = UperNetConfig(backbone_config=backbone, hidden_size=24, num_labels=5,
                           pool_scales=[1, 2, 3, 6], use_auxiliary_head=False)
    model = UperNetForSemanticSegmentation(config).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.3, 0.3)
                module.running_var.uniform_(0.4, 1.4)
                module.weight.uniform_(0.6, 1.2)
                module.bias.uniform_(-0.2, 0.2)
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 96, 80, debug=True))
    assert engine is not None
    context = engine.create_execution_context()
    model.cuda()
    for seed in (19, 47, 19):
        pixels = torch.from_numpy(np.random.default_rng(seed).normal(0, 0.5, (1, 3, 96, 80)).astype(np.float32)).cuda()
        tensors = {"pixel_values": pixels}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                tensors[name] = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            features = model.backbone(pixels).feature_maps
            raw = model.decode_head(features)
            logits = model(pixels).logits
        for index, expected in enumerate(features):
            torch.testing.assert_close(tensors[f"stage{index + 1}"], expected, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(tensors["decoder_logits"], raw, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(tensors["logits"], logits, atol=5e-5, rtol=5e-5)
