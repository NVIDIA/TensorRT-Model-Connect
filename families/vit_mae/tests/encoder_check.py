# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check all masked encoder values and visible-patch ordering against upstream."""


# Transformers exposes the same encoder weights under newer in-memory names.
_LAYER_MODULES = {
    "attention.q_proj": "attention.attention.query",
    "attention.k_proj": "attention.attention.key",
    "attention.v_proj": "attention.attention.value",
    "attention.o_proj": "attention.output.dense",
    "mlp.fc1": "intermediate.dense",
    "mlp.fc2": "output.dense",
}


def _checkpoint_key(name):
    if name.startswith("layers."):
        _, layer, tail = name.split(".", 2)
        module, parameter = tail.rsplit(".", 1)
        name = f"encoder.layer.{layer}.{_LAYER_MODULES.get(module, module)}.{parameter}"
    return f"vit.{name}"


def check_encoder(precision="fp32"):
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import ViTMAEConfig, ViTMAEModel
    from families.vit_mae.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2040)
    config = ViTMAEConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=2, intermediate_size=48,
        image_size=16, patch_size=4, mask_ratio=0.75, attn_implementation="eager")
    model = ViTMAEModel(config).eval()
    weights = {_checkpoint_key(name): value.numpy() for name, value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, precision=precision))
    assert engine is not None
    context = engine.create_execution_context()
    model.cuda()
    for seed in (0, 19, 4294967295, 0):
        scores = np.random.RandomState(seed).randint(0, 2**32, size=16, dtype=np.uint32)
        order = np.argsort(scores, kind="stable")
        ranks = np.argsort(order).astype(np.float32)
        pixels = torch.from_numpy(np.random.default_rng(seed).normal(0, 0.5, (1, 3, 16, 16)).astype(np.float32)).cuda()
        visible = torch.tensor(order[:4].copy(), dtype=torch.int32, device="cuda")
        actual = torch.empty(5, 32, device="cuda")
        for name, tensor in {"pixel_values": pixels, "visible_indices": visible, "last_hidden_state": actual}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            output = model(pixels, noise=torch.from_numpy(ranks[None]).cuda())
        assert output.ids_restore[0].argsort()[:4].tolist() == order[:4].tolist()
        tolerance = 5e-5 if precision == "fp32" else 2e-2
        torch.testing.assert_close(actual, output.last_hidden_state[0], atol=tolerance, rtol=tolerance)
