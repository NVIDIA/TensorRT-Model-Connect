# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Upstream register tokens, 2D rotary GQA and pose-head stage comparisons."""


def tiny_config():
    """A 4-layer Sapiens2 pose config with GQA, register tokens and the instance-norm head."""
    from transformers import Sapiens2Config

    config = Sapiens2Config(
        image_size=[32, 24],
        patch_size=8,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_attention_heads=2,
        num_first_full_attention_layers=1,
        num_last_full_attention_layers=1,
        num_register_tokens=2,
        use_qk_norm=True,
        use_gated_mlp=True,
        key_bias=True,
        num_labels=5,
        head_config=dict(
            upsample_out_channels=[24, 16],
            upsample_kernel_sizes=[4, 4],
            conv_out_channels=[12, 8],
            conv_kernel_sizes=[1, 1],
            use_pixel_shuffle=False,
        ),
    )
    config._attn_implementation = "eager"
    return config


def check_stages(precision="fp32", residual_offset=0.0):
    """Compare every stage of a tiny engine with Transformers FP32.

    FP32 engines must match each stage to 5e-5. Other precisions return the largest relative
    L2 error of each stage over the inputs, for the caller to bound. ``residual_offset`` is
    added to one channel of the class token, so the residual stream holds that value.
    """
    import torch
    import tensorrt as trt
    from transformers import Sapiens2ForPoseEstimation
    from families.sapiens2.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(381)
    config = tiny_config()
    model = Sapiens2ForPoseEstimation(config).cuda().eval()
    with torch.no_grad():
        model.model.embeddings.cls_token[..., 0] += residual_offset
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    expected = {}

    def hook(name):
        def capture(_m, _a, value):
            expected[name] = value[0] if isinstance(value, tuple) else value

        return capture

    model.model.embeddings.register_forward_hook(hook("embeddings"))
    for i, layer in enumerate(model.model.model.layer):
        layer.register_forward_hook(hook(f"layer_{i}"))
    model.model.norm.register_forward_hook(hook("hidden"))
    for i, layer in enumerate(model.decode_head.upsample_layers):
        layer.register_forward_hook(hook(f"upsample_{i}"))
    for i, layer in enumerate(model.decode_head.conv_layers):
        layer.register_forward_hook(hook(f"head_{i}"))
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(
        compile_engine(config.to_dict(), weights, debug=True, precision=precision)
    )
    assert engine is not None
    context = engine.create_execution_context()
    errors = {}
    for seed in (41, 43):
        torch.manual_seed(seed)
        pixels = torch.randn(1, 3, 32, 24, device="cuda")
        with torch.inference_mode():
            expected["heatmaps"] = model(pixels).heatmaps
        assert context.set_tensor_address("pixel_values", pixels.data_ptr())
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
        assert outputs.keys() == expected.keys()
        for name, value in outputs.items():
            wanted = expected[name].reshape(value.shape)
            print(name, seed, float((value - wanted).abs().max()), flush=True)
            if precision == "fp32":
                torch.testing.assert_close(value, wanted, atol=5e-5, rtol=5e-5)
                continue
            assert torch.isfinite(value).all(), f"{precision} {name} is not finite"
            relative = float((value - wanted).norm() / wanted.norm())
            errors[name] = max(errors.get(name, 0.0), relative)
    return errors


def check_postprocess():
    import torch
    import tensorrt as trt
    from transformers.models.sapiens2.image_processing_sapiens2 import (
        get_keypoint_predictions,
        post_dark_unbiased_data_processing,
    )
    from families.sapiens2.model import compile_postprocess

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(compile_postprocess(keypoints=5, shape=(24, 20)))
    assert engine is not None
    context = engine.create_execution_context()
    y, x = torch.meshgrid(torch.arange(24), torch.arange(20), indexing="ij")
    for seed in (71, 73):
        torch.manual_seed(seed)
        centers = torch.rand(5, 2) * torch.tensor([12, 16]) + 4
        heatmaps = torch.stack(
            [
                torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 7) + torch.rand(24, 20) * 0.01
                for cx, cy in centers
            ]
        )[None].cuda()
        points, scores = get_keypoint_predictions(heatmaps)
        wanted = post_dark_unbiased_data_processing(points, heatmaps)
        tensors = {
            "heatmaps": heatmaps,
            "keypoints": torch.empty((1, 5, 2), device="cuda"),
            "scores": torch.empty((1, 5), device="cuda"),
        }
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        print(
            seed,
            "point error",
            float((tensors["keypoints"] - wanted).abs().max()),
            "score error",
            float((tensors["scores"] - scores).abs().max()),
            flush=True,
        )
        torch.testing.assert_close(tensors["keypoints"], wanted, atol=5e-4, rtol=5e-5)
        torch.testing.assert_close(tensors["scores"], scores, atol=0, rtol=0)
