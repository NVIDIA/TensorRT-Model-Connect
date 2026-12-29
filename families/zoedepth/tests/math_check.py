# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare rectangular BEiT and both metric branches with upstream modules."""


# Bounds against the float32 Transformers model for the tiny random model.
TOLERANCE = {"fp32": 5e-5, "fp16": 2e-2}


def check_stages(tmp_path, precision="fp32"):
    import torch
    import tensorrt as trt
    from transformers import BeitConfig, ZoeDepthConfig, ZoeDepthForDepthEstimation
    from families.zoedepth.model import build_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(375)
    backbone = BeitConfig(
        image_size=64,
        patch_size=16,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=32,
        out_indices=[1, 2, 3, 4],
        reshape_hidden_states=False,
        use_relative_position_bias=True,
        drop_path_rate=0,
    )
    config = ZoeDepthConfig(
        backbone_config=backbone.to_dict(),
        backbone_hidden_size=16,
        neck_hidden_sizes=[8, 8, 8, 8],
        fusion_hidden_size=8,
        bottleneck_features=8,
        num_relative_features=4,
        bin_embedding_dim=8,
        num_attractors=[2, 2, 1, 1],
        patch_transformer_hidden_size=128,
        patch_transformer_intermediate_size=64,
        patch_transformer_num_attention_heads=4,
        num_patch_transformer_layers=4,
        bin_configurations=[
            dict(name="nyu", n_bins=4, min_depth=0.001, max_depth=10.0),
            dict(name="kitti", n_bins=4, min_depth=0.001, max_depth=80.0),
        ],
    )
    config.backbone_config._attn_implementation = "eager"
    model = ZoeDepthForDepthEstimation(config).eval()
    with torch.no_grad():
        for name, parameter in model.backbone.named_parameters():
            if name.endswith(".relative_position_bias_table"):
                bias = torch.linspace(-0.1, 0.1, parameter.numel())
                parameter.copy_(bias.reshape_as(parameter))
    image = torch.randn(1, 3, 64, 96)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    for bias, branch in (([2.0, -2.0], 0), ([-2.0, 2.0], 1), ([0.0, 2**-28], 0)):
        with torch.no_grad():
            classifier = model.metric_head.mlp_classifier.linear2
            if bias[0] == 0.0:
                classifier.weight.zero_()
            classifier.bias.copy_(torch.tensor(bias))
        weights = {
            name: value.detach().numpy().copy() for name, value in model.state_dict().items()
        }
        plan = build_engine(weights, config.to_dict(), 64, 96, debug=True, precision=precision)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        context = engine.create_execution_context()
        tensors = {"pixel_values": image.contiguous().cuda()}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                tensors[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        actual = {name: value.cpu() for name, value in tensors.items() if name != "pixel_values"}
        with torch.inference_mode():
            taps = model.backbone(image).feature_maps
            fused, bottleneck = model.neck(taps, 4, 6)
            expected = model(image)
            bottleneck = model.metric_head.conv2(bottleneck)
        votes = expected.domain_logits.softmax(dim=-1)
        assert votes.argmax(-1).item() == branch
        if bias[0] == 0.0:
            exact_logits = torch.tensor([bias])
            torch.testing.assert_close(expected.domain_logits, exact_logits, atol=0, rtol=0)
            torch.testing.assert_close(actual["domain_logits"], exact_logits, atol=0, rtol=0)
            torch.testing.assert_close(votes, torch.full_like(votes, 0.5), atol=0, rtol=0)
        selected = "metric_" + ("nyu" if branch == 0 else "kitti")
        torch.testing.assert_close(actual["predicted_depth"], actual[selected], atol=0, rtol=0)
        references = {
            "predicted_depth": expected.predicted_depth[:, None],
            "domain_logits": expected.domain_logits,
            "bottleneck": bottleneck,
        }
        references.update({f"backbone_{i}": value for i, value in enumerate(taps)})
        references.update({f"fusion_{i}": value for i, value in enumerate(fused)})
        references[selected] = expected.predicted_depth[:, None]
        for name, value in references.items():
            print(
                "zoedepth stage",
                branch,
                name,
                float((actual[name] - value).abs().max()),
                flush=True,
            )
            tolerance = TOLERANCE[precision]
            torch.testing.assert_close(actual[name], value, atol=tolerance, rtol=tolerance)
        del tensors, context, engine
