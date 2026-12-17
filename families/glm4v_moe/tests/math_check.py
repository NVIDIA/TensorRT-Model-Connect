# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original BF16 image stages, dense/MoE layers and complete miniature image path."""

import gc
import copy
import ml_dtypes
import tensorrt as trt
import torch
from families.glm4v_moe.model import compile_engine


def numpy(value):
    value = value.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        return value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return value.numpy()


def execute(engine, context, inputs):
    buffers = {}
    for name, value in inputs.items():
        value = value.contiguous().cuda()
        buffers[name] = value
        assert context.set_input_shape(name, tuple(value.shape))
        assert context.set_tensor_address(name, value.data_ptr())
    assert not context.infer_shapes()
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        value = torch.empty(
            tuple(context.get_tensor_shape(name)),
            device="cuda",
            dtype=dtypes[engine.get_tensor_dtype(name)],
        )
        buffers[name] = value
        outputs[name] = value
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu().clone() for name, value in outputs.items()}


def check_math():
    from transformers import Glm4vMoeConfig, Glm4vMoeForConditionalGeneration

    torch.set_num_threads(8)
    torch.manual_seed(405)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    text = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        intermediate_size=80,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        vocab_size=256,
        pad_token_id=0,
        first_k_dense_replace=1,
        attention_bias=True,
        partial_rotary_factor=0.5,
        max_position_embeddings=128,
        rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
    )
    visual = dict(
        hidden_size=32,
        num_heads=4,
        depth=2,
        intermediate_size=80,
        out_hidden_size=64,
        image_size=28,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        rms_norm_eps=1e-5,
        attention_bias=False,
        hidden_act="silu",
    )
    c = dict(
        text_config=text,
        vision_config=visual,
        image_token_id=250,
        image_start_token_id=251,
        image_end_token_id=252,
        video_start_token_id=253,
        video_end_token_id=254,
    )
    config = Glm4vMoeConfig(**copy.deepcopy(c))
    config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Glm4vMoeForConditionalGeneration(config).eval()
    finally:
        torch.set_default_dtype(previous)
    model = model.cuda()
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            for name in ("q_proj", "k_proj", "v_proj"):
                bias = getattr(layer.self_attn, name).bias
                bias.copy_(torch.linspace(-0.08, 0.09, bias.numel(), device="cuda"))
        model.model.language_model.layers[1].mlp.gate.e_score_correction_bias = torch.linspace(
            -0.02, 0.03, 8, device="cuda", dtype=torch.float32
        )
    weights = {
        name: numpy(value) for name, value in model.state_dict().items() if ".experts." not in name
    }
    experts = model.model.language_model.layers[1].mlp.experts
    for i in range(8):
        gate, up = experts.gate_up_proj[i].chunk(2, dim=0)
        for name, value in (
            ("gate_proj", gate),
            ("up_proj", up),
            ("down_proj", experts.down_proj[i]),
        ):
            weights[f"model.language_model.layers.1.mlp.experts.{i}.{name}.weight"] = numpy(value)
    captured = {}
    hooks = [
        model.model.visual.embeddings.register_forward_hook(
            lambda m, args, value: captured.update(
                vision_embedding=value.detach().cpu()[None].clone()
            )
        ),
        model.model.visual.downsample.register_forward_hook(
            lambda m, args, value: captured.update(
                downsampled=value.detach().cpu().reshape(1, 4, 64).clone()
            )
        ),
    ]
    for i, layer in enumerate(model.model.visual.blocks):
        hooks.append(
            layer.register_forward_hook(
                lambda m, args, value, index=i: captured.update(
                    {f"vision_layer_{index}": value.detach().cpu()[None].clone()}
                )
            )
        )
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engines = {}
    for mode, layer in (
        ("vision", 0),
        ("embedding", 0),
        ("decoder", 0),
        ("decoder", 1),
        ("head", 0),
        ("moe", 1),
    ):
        plan = compile_engine(weights, c, mode, layer, capacity=32, size=56, debug=True)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine
        engines[mode + str(layer)] = (engine, engine.create_execution_context())
        del plan
    routed = {}
    router_hook = model.model.language_model.layers[1].mlp.gate.register_forward_hook(
        lambda m, args, value: routed.update(value=tuple(x.detach().cpu().clone() for x in value))
    )
    for length in (1, 11, 7, 1):
        normal = torch.randn(1, length, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            wanted = model.model.language_model.layers[1].mlp(normal.cuda()).cpu()
        output = execute(*engines["moe1"], dict(hidden=normal))
        logits, probabilities, ids = routed["value"]
        order = ids.argsort(-1)
        torch.testing.assert_close(output["expert_ids"], ids.gather(1, order).int(), atol=0, rtol=0)
        torch.testing.assert_close(output["router_logits"], logits, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(
            output["expert_weights"], probabilities.gather(1, order), atol=5e-5, rtol=5e-5
        )
        torch.testing.assert_close(
            output["next_hidden"].float(), wanted.float(), atol=1e-4, rtol=0.02
        )
        assert (
            output["next_hidden"].float() - wanted.float()
        ).norm() / wanted.float().norm().clamp_min(1e-12) < 0.03
    router_hook.remove()
    pixels = torch.randn(16, 1176)
    grid = torch.tensor([[1, 4, 4]], device="cuda")
    with torch.inference_mode():
        expected_visual = model.model.visual(pixels.cuda(), grid).pooler_output.cpu()[None]
    actual_visual = execute(*engines["vision0"], dict(pixel_values=pixels))
    captured["image_features"] = expected_visual
    for name, wanted in captured.items():
        value = actual_visual[name].float()
        wanted = wanted.float()
        relative = (value - wanted).norm() / wanted.norm().clamp_min(1e-12)
        print(
            name,
            "max",
            (value - wanted).abs().max().item(),
            "relative RMS",
            relative.item(),
            flush=True,
        )
        torch.testing.assert_close(
            value, wanted, atol=1e-4 if name == "image_features" else 0.015625, rtol=0.02
        )
        assert relative < 0.03
    captured.clear()
    hooks.append(
        model.model.language_model.layers[0].register_forward_pre_hook(
            lambda m, args: captured.update(embedding=args[0].detach().cpu().clone())
        )
    )
    ids = torch.tensor([[3, 251, 250, 250, 250, 250, 252, 4]], dtype=torch.int32)
    indices = torch.tensor([[0, 0, 0, 1, 2, 3, 0, 0]], dtype=torch.int32)
    positions = torch.tensor(
        [[0, 1, 2, 2, 2, 2, 4, 5], [0, 1, 2, 2, 3, 3, 4, 5], [0, 1, 2, 3, 2, 3, 4, 5]],
        dtype=torch.int32,
    )
    with torch.inference_mode():
        reference = (
            model(
                input_ids=ids.long().cuda(),
                pixel_values=pixels.cuda(),
                image_grid_thw=grid,
                position_ids=positions[:, None].long().cuda(),
                use_cache=False,
            )
            .logits[:, -1:]
            .float()
            .cpu()
        )
    embedded = execute(
        *engines["embedding0"],
        dict(input_ids=ids, image_indices=indices, image_features=expected_visual),
    )["hidden"]
    torch.testing.assert_close(embedded, captured["embedding"], atol=0, rtol=0)
    hidden = embedded
    mask = torch.full((1, 1, 8, 8), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)
    for i, layer in enumerate(model.model.language_model.layers):
        with torch.inference_mode():
            pos = model.model.language_model.rotary_emb(
                hidden.cuda(), positions[:, None].long().cuda()
            )
            wanted = layer(hidden.cuda(), position_embeddings=pos, attention_mask=mask.cuda()).cpu()
        output = execute(
            *engines[f"decoder{i}"], dict(hidden=hidden, positions=positions, attention_bias=mask)
        )
        torch.testing.assert_close(
            output["next_hidden"].float(), wanted.float(), atol=0.015625, rtol=0.015625
        )
        hidden = output["next_hidden"]
    predicted = execute(*engines["head0"], dict(hidden=hidden[:, -1:]))
    torch.testing.assert_close(predicted["logits"], reference, atol=0.015625, rtol=0.015625)
    torch.testing.assert_close(
        predicted["token"].long(), reference.argmax(-1, keepdim=True), atol=0, rtol=0
    )
    for hook in hooks:
        hook.remove()
    del engines, model, layer, experts
    gc.collect()
    torch.cuda.empty_cache()
