# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original FP8 checkpoint loader against the production hybrid decoder graphs."""

import gc
import tempfile
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt
import torch

from families.mimo_v2_flash.decoder import frequencies
from families.mimo_v2_flash.model import compile_engine


def numpy(value):
    value = value.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        return value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    if value.dtype == torch.float8_e4m3fn:
        return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    return value.numpy()


def execute(engine, context, inputs):
    buffers, outputs = {}, {}
    for name, value in inputs.items():
        value = value.contiguous().cuda()
        buffers[name] = value
        assert context.set_input_shape(name, tuple(value.shape))
        assert context.set_tensor_address(name, value.data_ptr())
    assert not context.infer_shapes()
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        value = torch.empty(
            tuple(context.get_tensor_shape(name)),
            device="cuda",
            dtype=dtypes[engine.get_tensor_dtype(name)],
        )
        buffers[name] = outputs[name] = value
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu().clone() for name, value in outputs.items()}


def miniature_checkpoint(root):
    from safetensors.torch import save_file
    from transformers import MiMoV2FlashConfig, MiMoV2FlashForCausalLM

    c = dict(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=192,
        v_head_dim=128,
        num_hidden_layers=2,
        intermediate_size=256,
        moe_intermediate_size=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-5,
        rope_theta=5000000.0,
        swa_rope_theta=10000.0,
        partial_rotary_factor=0.334,
        attention_value_scale=0.707,
        vocab_size=256,
        max_position_embeddings=256,
        sliding_window=128,
        layer_types=["full_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse"],
        rope_parameters={
            "full_attention": dict(
                rope_type="default", rope_theta=5000000.0, partial_rotary_factor=0.334
            ),
            "sliding_attention": dict(
                rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.334
            ),
        },
    )
    config = MiMoV2FlashConfig(**c)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = MiMoV2FlashForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(previous)
    model.model.layers[1].mlp.gate.e_score_correction_bias = torch.linspace(
        -0.02, 0.03, 4, dtype=torch.float32
    )
    raw = {}
    for key, value in model.state_dict().items():
        if ".experts." in key:
            continue
        raw[key.replace(".self_attn.sinks", ".self_attn.attention_sink_bias")] = value
    experts = model.model.layers[1].mlp.experts
    for i in range(4):
        gate, up = experts.gate_up_proj[i].chunk(2, dim=0)
        for name, value in (
            ("gate_proj", gate),
            ("up_proj", up),
            ("down_proj", experts.down_proj[i]),
        ):
            raw[f"model.layers.1.mlp.experts.{i}.{name}.weight"] = value
    weights = {}
    for key, value in raw.items():
        quantized = key.endswith(".weight") and any(
            name in key
            for name in (
                ".q_proj.",
                ".k_proj.",
                ".v_proj.",
                ".gate_proj.",
                ".up_proj.",
                ".down_proj.",
            )
        )
        if quantized:
            rows, cols = value.shape
            blocks = value.float().reshape(rows // 128, 128, cols // 128, 128)
            scales = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12) / 448
            q = (blocks / scales[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            weights[key] = q.reshape(rows, cols).contiguous()
            weights[key.removesuffix("weight") + "weight_scale_inv"] = scales.contiguous()
        else:
            weights[key] = value.contiguous()
    config.quantization_config = dict(
        quant_method="fp8",
        fmt="e4m3",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        ignored_layers=[f"model.layers.{i}.self_attn.o_proj" for i in range(2)],
    )
    config.save_pretrained(root)
    save_file(weights, str(root / "model.safetensors"))
    c.update(hybrid_layer_pattern=[0, 1], moe_layer_freq=[0, 1])
    del model
    return c, {key: numpy(value) for key, value in weights.items()}


def check_math():
    from transformers import AutoConfig, FineGrainedFP8Config, MiMoV2FlashForCausalLM
    from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

    torch.manual_seed(391)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    with tempfile.TemporaryDirectory(prefix="mimo-fp8-math-") as folder:
        root = Path(folder)
        c, weights = miniature_checkpoint(root)
        config = AutoConfig.from_pretrained(root, local_files_only=True)
        quantization = FineGrainedFP8Config.from_dict(config.quantization_config)
        quantization.modules_to_not_convert = list(quantization.modules_to_not_convert) + [
            "lm_head"
        ]
        model, info = MiMoV2FlashForCausalLM.from_pretrained(
            root,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
            attn_implementation="eager",
            output_loading_info=True,
            quantization_config=quantization,
        )
    assert all(
        not info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ), info
    assert isinstance(model.model.layers[0].self_attn.q_proj, FP8Linear)
    assert isinstance(model.model.layers[1].mlp.experts, FP8Experts)
    assert model.model.layers[1].mlp.gate.e_score_correction_bias.dtype == torch.float32
    for sliding, kind in ((False, "full_attention"), (True, "sliding_attention")):
        np.testing.assert_array_equal(
            frequencies(c, sliding), numpy(getattr(model.model.rotary_emb, kind + "_inv_freq"))
        )
    model.eval()
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engines = {}
    for mode, layer, debug in (
        ("embedding", 0, False),
        ("decoder", 0, True),
        ("decoder", 1, True),
        ("head", 0, False),
        ("decoder", 1, False),
    ):
        plan, parameters = compile_engine(dict(weights), c, mode, layer, capacity=72, debug=debug)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine
        engines[(mode, layer, debug)] = engine, engine.create_execution_context(), parameters

    def run(key, inputs):
        engine, context, parameters = engines[key]
        return execute(
            engine,
            context,
            inputs | {name: torch.from_numpy(value.copy()) for name, value in parameters.items()},
        )

    captured = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                lambda module, args, i=i: captured.update({i: args[0].detach().cpu().clone()})
            )
        )
    hooks.append(
        model.model.layers[1].mlp.gate.register_forward_hook(
            lambda module, args, output: captured.update(
                router=tuple(v.detach().cpu().clone() for v in output)
            )
        )
    )
    for length in (1, 17, 8, 72, 1):
        ids = (torch.arange(length).reshape(1, -1) + 3).int()
        positions = torch.arange(length).reshape(1, -1).int()
        mask = torch.full(
            (1, 1, length, length), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16
        ).triu(1)
        with torch.inference_mode():
            embedding = model.model.embed_tokens(ids.long().cuda())
            pos = {
                kind: model.model.rotary_emb(embedding, positions.long().cuda(), layer_type=kind)
                for kind in c["layer_types"]
            }
            expected = embedding
            layer_outputs = []
            for i, layer in enumerate(model.model.layers):
                expected = layer(
                    expected,
                    attention_mask=mask.cuda(),
                    position_embeddings=pos[c["layer_types"][i]],
                )
                layer_outputs.append(expected.cpu())
            logits = model.lm_head(model.model.norm(expected[:, -1:])).float().cpu()
        actual = run(("embedding", 0, False), dict(input_ids=ids))["hidden"]
        torch.testing.assert_close(actual, embedding.cpu(), atol=0, rtol=0)
        for i in range(2):
            layer_input = embedding if i == 0 else layer_outputs[i - 1]
            inputs = dict(hidden=layer_input, positions=positions, attention_bias=mask)
            output = run(("decoder", i, True), inputs)
            torch.testing.assert_close(
                output["after_attention"].float(), captured[i].float(), atol=0.015625, rtol=0.015625
            )
            torch.testing.assert_close(
                output["next_hidden"].float(),
                layer_outputs[i].float(),
                atol=0.015625,
                rtol=0.015625,
            )
            if i == 1:
                expected_logits, expected_weights, expected_ids = captured["router"]
                order = expected_ids.argsort(-1)
                torch.testing.assert_close(
                    output["expert_ids"], expected_ids.gather(1, order).int(), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    output["router_logits"], expected_logits, atol=5e-5, rtol=5e-5
                )
                torch.testing.assert_close(
                    output["expert_weights"],
                    expected_weights.gather(1, order),
                    atol=5e-5,
                    rtol=5e-5,
                )
                production = run(("decoder", 1, False), inputs)["next_hidden"]
                torch.testing.assert_close(
                    production.float(), layer_outputs[i].float(), atol=0.015625, rtol=0.015625
                )
        head = run(("head", 0, False), dict(hidden=layer_outputs[-1][:, -1:]))
        torch.testing.assert_close(head["logits"], logits, atol=0.015625, rtol=0.015625)
        assert head["token"].item() == logits.argmax(-1).item()
        print(
            "Original block FP8 dense, hybrid attention, sink and MoE length",
            length,
            "passed",
            flush=True,
        )
    for hook in hooks:
        hook.remove()
    engines.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()
