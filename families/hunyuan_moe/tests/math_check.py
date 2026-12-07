# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw upstream BF16 decoder, routing, embedding and head boundaries."""

import gc

import ml_dtypes
import numpy as np
import tensorrt as trt
import torch

from families.hunyuan_moe.decoder import rotary_parameters
from families.hunyuan_moe.model import compile_engine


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
    from transformers import HunYuanMoEV1Config, HunYuanMoEV1ForCausalLM

    torch.set_num_threads(8)
    torch.manual_seed(347)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_experts=8,
        moe_topk=[2],
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        vocab_size=256,
        tie_word_embeddings=True,
        max_position_embeddings=256,
        rope_scaling=dict(type="dynamic", alpha=1000.0, factor=1.0),
    )
    config = HunYuanMoEV1Config(**c)
    config._attn_implementation = "eager"
    # Match from_pretrained(dtype=BF16): explicit FP32 buffers retain their dtype.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        # Checkpoint loading initializes rotary buffers on CPU before placement.
        with torch.device("cpu"):
            model = HunYuanMoEV1ForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(previous_dtype)
    model = model.cuda()
    layer = model.model.layers[0]
    inverse, scale = rotary_parameters(c)
    np.testing.assert_array_equal(inverse, numpy(model.model.rotary_emb.inv_freq))
    assert scale == model.model.rotary_emb.attention_scaling
    weights = {k: numpy(v) for k, v in model.state_dict().items() if ".experts." not in k}
    experts = layer.mlp.experts
    for i in range(8):
        gate, up = experts.gate_up_proj[i].chunk(2, dim=0)
        for name, value in (
            ("gate_proj", gate),
            ("up_proj", up),
            ("down_proj", experts.down_proj[i]),
        ):
            weights[f"model.layers.0.mlp.experts.{i}.{name}.weight"] = numpy(value)
    captured = {}
    hooks = [
        layer.post_attention_layernorm.register_forward_pre_hook(
            lambda m, args: captured.update(after_attention=args[0].detach().cpu().clone())
        ),
        layer.mlp.gate.register_forward_hook(
            lambda m, args, output: captured.update(
                router=tuple(x.detach().cpu().clone() for x in output)
            )
        ),
    ]
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engines = {}
    for mode in ("embedding", "decoder", "head"):
        plan = compile_engine(weights, c, mode, capacity=24, debug=mode == "decoder")
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine
        engines[mode] = (engine, engine.create_execution_context())
        del plan
    plan = compile_engine(weights, c, "decoder", capacity=24)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    engines["production"] = (engine, engine.create_execution_context())
    del plan
    for length in (1, 17, 8, 1):
        ids = torch.arange(length, dtype=torch.int32).reshape(1, -1) + 3
        positions = torch.arange(length, dtype=torch.int32).reshape(1, -1)
        mask = torch.full(
            (1, 1, length, length), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16
        ).triu(1)
        with torch.inference_mode():
            emb = model.model.embed_tokens(ids.long().cuda())
            pos = model.model.rotary_emb(emb, positions.long().cuda())
            expected = layer(emb, attention_mask=mask.cuda(), position_embeddings=pos).cpu()
            logits = model.lm_head(model.model.norm(expected[:, -1:].cuda())).float().cpu()
        actual_emb = execute(*engines["embedding"], dict(input_ids=ids))["hidden"]
        torch.testing.assert_close(actual_emb, emb.cpu(), atol=0, rtol=0)
        actual = execute(
            *engines["decoder"], dict(hidden=emb, positions=positions, attention_bias=mask,
                                      projection_unit=torch.ones((1, 1, 1), dtype=torch.float32))
        )
        production = execute(
            *engines["production"], dict(hidden=emb, positions=positions, attention_bias=mask,
                                         projection_unit=torch.ones((1, 1, 1), dtype=torch.float32))
        )["next_hidden"]
        torch.testing.assert_close(
            production.float(), expected.float(), atol=0.015625, rtol=0.015625
        )
        with torch.inference_mode():
            from transformers.models.hunyuan_v1_moe.modeling_hunyuan_v1_moe import (
                apply_rotary_pos_emb,
                repeat_kv,
            )

            normal = layer.input_layernorm(emb)
            a = layer.self_attn
            q = a.q_proj(normal).view(1, length, 4, 16).transpose(1, 2)
            k = a.k_proj(normal).view(1, length, 2, 16).transpose(1, 2)
            v = a.v_proj(normal).view(1, length, 2, 16).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *pos)
            q, k = a.query_layernorm(q), a.key_layernorm(k)
            score = (q @ repeat_kv(k, 2).transpose(2, 3)) * a.scaling + mask.cuda()
            probs = score.softmax(-1, dtype=torch.float32).bfloat16()
            wanted = dict(
                input_norm=normal,
                q=q,
                k=k,
                v=v,
                score=score,
                probabilities=probs,
                after_attention=captured["after_attention"],
                post_norm=layer.post_attention_layernorm(captured["after_attention"].cuda()),
            )
            # These intermediate differences are diagnostic. The assertions below
            # separately gate attention output, decoder output and routing parity.
            for name, value in wanted.items():
                diff = actual[name].float() - value.cpu().float()
                print(
                    "diagnostic boundary",
                    length,
                    name,
                    "max",
                    diff.abs().max().item(),
                    "count",
                    torch.count_nonzero(diff).item(),
                    flush=True,
                )
        router_logits, router_weights, router_ids = captured["router"]
        order = router_ids.argsort(dim=-1)
        expected_ids = router_ids.gather(1, order).int()
        torch.testing.assert_close(actual["expert_ids"], expected_ids, atol=0, rtol=0)
        torch.testing.assert_close(actual["router_logits"], router_logits, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(
            actual["expert_weights"], router_weights.gather(1, order), atol=5e-5, rtol=5e-5
        )
        for name, wanted in (
            ("after_attention", captured["after_attention"]),
            ("next_hidden", expected),
        ):
            torch.testing.assert_close(
                actual[name].float(), wanted.float(), atol=0.015625, rtol=0.015625
            )
            print(
                name, length, (actual[name].float() - wanted.float()).abs().max().item(), flush=True
            )
        head = execute(*engines["head"], dict(hidden=expected[:, -1:]))
        torch.testing.assert_close(head["logits"], logits, atol=0.015625, rtol=0.015625)
        torch.testing.assert_close(
            head["token"].long(), logits.argmax(-1, keepdim=True), atol=0, rtol=0
        )
        predicted = execute(*engines["head"], dict(hidden=production[:, -1:]))
        torch.testing.assert_close(
            predicted["token"].long(), logits.argmax(-1, keepdim=True), atol=0, rtol=0
        )
    for hook in hooks:
        hook.remove()
    del engines, model, layer, experts
    gc.collect()
    torch.cuda.empty_cache()
