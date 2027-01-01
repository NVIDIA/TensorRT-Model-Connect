# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import torch
from transformers.models.mistral4.modeling_mistral4 import (
    Mistral4Config,
    Mistral4DecoderLayer,
    Mistral4ForCausalLM,
    Mistral4RotaryEmbedding,
)
from families.mistral4.graph import LayerGraph, store_weight_inputs


def tiny_config():
    config = Mistral4Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=8,
        q_lora_rank=8,
        qk_rope_head_dim=4,
        qk_nope_head_dim=8,
        v_head_dim=12,
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 256,
            "llama_4_scaling_beta": 0.1,
        },
    )
    config.head_dim = 4
    config._attn_implementation = "eager"
    return config


def test_complete_mla_and_selected_experts_match_original_layer():
    torch.manual_seed(639)
    config = tiny_config()
    original = Mistral4DecoderLayer(config, 0).eval()
    for parameter in original.parameters():
        with torch.no_grad():
            parameter.normal_(0, 0.1)
    graph = LayerGraph(copy.deepcopy(original), 2).eval()
    rotary = Mistral4RotaryEmbedding(config)
    for length in (7, 3):
        hidden = torch.randn(1, length, 24)
        positions = torch.arange(length)[None]
        cos, sin = rotary(hidden, positions)
        mask = torch.where(positions <= positions.T, 0.0, torch.finfo(torch.float32).min)[
            None, None
        ]
        with torch.inference_mode():
            expected = original(
                hidden,
                attention_mask=mask,
                position_ids=positions,
                position_embeddings=(cos, sin),
                use_cache=False,
            )
            actual = graph(hidden, cos, sin)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_reference_storage_hooks_equal_complete_fp32_source_model():
    from families.mistral4.tests.reference import enable_fp32_offload

    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(640)
    config = tiny_config()
    model = Mistral4ForCausalLM(config).eval().bfloat16()
    model.model.rotary_emb = Mistral4RotaryEmbedding(config)
    gold = copy.deepcopy(model).float().cuda()
    ids = torch.tensor([[1, 7, 9, 12, 22, 6, 13]], device="cuda")
    with torch.inference_mode():
        expected = gold(input_ids=ids, use_cache=False).logits.cpu()
    del gold
    torch.cuda.empty_cache()
    enable_fp32_offload(model)
    with torch.inference_mode():
        actual = model(input_ids=ids, use_cache=False).logits.cpu()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)


def test_parameter_inputs_are_stored_bf16_and_widened_inside_the_graph(tmp_path):
    import onnx

    path = tmp_path / "graph.onnx"
    torch.onnx.export(
        torch.nn.Linear(4, 3, bias=False),
        (torch.zeros(1, 4),),
        str(path),
        input_names=["hidden", "w0"],
        output_names=["next_hidden"],
        opset_version=17,
        dynamo=False,
        export_params=False,
        do_constant_folding=False,
        keep_initializers_as_inputs=True,
    )
    store_weight_inputs(path, ["w0"])
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    types = {value.name: value.type.tensor_type.elem_type for value in model.graph.input}
    assert types == {"hidden": onnx.TensorProto.FLOAT, "w0": onnx.TensorProto.BFLOAT16}
    cast = model.graph.node[0]
    assert cast.op_type == "Cast" and list(cast.input) == ["w0"]
    assert all("w0" not in node.input for node in model.graph.node[1:])
