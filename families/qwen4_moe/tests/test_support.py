# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and task discovery tests for qwen4_moe."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.qwen4_moe.support import TASKS, describe


def test_qwen4_moe_support_matches_exact_identity():
    meta = ModelMetadata(
        config={
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
        },
        model_index={},
    )
    support = describe(meta)
    assert support is not None
    assert support.tasks == TASKS
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
    assert tuple(v.precision for v in support.variants) == ("bf16", "fp16")


def test_qwen4_moe_support_rejects_other_qwen_models():
    for cfg in (
        {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]},
        {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"]},
        {"model_type": "qwen3_vl_moe", "architectures": ["Qwen3VLMoeForConditionalGeneration"]},
        {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
        {},
    ):
        assert describe(ModelMetadata(config=cfg, model_index={})) is None


def test_qwen4_moe_support_requires_complete_mixed_mapping():
    meta = ModelMetadata(
        config={
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {"quant_method": "fp8"},
        },
        model_index={},
    )
    assert describe(meta) is None

    config = dict(meta.config, text_config={"num_hidden_layers": 2, "ple_layer_ids": [2]})
    prefix = "model.language_model.layers."
    layers = {
        prefix + f"{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16} for i in range(2)
    }
    layers[prefix + "1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    config["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers
    }
    matched = describe(ModelMetadata(config=config, model_index={}))
    assert matched is not None
    assert [(v.precision, v.quantization) for v in matched.variants] == [("fp16", "nvfp4")]
    del layers[prefix + "0.mlp.experts"]
    assert describe(ModelMetadata(config=config, model_index={})) is None
